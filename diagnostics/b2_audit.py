"""Inspect Backblaze B2 shard layout, pull 2-3 sample shards into .local/b2_samples/,
and audit exact coordinate signs, units, env.dt distribution, and actor flags against RocketSim.

Reads credentials strictly from .local/b2.env (git-ignored).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".local" / "b2.env"
SAMPLES_DIR = ROOT / ".local" / "b2_samples"


def load_env() -> dict[str, str]:
    env = {}
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


def b2_authorize(key_id: str, app_key: str) -> dict:
    token = base64.b64encode(f"{key_id}:{app_key}".encode()).decode()
    req = urllib.request.Request(
        "https://api.backblazeb2.com/b2api/v2/b2_authorize_account",
        headers={"Authorization": f"Basic {token}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def b2_post(api_url: str, auth_token: str, endpoint: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{api_url}/b2api/v2/{endpoint}",
        data=data,
        headers={"Authorization": auth_token, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def b2_download(download_url: str, auth_token: str, bucket: str, file_name: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    encoded = urllib.parse.quote(file_name, safe="/")
    url = f"{download_url}/file/{bucket}/{encoded}"
    req = urllib.request.Request(url, headers={"Authorization": auth_token})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    return dest


def main():
    env = load_env()
    bucket_name = env["B2_BUCKET"]
    auth = b2_authorize(env["B2_KEY_ID"], env["B2_APP_KEY"])
    api_url = auth["apiUrl"]
    dl_url = auth["downloadUrl"]
    token = auth["authorizationToken"]
    account_id = auth["accountId"]

    # Resolve bucket ID (key may be scoped to a single bucket)
    allowed = auth.get("allowed", {})
    bucket_id = allowed.get("bucketId")
    if not bucket_id:
        buckets = b2_post(api_url, token, "b2_list_buckets", {"accountId": account_id, "bucketName": bucket_name})
        bucket_id = buckets["buckets"][0]["bucketId"]

    print(f"Authorized B2 bucket={bucket_name} (id={bucket_id[:8]}...)", flush=True)

    # List top-level prefixes using delimiter='/'
    top = b2_post(
        api_url,
        token,
        "b2_list_file_names",
        {"bucketId": bucket_id, "maxFileCount": 100, "delimiter": "/"},
    )
    print("\nTop-level entries:")
    prefixes = []
    for f in top.get("files", []):
        print(f"  {f['action']:6s} | {f['fileName']} ({f.get('contentLength', 0):,} bytes)")
        if f["action"] == "folder":
            prefixes.append(f["fileName"])

    # List first 20 files inside each top-level folder
    sample_groups = {}
    for pref in prefixes:
        sub = b2_post(
            api_url,
            token,
            "b2_list_file_names",
            {"bucketId": bucket_id, "prefix": pref, "maxFileCount": 30},
        )
        print(f"\nFirst entries under '{pref}':")
        for f in sub.get("files", [])[:20]:
            print(f"  {f['fileName']} ({f.get('contentLength', 0):,} bytes)")
        sample_groups[pref] = sub.get("files", [])

    # Download companion files for the first 2 shard stems we find under each folder containing shards
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for pref, files in sample_groups.items():
        # Group by shard stem (everything before first '.' in basename)
        stems: dict[str, list[str]] = {}
        for f in files:
            fn = f["fileName"]
            if f["action"] != "upload":
                continue
            base = fn.split("/")[-1]
            if "shard" in base:
                stem = base.split(".")[0]
                stems.setdefault(stem, []).append(fn)
        picked = sorted(stems.keys())[:2]
        for stem in picked:
            for fn in stems[stem]:
                dest = SAMPLES_DIR / fn
                b2_download(dl_url, token, bucket_name, fn, dest)
                downloaded.append(dest)
                print(f"Downloaded: {fn} -> {dest.stat().st_size:,} bytes", flush=True)

    # If no folder matched, check top-level files directly
    if not downloaded:
        raw_list = b2_post(api_url, token, "b2_list_file_names", {"bucketId": bucket_id, "maxFileCount": 40})
        stems = {}
        for f in raw_list.get("files", []):
            fn = f["fileName"]
            base = fn.split("/")[-1]
            if "shard" in base:
                stem = base.split(".")[0]
                stems.setdefault(stem, []).append(fn)
        for stem in sorted(stems.keys())[:2]:
            for fn in stems[stem]:
                dest = SAMPLES_DIR / fn
                b2_download(dl_url, token, bucket_name, fn, dest)
                downloaded.append(dest)
                print(f"Downloaded: {fn} -> {dest.stat().st_size:,} bytes", flush=True)

    print(f"\nTotal downloaded files: {len(downloaded)}")
    for p in downloaded:
        if p.suffix == ".json":
            print(f"\n--- JSON SIDECAR: {p.relative_to(SAMPLES_DIR)} ---")
            text = p.read_text()
            print(text[:3500])


if __name__ == "__main__":
    main()
