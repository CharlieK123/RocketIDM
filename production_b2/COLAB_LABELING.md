# Colab A100 Backblaze Pseudo-Labeling Guide

Label the full Backblaze `v2-15hz` corpus (`player` + `opponent` perspectives, Top-5 soft labels + confidence) using our winning **5.43M-param Human-Polish IDM** (`prod_b2_human_polish_6m`, Epoch 12).

---

## One-Time Setup in Google Colab

1. Open a new Colab notebook and select **Runtime → Change runtime type → A100 GPU** (High-RAM).
2. Click the **key icon (Secrets)** in the left Colab sidebar and add 3 secrets (toggle **"Notebook access"** ON for all 3):
   - `B2_BUCKET` (`BC-data-rl`)
   - `B2_KEY_ID` (**must be a Read & Write Application Key** on `BC-data-rl` so Colab can upload labeled shards back to Backblaze!)
   - `B2_APP_KEY`
3. Upload our 21 MB winning checkpoint (`runs/production_b2/models/prod_b2_human_polish_6m/best_ema_compat.pt`) once to Backblaze `BC-data-rl` at `models/rocketidm_b2_polish_ep12.pt` (or upload it directly to your Google Drive and point `--checkpoint` to `/content/drive/MyDrive/best_ema_compat.pt`).

---

## Cell 1 — Clone Repo & Install `zstandard`

```python
!git clone https://github.com/CharlieK123/RocketIDM.git /content/RocketIDM
%cd /content/RocketIDM
!pip install -q zstandard
import torch
print("GPU:", torch.cuda.get_device_name(0), "| VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
```

*(If your repo is private, replace the clone URL with your GitHub PAT or mount Google Drive.)*

---

## Cell 2 — Load Backblaze Secrets into Environment

```python
import os
from google.colab import userdata

for k in ("B2_BUCKET", "B2_KEY_ID", "B2_APP_KEY"):
    os.environ[k] = userdata.get(k)
print("Loaded B2 bucket:", os.environ["B2_BUCKET"])
```

---

## Cell 3 — Run A100 Pipelined Labeling (Auto-Resumes Across Sessions!)

`label_shards.py` automatically:
- Downloads the 21 MB checkpoint (`models/rocketidm_b2_polish_ep12.pt`) from Backblaze on first run
- Skips any shard whose `.idm.json` already exists under `--upload-prefix` (100% safe to stop/restart)
- Overlaps B2 download + CPU feature extraction + A100 `bf16` compiled inference + B2 upload
- Deletes temp shards after upload so Colab disk never fills up

### Single A100 Session (GC1+/SSL — 1,083 shards, or Champ-3 — 455 shards)
```bash
!python production_b2/label_shards.py \
  --checkpoint /content/rocketidm_b2_polish_ep12.pt \
  --checkpoint-b2 models/rocketidm_b2_polish_ep12.pt \
  --b2-prefix v2-15hz/gc/ \
  --out-dir /content/idm_out/gc \
  --upload-prefix v2-15hz-idm/gc/ \
  --delete-local-after-upload \
  --perspectives both \
  --top-k 5 \
  --compile \
  --cpu-workers 10 \
  --dl-workers 12 \
  --prefetch-shards 48 \
  --ul-workers 8
```

*(Note on Colab disk staging: switching a Colab runtime from CPU → A100 wipes `/content`, so downloading onto `/content` on CPU won't survive a runtime switch — only Google Drive / persistent volumes persist. On an A100 runtime, `--dl-workers 12 --prefetch-shards 48 --ul-workers 8` already downloads 12 shards in parallel into `/content` NVMe and uploads 8 in parallel in the background with **zero GPU wait**. If you DO use Google Drive or a persistent volume like RunPod, you can also use `--download-only --max-gb 160` on CPU first and `--upload-only` afterward.)*

### Parallel Multi-Colab A100 Tabs (e.g., 3 Tabs in Parallel = 3× Faster!)
Open 3 Colab A100 tabs and pass `--num-workers 3` with `--worker-id 0`, `1`, and `2` respectively — zero collisions:
```bash
# Tab 1: --worker-id 0 --num-workers 3
# Tab 2: --worker-id 1 --num-workers 3
# Tab 3: --worker-id 2 --num-workers 3
!python production_b2/label_shards.py \
  --checkpoint /content/rocketidm_b2_polish_ep12.pt \
  --checkpoint-b2 models/rocketidm_b2_polish_ep12.pt \
  --b2-prefix v2-15hz/champ3/ \
  --out-dir /content/idm_out/champ3 \
  --upload-prefix v2-15hz-idm/champ3/ \
  --delete-local-after-upload \
  --perspectives both \
  --top-k 5 \
  --compile \
  --cpu-workers 10 \
  --worker-id 0 \
  --num-workers 3
```

*(Swap `v2-15hz/champ3/` → `v2-15hz/gc/` and `--upload-prefix v2-15hz-idm/gc/` once Champ-3 finishes!)*

---

## Loading Labels in `Rocket_BC`

Every `shard_NNNNN.zst` gets a matching 1-to-1 row-aligned `shard_NNNNN.idm.npz.zst` + `shard_NNNNN.idm.json`:

```python
import io, numpy as np, zstandard as zstd

with open("shard_00000.idm.npz.zst", "rb") as f:
    lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(f.read())))

# Arrays aligned 1-to-1 with shard_00000.zst rows [N, 70]:
#   lbl["top1"]       -> uint16[N, 2]     (col 0 = player, col 1 = opponent; 65535 = invalid boundary)
#   lbl["conf"]       -> float16[N, 2]    (Top-1 softmax probability)
#   lbl["topk_ids"]   -> uint16[N, 2, 5]  (Top-5 action IDs in actions_279.csv)
#   lbl["topk_probs"] -> float16[N, 2, 5] (Top-5 softmax probabilities)
#   lbl["valid"]      -> bool[N]          (True for valid transitions not crossing replay/goal resets)
```
