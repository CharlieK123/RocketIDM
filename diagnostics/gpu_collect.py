"""Parallel collector for the unified RTX 3060 IDM dataset and fixed holdouts.

Collects 15 Hz Nexto self-play (beta=0.65) with both all-tick equivalence flags
(grounded_throughout, empty_boost_throughout) using the exact production
simulation.py / actions.py / main.py NPZ + collection.json contract.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from actions import ActionSpace, N_CLASSES
from simulation import Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset, step

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "runs" / "gpu_3060"
DEFAULT_NEXTO = ROOT / ".local" / "nexto"

SPLITS = (
    # name, episodes, explore, beta, seed
    ("train_swap20", 672, 0.20, 0.65, 3101),
    ("train_swap45", 672, 0.45, 0.65, 3102),
    ("val_native", 32, 0.00, 0.65, 3201),
    ("val_swap20", 32, 0.20, 0.65, 3202),
    ("val_swap45", 48, 0.45, 0.65, 3203),
)


def collect_split(
    name: str,
    episodes: int,
    explore: float,
    beta: float,
    seed: int,
    out_root: Path,
    nexto_dir: Path,
    episode_steps: int = 300,
    audit_steps: int = 128,
) -> dict:
    torch.set_num_threads(1)
    out_dir = out_root / name
    if (out_dir / "collection.json").is_file():
        meta = json.loads((out_dir / "collection.json").read_text())
        if meta.get("episodes") == episodes and len(list(out_dir.glob("episode-*.npz"))) == episodes:
            print(f"[{name}] already complete ({episodes} eps, {meta['labels']:,} labels), skipping.", flush=True)
            return {"name": name, "skipped": True, **meta}

    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    bot = Nexto(nexto_dir)
    space = ActionSpace.load(ROOT / "actions_279.csv", ROOT / "substitutions.json", bot.table)
    engine = RocketSimEngine(rlbot_delay=False)

    counts = np.zeros(N_CLASSES, dtype=np.int64)
    proposals_count = np.zeros(len(bot.table), dtype=np.int64)
    audit_done = 0
    t0 = perf_counter()

    try:
        for ep in range(episodes):
            state = reset(engine)
            features = [pack_state(state)]
            ticks = [state.tick_count]
            labels = []
            proposals = []
            contact = []
            empty_boost = []
            previous = np.zeros((2, 8), dtype=np.float32)

            for _ in range(episode_steps):
                proposed = bot.decide(state, previous, beta=beta)
                label = space.sample(proposed, explore, rng, counts)
                controls = space.controls[label]
                audit = audit_done < audit_steps
                grounded = np.empty(len(label), dtype=bool)
                empty = np.empty(len(label), dtype=bool)
                state = step(
                    engine,
                    controls,
                    audit=audit,
                    grounded_throughout=grounded,
                    empty_boost_throughout=empty,
                )
                contact.append(grounded)
                empty_boost.append(empty)
                audit_done += int(audit)
                features.append(pack_state(state))
                ticks.append(state.tick_count)
                labels.append(label)
                proposals.append(proposed)
                np.add.at(counts, label, 1)
                np.add.at(proposals_count, proposed, 1)
                previous = controls
                if state.goal_scored:
                    break

            np.savez_compressed(
                out_dir / f"episode-{ep:05}.npz",
                states=np.asarray(features, dtype=np.float32),
                ticks=np.asarray(ticks, dtype=np.int64),
                labels=np.asarray(labels, dtype=np.int16),
                proposals=np.asarray(proposals, dtype=np.int16),
                grounded_throughout=np.asarray(contact, dtype=bool),
                empty_boost_throughout=np.asarray(empty_boost, dtype=bool),
            )
            if (ep + 1) % 64 == 0 or ep + 1 == episodes:
                dt = perf_counter() - t0
                print(
                    f"[{name}] {ep + 1}/{episodes} eps | {counts.sum():,} labels | "
                    f"{dt:.1f}s ({dt / (ep + 1):.2f}s/ep)",
                    flush=True,
                )
    finally:
        engine.close()

    summary = {
        "table_sha256": space.fingerprint,
        "nexto_to_bin": space.nexto_to_bin.tolist(),
        "added_ids": space.added.tolist(),
        "seed": seed,
        "exploration_probability": explore,
        "nexto_beta": beta,
        "episodes": episodes,
        "ticks_per_decision": TICKS_PER_DECISION,
        "audited_intervals": audit_done,
        "audited_physics_ticks": audit_done * TICKS_PER_DECISION,
        "records_ground_contact": True,
        "records_empty_boost": True,
        "labels": int(counts.sum()),
        "nexto_bins_seen": int(np.count_nonzero(counts[space.nexto_to_bin])),
        "added_bins_seen": int(np.count_nonzero(counts[space.added])),
        "added_labels": int(counts[space.added].sum()),
        "missing_added_ids": space.added[counts[space.added] == 0].tolist(),
        "bin_counts": counts.tolist(),
        "nexto_proposal_counts": proposals_count.tolist(),
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "collection.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {"name": name, "skipped": False, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--nexto-dir", type=Path, default=DEFAULT_NEXTO)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                collect_split, name, episodes, explore, beta, seed, args.output, args.nexto_dir
            ): name
            for name, episodes, explore, beta, seed in SPLITS
        }
        for fut in as_completed(futs):
            res = fut.result()
            results[res["name"]] = {
                "episodes": res["episodes"],
                "labels": res["labels"],
                "nexto_bins_seen": res["nexto_bins_seen"],
                "added_bins_seen": res["added_bins_seen"],
                "missing_added": len(res["missing_added_ids"]),
                "explore": res["exploration_probability"],
                "seed": res["seed"],
                "seconds": res.get("seconds"),
            }
            print(f"DONE {res['name']}: {results[res['name']]}", flush=True)

    manifest = {
        "total_seconds": round(perf_counter() - t0, 2),
        "splits": results,
        "train_labels": results["train_swap20"]["labels"] + results["train_swap45"]["labels"],
        "val_labels": (
            results["val_native"]["labels"]
            + results["val_swap20"]["labels"]
            + results["val_swap45"]["labels"]
        ),
    }
    (args.output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
