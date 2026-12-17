"""Collect Nexto self-play and train a bidirectional inverse dynamics model."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from actions import ActionSpace, N_CLASSES

ROOT = Path(__file__).resolve().parent


def collect(args):
    from simulation import Nexto, RocketSimEngine, TICKS_PER_DECISION, pack_state, reset, step, torch

    if args.episodes < 2 or args.episode_steps < 1 or args.audit_steps < 0:
        raise ValueError("Use at least two episodes, one step per episode and a nonnegative audit limit")
    if not 0 <= args.explore <= 1 or not 0 < args.beta <= 1:
        raise ValueError("--explore must be in [0, 1] and --beta in (0, 1]")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    bot = Nexto(args.nexto_dir)
    space = ActionSpace.load(args.table, args.substitutions, bot.table)
    engine = RocketSimEngine(rlbot_delay=False)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    proposals_count = np.zeros(len(bot.table), dtype=np.int64)
    audit_steps = 0

    try:
        for episode in range(args.episodes):
            state = reset(engine)
            features = [pack_state(state)]
            ticks = [state.tick_count]
            labels = []
            proposals = []
            contact = []
            empty_boost = []
            previous = np.zeros((2, 8), dtype=np.float32)
            for _ in range(args.episode_steps):
                proposed = bot.decide(state, previous, beta=args.beta)
                label = space.sample(proposed, args.explore, rng, counts)
                controls = space.controls[label]
                audit = audit_steps < args.audit_steps
                grounded = np.empty(len(label), dtype=bool) if args.record_ground_contact else None
                empty = np.empty(len(label), dtype=bool) if args.record_empty_boost else None
                state = step(engine, controls, audit=audit, grounded_throughout=grounded,
                             empty_boost_throughout=empty)
                if grounded is not None:
                    contact.append(grounded)
                if empty is not None:
                    empty_boost.append(empty)
                audit_steps += int(audit)
                features.append(pack_state(state))
                ticks.append(state.tick_count)
                labels.append(label)
                proposals.append(proposed)
                np.add.at(counts, label, 1)
                np.add.at(proposals_count, proposed, 1)
                previous = controls
                if state.goal_scored:
                    break
            interval_flags = {}
            if args.record_ground_contact:
                interval_flags["grounded_throughout"] = np.asarray(contact)
            if args.record_empty_boost:
                interval_flags["empty_boost_throughout"] = np.asarray(empty_boost)
            np.savez_compressed(
                args.output / f"episode-{episode:05}.npz", states=features, ticks=ticks,
                labels=np.asarray(labels, dtype=np.int16), proposals=np.asarray(proposals, dtype=np.int16),
                **interval_flags,
            )
    finally:
        engine.close()

    summary = {
        "table_sha256": space.fingerprint,
        "nexto_to_bin": space.nexto_to_bin.tolist(),
        "added_ids": space.added.tolist(),
        "seed": args.seed,
        "exploration_probability": args.explore,
        "nexto_beta": args.beta,
        "episodes": args.episodes,
        "ticks_per_decision": TICKS_PER_DECISION,
        "audited_intervals": audit_steps,
        "audited_physics_ticks": audit_steps * TICKS_PER_DECISION,
        "records_ground_contact": args.record_ground_contact,
        "records_empty_boost": args.record_empty_boost,
        "labels": int(counts.sum()),
        "nexto_bins_seen": int(np.count_nonzero(counts[space.nexto_to_bin])),
        "added_bins_seen": int(np.count_nonzero(counts[space.added])),
        "added_labels": int(counts[space.added].sum()),
        "missing_added_ids": space.added[counts[space.added] == 0].tolist(),
        "bin_counts": counts.tolist(),
        "nexto_proposal_counts": proposals_count.tolist(),
    }
    (args.output / "collection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Collected {summary['labels']} labels across {args.episodes} episodes")
    print(f"Coverage {summary['nexto_bins_seen']}/90 Nexto, "
          f"{summary['added_bins_seen']}/{len(space.added)} added")
    print(f"Audited {summary['audited_physics_ticks']} physics ticks for both cars")


def audit_tables(args):
    from collections import Counter

    import csv

    with (ROOT / "nexto_missing.csv").open(newline="") as file:
        counts = Counter(row["family"] for row in csv.DictReader(file))
    print(f"{sum(counts.values())} missing Nexto controls in the supplied CSV")
    for family, count in counts.items():
        print(f"{family:>12}  {count}")
    print(ROOT / "nexto_missing.csv")


def train(args):
    from idm import train_and_validate

    train_and_validate(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect")
    collector.add_argument("--nexto-dir", type=Path, required=True)
    collector.add_argument("--output", type=Path, required=True)
    collector.add_argument("--table", type=Path, default=ROOT / "actions_279.csv")
    collector.add_argument("--substitutions", type=Path, default=ROOT / "substitutions.json")
    collector.add_argument("--episodes", type=int, default=40)
    collector.add_argument("--episode-steps", type=int, default=300)
    collector.add_argument("--audit-steps", type=int, default=128)
    collector.add_argument("--record-ground-contact", action="store_true",
                           help="record whether each car stays grounded for the full action interval")
    collector.add_argument("--record-empty-boost", action="store_true",
                           help="record whether each car has an empty boost tank for the full action interval")
    collector.add_argument("--explore", type=float, default=0.2)
    collector.add_argument("--beta", type=float, default=0.8)
    collector.add_argument("--seed", type=int, default=7)
    collector.set_defaults(run=collect)

    trainer = commands.add_parser("train")
    trainer.add_argument("--data", type=Path, required=True)
    trainer.add_argument("--extra-data", type=Path, action="append", default=[],
                         help="add all episodes from another collection to training")
    trainer.add_argument("--output", type=Path, help="directory for the checkpoint and validation report")
    trainer.add_argument("--init-checkpoint", type=Path,
                         help="initialize model weights from a compatible checkpoint")
    trainer.add_argument("--epochs", type=int, default=4)
    trainer.add_argument("--before", type=int, default=15)
    trainer.add_argument("--after", type=int, default=15)
    trainer.add_argument("--batch-size", type=int, default=256)
    trainer.add_argument("--width", type=int, default=96, help="Transformer embedding width")
    trainer.add_argument("--layers", type=int, default=3, help="Transformer encoder layers")
    trainer.add_argument("--class-balance", type=float, default=0.5,
                         help="inverse-frequency loss exponent, from 0 (unweighted) to 1")
    trainer.add_argument("--ground-equivalence", action="store_true",
                         help="accept bins differing only in pitch, yaw, or roll on ground-only transitions")
    trainer.add_argument("--empty-boost-equivalence", action="store_true",
                         help="ignore the boost button on transitions with an empty tank throughout")
    trainer.add_argument("--table", type=Path, default=ROOT / "actions_279.csv")
    trainer.add_argument("--device", default="cpu")
    trainer.add_argument("--compile", action="store_true", help="compile the model with PyTorch Inductor")
    trainer.add_argument("--threads", type=int, default=2)
    trainer.add_argument("--seed", type=int, default=7)
    trainer.set_defaults(run=train)

    audit = commands.add_parser("compare-actions")
    audit.set_defaults(run=audit_tables)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
