"""Compare the BC object observations with the original RocketIDM inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from actions import ActionSpace
from diagnostics.accuracy import CONTEXT, FEATURES, TABLE, collection_paths, features, score
from diagnostics.observability import RecordActor, collect
from idm import STATE_WIDTH, viewpoints
from observations import OBJ_LENGTHS, build_obs, simulation_observer
from simulation import Nexto, RocketSimEngine

FRAMES = 2 * CONTEXT + 2
TRANSITIONS = FRAMES - 1
ARMS = {
    "world": (False, False),
    "objects": (True, False),
    "world_motion": (False, True),
    "objects_motion": (True, True),
}


class ObservationIDM(nn.Module):
    def __init__(self):
        super().__init__()
        width = 48
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(size, 24), nn.GELU(), nn.Linear(24, 16))
            for size in OBJ_LENGTHS
        ])
        self.fuse = nn.Linear(16 * len(OBJ_LENGTHS), width)
        self.time = nn.Parameter(torch.randn(FRAMES, width) * .02)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        head_size = 2 * width + STATE_WIDTH + TRANSITIONS * FEATURES
        self.head = nn.Sequential(nn.LayerNorm(head_size), nn.Linear(head_size, 96),
                                  nn.SiLU(), nn.Linear(96, len(TABLE)))

    def forward(self, frames, padding, world_delta, motion):
        groups = frames.split(OBJ_LENGTHS, dim=-1)
        projected = [p(x) for p, x in zip(self.projections, groups, strict=True)]
        tokens = self.fuse(torch.cat(projected, dim=-1)) + self.time
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        endpoints = encoded[:, CONTEXT:CONTEXT + 2].flatten(1)
        return self.head(torch.cat((endpoints, world_delta, motion.flatten(1)), dim=1))


def window_indices(decisions, frame_count, offsets):
    steps = np.arange(decisions)[:, None] + offsets
    valid = (steps >= 0) & (steps < frame_count)
    players = np.arange(2)[None, None, :]
    indices = (steps[..., None] * 2 + players).transpose(0, 2, 1).reshape(-1, steps.shape[1])
    padding = np.repeat(~valid, 2, axis=0)
    return indices, padding


class Split:
    def __init__(self, paths):
        world_windows, object_windows, padding, deltas, motion_windows, labels, flags, sizes = (
            [] for _ in range(8)
        )
        with torch.inference_mode():
            for path in paths:
                with np.load(path) as episode:
                    data = episode["labels"]
                    raw = episode["states"]
                    obs = episode["observations"]
                    assert obs.shape == (len(data) + 1, 2, 92)
                    assert np.all(np.diff(episode["ticks"]) == 8)
                    world = viewpoints(raw).astype(np.float32)
                    groups = (
                        np.pad(world[..., 9:25], ((0, 0), (0, 0), (0, 2))),
                        np.pad(world[..., 25:41], ((0, 0), (0, 0), (0, 2))),
                        world[..., :9],
                        np.zeros((*world.shape[:2], 7), dtype=np.float32),
                        np.zeros((*world.shape[:2], 170), dtype=np.float32),
                    )
                    object_values = torch.cat(build_obs(torch.from_numpy(obs)), dim=-1).numpy()
                    world_values = np.concatenate(groups, axis=-1)
                    index, mask = window_indices(len(data), len(raw), np.arange(FRAMES) - CONTEXT)
                    world_windows.append(self.index(world_values, index, mask))
                    object_windows.append(self.index(object_values, index, mask))
                    padding.append(mask)
                    deltas.append(np.diff(world, axis=0).reshape(-1, STATE_WIDTH))
                    index, mask = window_indices(len(data), len(data), np.arange(TRANSITIONS) - CONTEXT)
                    motion_windows.append(self.index(features(world, "body"), index, mask))
                    labels.append(data.ravel().astype(np.int64))
                    ground = episode["grounded_throughout"] & (TABLE[data, 5] == 0)
                    flags.append((ground.astype(int) + 2 * episode["empty_boost_throughout"]).ravel())
                    sizes.append(data.size)
        (self.world, self.objects, self.padding, self.delta, self.motion, self.y, self.flags) = (
            torch.from_numpy(np.concatenate(part)) for part in
            (world_windows, object_windows, padding, deltas, motion_windows, labels, flags)
        )
        self.sizes = sizes

    @staticmethod
    def index(values, indices, mask):
        result = values.reshape(-1, values.shape[-1])[np.where(mask, 0, indices)]
        result[mask] = 0
        return result

    def batch(self, indices, objects, motion):
        frames = (self.objects if objects else self.world)[indices]
        changes = self.motion[indices]
        if not motion:
            changes.zero_()
        return frames, self.padding[indices], self.delta[indices], changes


@torch.inference_mode()
def predict(model, valid, objects, motion):
    model.eval()
    return torch.cat([model(*valid.batch(i, objects, motion))
                      for i in torch.arange(len(valid.y)).split(512)])


def train_cases(args):
    metadata, paths = collection_paths(args.data)
    order = np.random.default_rng(11).permutation(len(paths))
    test_count = max(1, round(len(paths) * .2))
    validation_paths = [paths[i] for i in order[:test_count]]
    training_paths = [paths[i] for i in order[test_count:]]
    valid, train = Split(validation_paths), Split(training_paths)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "seed": args.seed, "data": str(args.data), "epochs": args.epochs,
        "training_labels": len(train.y), "validation_labels": len(valid.y),
        "validation_episodes": [p.name for p in validation_paths],
        "training_episodes": [p.name for p in training_paths],
        "fingerprint": metadata["table_sha256"], "ticks_per_decision": metadata["ticks_per_decision"],
        "context_per_side": CONTEXT, "arms": {},
    }
    print(f"{len(train.y):,} training labels, {len(valid.y):,} held out", flush=True)
    for name, (objects, motion) in ARMS.items():
        torch.manual_seed(args.seed)
        rng = torch.Generator().manual_seed(args.seed)
        model = ObservationIDM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        start = perf_counter()
        history = []
        print(f"Started {name} seed {args.seed}", flush=True)
        for epoch in range(1, args.epochs + 1):
            model.train()
            for i in torch.randperm(len(train.y), generator=rng).split(256):
                loss = nn.functional.cross_entropy(model(*train.batch(i, objects, motion)), train.y[i])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch in (1, 5, 10, args.epochs):
                logits = predict(model, valid, objects, motion)
                metrics = score(logits, valid.y, valid.flags, metadata["nexto_to_bin"])
                history.append(dict(epoch=epoch, exact=metrics["all"]["exact"],
                                    compatible=metrics["all"]["compatible"]))
                print(f"{name} epoch {epoch} | exact {metrics['all']['exact'][0]:.2%} | "
                      f"allow inactive controls {metrics['all']['compatible'][0]:.2%} | "
                      f"{perf_counter() - start:.1f}s", flush=True)
        prediction = logits.argmax(dim=1)
        hits = prediction == valid.y
        torch.save(dict(model=model.state_dict(), objects=objects, motion=motion,
                        seed=args.seed, fingerprint=metadata["table_sha256"],
                        ticks_per_decision=metadata["ticks_per_decision"]),
                   args.output / f"{name}.pt")
        report["arms"][name] = dict(parameters=sum(p.numel() for p in model.parameters()),
                                    history=history, scores=metrics,
                                    exact_hits_per_episode=[int(block.sum()) for block in hits.split(valid.sizes)],
                                    seconds=perf_counter() - start)
        report["validation_labels_per_episode"] = valid.sizes
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def collect_cases(args):
    bot = Nexto(args.nexto_dir)
    bot.actor = RecordActor(bot.actor)
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    engine = RocketSimEngine(rlbot_delay=False)
    try:
        collect(bot, engine, space, args.output, .45, 2190, args.episodes,
                observe=simulation_observer())
    finally:
        engine.close()


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    collector = subcommands.add_parser("collect")
    collector.add_argument("--nexto-dir", type=Path, required=True)
    collector.add_argument("--output", type=Path, required=True)
    collector.add_argument("--episodes", type=int, default=128)
    collector.set_defaults(run=collect_cases)
    trainer = subcommands.add_parser("train")
    trainer.add_argument("--data", type=Path, required=True)
    trainer.add_argument("--output", type=Path, required=True)
    trainer.add_argument("--epochs", type=int, default=15)
    trainer.add_argument("--seed", type=int, default=11)
    trainer.set_defaults(run=train_cases)
    args = parser.parse_args()
    if args.command == "collect" and args.episodes < 2:
        parser.error("Collect at least two episodes for an episode holdout.")
    if args.command == "train" and args.epochs < 1:
        parser.error("Train for at least one epoch.")
    args.run(args)


if __name__ == "__main__":
    main()
