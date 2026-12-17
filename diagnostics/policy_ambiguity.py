"""Estimate how often an informed observer could resolve *known* inert controls.

The observer gets the true group under the two audited rules plus the collector's
proposal probabilities and running counts. The future variant also gets up to
15 true subsequent action pairs. This is an optimistic simulator diagnostic
conditional on the two invariances, not a universal Bayes accuracy bound.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from actions import ActionSpace, N_CLASSES
from diagnostics.accuracy import MASKS, ROOT, TABLE, collection_paths
from diagnostics.observability import BETA
from simulation import Nexto


def distribution(pi, counts, space, rate):
    """Marginalize over all proposal IDs, including overlapping substitute lists."""
    out = np.zeros((*pi.shape[:2], N_CLASSES), dtype=np.float64)
    for source, choices in enumerate(space.substitutes):
        p = pi[:, :, source]
        out[:, :, space.nexto_to_bin[source]] = p * (1 - rate if len(choices) else 1)
        if rate and len(choices):
            w = 1 / (1 + counts[:, choices])
            out[:, :, choices] += p[:, :, None] * rate * (w / w.sum(1, keepdims=True))[:, None, :]
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-6)
    return out


def likelihood(y, pi, counts, space, rate, sources):
    """Probability of the observed future label under each possible history."""
    p = np.zeros(len(counts), np.float64)
    for s in sources[y]:
        if space.nexto_to_bin[s] == y:
            p += pi[:, s] * (1 - rate if len(space.substitutes[s]) else 1)
        else:
            w = 1 / (1 + counts[:, space.substitutes[s]])
            p += pi[:, s] * rate / (1 + counts[:, y]) / w.sum(1)
    return p


@torch.inference_mode()
def future_oracle(ep, actor, space, rate, sources, prior, counts, allowed):
    # Only the *next* Nexto observation includes this action. Later actions
    # affect the sampler via historical counts, even for the other car.
    labels, pi = ep["labels"], ep["proposal_probs"]
    sampled = ep["sampled_t"].astype(int)
    if not len(sampled):
        return []
    q, kv, mask = (ep[k] for k in ("q", "kv", "mask"))
    sample, player, candidate = np.nonzero(allowed[sampled] & (prior[sampled] > 0))
    inputs = q[sample, player].copy()
    np.testing.assert_array_equal(inputs[:, 0, 24:32], TABLE[labels[sampled[sample], player]])
    inputs[:, 0, 24:32] = TABLE[candidate]
    batch = tuple(torch.from_numpy(x) for x in (inputs, kv[sample, player], mask[sample, player]))
    logits, _ = actor(batch)
    scale = np.log((1 + BETA) / (1 - BETA)) / np.log(3)
    alternative_pi = (logits.reshape(len(sample), -1) * scale).softmax(1).numpy()
    truth = candidate == labels[sampled[sample], player]
    np.testing.assert_allclose(alternative_pi[truth], pi[sampled[sample[truth]] + 1, player[truth]],
                               rtol=1e-3, atol=1e-5)
    rows = []
    for j, t in enumerate(sampled):
        for car in range(2):
            chosen = (sample == j) & (player == car)
            ids = candidate[chosen]
            y = labels[t, car]
            p = prior[t, car, ids].copy()
            initial = p.max() / p.sum()
            if len(ids) > 1:
                delta = np.zeros((len(ids), N_CLASSES), dtype=np.int64)
                delta[:, y] -= 1
                delta[np.arange(len(ids)), ids] += 1
                for k in range(t + 1, min(t + 16, len(labels))):
                    cf_counts = counts[k] + delta
                    for who in range(2):
                        future_pi = (alternative_pi[chosen] if k == t + 1 and who == car else
                                     np.broadcast_to(pi[k, who], (len(ids), pi.shape[-1])))
                        weight = likelihood(labels[k, who], future_pi, cf_counts, space, rate, sources)
                        np.testing.assert_allclose(weight[ids == y][0], prior[k, who, labels[k, who]],
                                                   rtol=1e-3, atol=1e-6)
                        p *= weight
                        p /= p.sum()
            p /= p.sum()
            rows.append((initial, p.max(), ids[p.argmax()] == y, len(ids), -np.log(p[ids == y][0])))
    return rows


def audit(paths, bot, space, rate):
    running = np.zeros(N_CLASSES, dtype=np.int64)
    sources = [[] for _ in range(N_CLASSES)]
    for s, choices in enumerate(space.substitutes):
        for y in [space.nexto_to_bin[s], *choices]:
            sources[y].append(s)
    rows, future = [], []
    ground_deltas = []
    for path in paths:
        with np.load(path) as ep:
            labels, prop = ep["labels"], ep["proposals"]
            hits = np.zeros((len(labels), N_CLASSES), np.int64)
            np.add.at(hits, (np.arange(len(hits))[:, None], labels), 1)
            counts = running + hits.cumsum(0) - hits
            running += hits.sum(0)
            prior = distribution(ep["proposal_probs"], counts, space, rate)
            ground = ep["grounded_throughout"] & (TABLE[labels, 5] == 0)
            empty = ep["empty_boost_throughout"]
            condition = ground.astype(int) + 2 * empty
            allowed = MASKS[condition, labels]
            posterior = allowed * prior
            posterior /= posterior.sum(2, keepdims=True)
            assert np.all(np.take_along_axis(posterior, labels[..., None], axis=2) > 0)
            proposed = space.nexto_to_bin[prop]
            swapped = proposed != labels
            identical = allowed[np.arange(len(labels))[:, None], np.arange(2), proposed]
            changes = TABLE[labels] != TABLE[proposed]
            ground_deltas.append(np.abs(TABLE[labels] - TABLE[proposed])[ground & swapped, :2])
            changes[ground, 2:5] = False
            changes[empty, 6] = False
            assert np.array_equal(~changes.any(-1), identical)
            assert not changes[:, :, 5:7].any()
            eligible = np.array([bool(len(x)) for x in space.substitutes])[prop]
            rows.append(np.stack((ground, empty, eligible, swapped, identical, changes[..., 0], changes[..., 1],
                                  changes[..., 7], (posterior > 0).sum(2), posterior.max(2),
                                  posterior.argmax(2) == labels, prior.max(2),
                                  -np.sum(posterior * np.log(np.maximum(posterior, 1e-100)), axis=2)),
                                 axis=-1).reshape(-1, 13))
            future.extend(future_oracle(ep, bot.actor, space, rate, sources, prior, counts, allowed))
    g, e, eligible, swapped, same, gas, steer, brake, size, best, hit, uncond, entropy = np.concatenate(rows).T
    before, after, realized, _, loss = np.asarray(future).T
    large = np.concatenate(ground_deltas) >= 1
    def summarize(ix):
        return dict(n=int(ix.sum()), multiple=float((size[ix] > 1).mean()), expected_top1=float(best[ix].mean()),
                    observed_top1=float(hit[ix].mean()), mean_entropy_nats=float(entropy[ix].mean()))
    result = dict(all=summarize(g >= 0), ground=summarize(g == 1), other=summarize(g == 0),
                  pre_action_max_mean=float(uncond.mean()), eligible=int(eligible.sum()), swaps=int(swapped.sum()),
                  unchanged_under_rules=int(same[swapped == 1].sum()),
                  ground_swaps=int(g[swapped == 1].sum()),
                  large_ground_changes=int(large.any(1).sum()),
                  changed_ground_throttle=int((gas * g).sum()), changed_ground_steer=int((steer * g).sum()),
                  changed_ground_handbrake=int((brake * g).sum()),
                  with_future=dict(n=len(after), before=float(before.mean()), after=float(after.mean()),
                                   realized=float(realized.mean()), log_loss_nats=float(loss.mean())))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nexto-dir", type=Path, required=True)
    args = parser.parse_args()
    bot = Nexto(args.nexto_dir)
    space = ActionSpace.load(Path("actions_279.csv"), Path("substitutions.json"), bot.table)
    results = {}
    for name in ("native", "swap20", "swap45"):
        metadata, paths = collection_paths(ROOT / name)
        assert metadata["nexto_to_bin"] == space.nexto_to_bin.tolist()
        assert metadata["nexto_beta"] == BETA
        results[name] = audit(paths, bot, space, metadata["exploration_probability"])
        print(name, results[name], flush=True)
        (ROOT / "policy.json").write_text(json.dumps(results, indent=2) + "\n")
