"""Revise the supplied CSV and write the reviewable Nexto substitution lists."""

import csv
import json
from pathlib import Path

import numpy as np
from rlgym.rocket_league.action_parsers import LookupTableAction
from scipy.optimize import linear_sum_assignment

from actions import CONTROL_FIELDS, N_NEXTO, read_table

ROOT = Path(__file__).resolve().parent


def write_table(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def revise(regimes, supplied, nexto):
    exact = np.all(nexto[:, None] == supplied, axis=-1)
    present = np.flatnonzero(exact.any(axis=1))
    missing = np.flatnonzero(~exact.any(axis=1))
    retained = {int(np.flatnonzero(exact[i])[0]) for i in present}
    available = np.array([i for i in range(len(supplied)) if i not in retained])

    # Prefer to replace rows already near an inserted Nexto action. Preserve jump
    # and boost first, and discount yaw on the ground and steer in the air.
    delta = np.abs(nexto[missing, None] - supplied[available])
    ground = missing < 24
    ground_weights = [2, 3, 1, 0.1, 1, 12, 5, 2]
    aerial_weights = [1, 0.1, 3, 3, 3, 12, 5, 2]
    weights = np.where(ground[:, None], ground_weights, aerial_weights)
    cost = (delta * weights[:, None, :]).sum(axis=-1)
    cost += 4 * (ground[:, None] != (np.asarray(regimes)[available] == "ground"))
    # The second all-zero row must be replaced to leave 279 distinct vectors.
    cost[:, exact[:, available].any(axis=0)] -= 100
    sources, destinations = linear_sum_assignment(cost)
    revised = supplied.copy()
    for source, destination in zip(missing[sources], available[destinations], strict=True):
        revised[destination] = nexto[source]
        regimes[destination] = "ground" if source < 24 else "air"
    return revised, missing


def substitution_lists(regimes, revised, nexto):
    original = np.all(nexto[:, None] == revised, axis=-1).any(axis=0)
    lists = {str(i): [] for i in range(N_NEXTO)}
    for dest in np.flatnonzero(~original):
        action = revised[dest]
        ground = regimes[dest] == "ground"
        axes = [0, 1] if ground else [2, 3, 4]
        # Jump is invariant. Boost has same-button candidates for every row in
        # this table. Handbrake and control directions break remaining ties.
        eligible = np.flatnonzero(np.all(nexto[:, 5:7] == action[5:7], axis=1))
        analog = nexto[eligible][:, axes]
        target = action[axes]
        opposite = (analog * target < 0).sum(axis=1)
        distance = np.abs(analog - target).sum(axis=1)
        handbrake = np.abs(nexto[eligible, 7] - action[7])
        distance += 0.7 * handbrake
        if ground:
            distance += 0.7 * (eligible >= 24) + np.abs(nexto[eligible, 2:5][:, [0, 2]]).sum(axis=1)
        else:
            distance += 0.2 * np.abs(nexto[eligible, 0] - action[0])
        rank = np.lexsort((eligible, distance, opposite))
        best = rank[(opposite[rank] == opposite[rank[0]]) & (distance[rank] <= distance[rank[0]] + 0.8)]
        for source in eligible[best[:4]]:
            lists[str(source)].append(int(dest))
    return lists


def main():
    regimes, supplied = read_table(ROOT / "actions_supplied.csv")
    nexto = LookupTableAction.make_lookup_table()
    revised, missing = revise(regimes, supplied, nexto)
    write_table(ROOT / "nexto_missing.csv", ("nexto_id", "family", *CONTROL_FIELDS), (
        (index, "ground" if index < 24 else "aerial_jump" if nexto[index, 5] else "aerial",
         *nexto[index]) for index in missing
    ))
    write_table(ROOT / "actions_279.csv", ("idx", "regime", *CONTROL_FIELDS), (
        (index, regime, *(format(value, ".3g") for value in row))
        for index, (regime, row) in enumerate(zip(regimes, revised, strict=True))
    ))
    lists = substitution_lists(regimes, revised, nexto)
    rows = [f'  "{source}": {json.dumps(destinations)}' for source, destinations in lists.items()]
    (ROOT / "substitutions.json").write_text("{\n" + ",\n".join(rows) + "\n}\n")


if __name__ == "__main__":
    main()
