"""Controller table and mechanically constrained exploration."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_CLASSES = 279
N_NEXTO = 90
CONTROL_FIELDS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")


def table_fingerprint(controls: np.ndarray) -> str:
    return hashlib.sha256(controls.astype("<f4", copy=False).tobytes()).hexdigest()


def read_table(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["idx"]))
    if [int(row["idx"]) for row in rows] != list(range(N_CLASSES)):
        raise ValueError(f"{path} must have exactly the IDs 0 through {N_CLASSES - 1}")
    regimes = [row["regime"] for row in rows]
    controls = np.array([[float(row[key]) for key in CONTROL_FIELDS] for row in rows], dtype=np.float32)
    if set(regimes) - {"ground", "air"} or not np.all(np.abs(controls[:, :5]) <= 1):
        raise ValueError(f"Invalid regime or analog control in {path}")
    if not np.all(np.isin(controls[:, 5:], (0, 1))):
        raise ValueError(f"Invalid digital control in {path}")
    return regimes, controls


@dataclass
class ActionSpace:
    controls: np.ndarray
    nexto_to_bin: np.ndarray
    added: np.ndarray
    substitutes: tuple[np.ndarray, ...]
    fingerprint: str

    @classmethod
    def load(cls, table_path: Path, substitutes_path: Path, nexto: np.ndarray) -> "ActionSpace":
        _, controls = read_table(table_path)
        if len(np.unique(controls, axis=0)) != N_CLASSES:
            raise ValueError("Every class must represent a distinct controller vector")
        matches = np.all(nexto[:, None] == controls[None, :], axis=-1)
        if matches.shape != (N_NEXTO, N_CLASSES) or not np.all(matches.sum(axis=1) == 1):
            missing = np.flatnonzero(matches.sum(axis=1) != 1).tolist()
            raise ValueError(f"Nexto IDs without one exact match: {missing}")
        nexto_to_bin = matches.argmax(axis=1)
        added = np.setdiff1d(np.arange(N_CLASSES), nexto_to_bin)
        mapping = json.loads(substitutes_path.read_text())
        if set(mapping) != {str(i) for i in range(N_NEXTO)}:
            raise ValueError("The substitution map must have a list for each Nexto ID")
        allowed = set(added.tolist())
        substitutes = []
        for index in range(N_NEXTO):
            ids = mapping[str(index)]
            if any(type(value) is not int for value in ids) or set(ids) - allowed or len(ids) != len(set(ids)):
                raise ValueError(f"Invalid substitution list for Nexto ID {index}")
            substitutes.append(np.array(ids, dtype=np.int64))
        reachable = set().union(*(set(ids.tolist()) for ids in substitutes))
        if reachable != allowed:
            raise ValueError(f"Added bins missing from all substitution lists: {sorted(allowed - reachable)}")
        fingerprint = table_fingerprint(controls)
        return cls(controls, nexto_to_bin, added, tuple(substitutes), fingerprint)

    def sample(self, proposed: np.ndarray, probability: float, rng: np.random.Generator,
               counts: np.ndarray) -> np.ndarray:
        executed = self.nexto_to_bin[proposed].copy()
        for player, source in enumerate(proposed):
            choices = self.substitutes[source]
            if choices.size and rng.random() < probability:
                weights = 1.0 / (1.0 + counts[choices])
                executed[player] = rng.choice(choices, p=weights / weights.sum())
        return executed
