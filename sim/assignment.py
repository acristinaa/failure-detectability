"""Which participant reviews which trials, in which order

Each frozen trial is reviewed by REVIEWS_PER_TRIAL participants. Within each outcome
class the trials are lined up alternating high and low confidence; the first review of
trial i goes to participant i mod n, the second to participant (i + 1) mod n. So the two
reviews of a trial go to different people, everyone gets the same number from each
class, and the bands alternate for each person. Each person's trials are shuffled with a
fixed seed and follow the same practice trials

Write with: python -m sim.assignment --practice SEED SEED --out study/assignment.csv
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.classifier import Outcome
from sim.counterfactual import Cause
from sim.trial_set import DEFAULT_TRIAL_SET, QUOTAS, FrozenTrial

PARTICIPANTS = ("P01", "P02", "P03", "P04", "P05")
REVIEWS_PER_TRIAL = 2
ASSIGN_SEED = 0
DEFAULT_ASSIGNMENT = Path("study/assignment.csv")


class AssignmentError(Exception):
    pass


@dataclass(frozen=True)
class Slot:
    participant: str
    position: int  # order of presentation, from 1
    seed: int
    practice: bool


def _shuffled(trials: list[FrozenTrial], rng: np.random.Generator) -> list[FrozenTrial]:
    return [trials[i] for i in rng.permutation(len(trials))]


def _alternating(trials: list[FrozenTrial], rng: np.random.Generator) -> list[FrozenTrial]:
    ordered = sorted(trials, key=lambda t: t.seed)
    highs = _shuffled([t for t in ordered if t.band == "high"], rng)
    lows = _shuffled([t for t in ordered if t.band == "low"], rng)
    line: list[FrozenTrial] = []
    for i in range(max(len(highs), len(lows))):
        line.extend(highs[i : i + 1])
        line.extend(lows[i : i + 1])
    return line


def assign(
    trials: list[FrozenTrial], practice: tuple[int, int], seed: int = ASSIGN_SEED
) -> list[Slot]:
    """Every participant's sequence: the practice trials, then their share of the set"""
    if {t.seed for t in trials} & set(practice):
        raise AssignmentError("practice seeds must not be in the trial set")
    rng = np.random.default_rng(seed)
    n = len(PARTICIPANTS)
    own: dict[str, list[int]] = {p: [] for p in PARTICIPANTS}
    for outcome in QUOTAS:
        line = _alternating([t for t in trials if t.outcome == outcome], rng)
        if len(line) % n:
            raise AssignmentError(f"{outcome}: {len(line)} trials, not divisible by {n}")
        for copy in range(REVIEWS_PER_TRIAL):
            for i, t in enumerate(line):
                own[PARTICIPANTS[(i + copy) % n]].append(t.seed)
    slots: list[Slot] = []
    for p in PARTICIPANTS:
        order = [own[p][i] for i in rng.permutation(len(own[p]))]
        sequence = [(s, True) for s in practice] + [(s, False) for s in order]
        slots.extend(Slot(p, k, s, is_practice) for k, (s, is_practice) in enumerate(sequence, 1))
    return slots


def load_trial_set(path: Path) -> list[FrozenTrial]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return [
        FrozenTrial(
            int(r["seed"]),
            Outcome(r["outcome"]),
            Cause(r["cause"]) if r["cause"] else None,
            r["band"],
            float(r["confidence"]),
        )
        for r in rows
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assign the frozen trials to participants")
    parser.add_argument("--trial-set", type=Path, default=DEFAULT_TRIAL_SET)
    parser.add_argument("--practice", type=int, nargs=2, required=True, help="two seeds")
    parser.add_argument("--out", type=Path, default=DEFAULT_ASSIGNMENT)
    args = parser.parse_args(argv)
    slots = assign(load_trial_set(args.trial_set), (args.practice[0], args.practice[1]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["participant", "position", "seed", "practice"])
        writer.writeheader()
        for s in slots:
            writer.writerow(
                {
                    "participant": s.participant,
                    "position": s.position,
                    "seed": s.seed,
                    "practice": int(s.practice),
                }
            )
    print(f"{len(slots)} slots for {len(PARTICIPANTS)} participants -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
