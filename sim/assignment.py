"""Which participant reviews which trials, in which order

The participants form two blocks of four, and each block reviews half of the frozen set,
so every trial is reviewed REVIEWS_PER_TRIAL times. Each outcome class is split in half
within its confidence bands; when a band has an odd count, its larger share goes to the
block with fewer high-confidence trials so far (block A on a tie). The split is redrawn
with the same generator until block A has the smaller half of the hidden-cause trials.
Each person's trials are shuffled with a fixed seed and follow the same practice trials.
Pilots reuse the sequence of a study participant (PILOTS) and are not in the file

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

PARTICIPANTS = ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08")
BLOCKS = (PARTICIPANTS[:4], PARTICIPANTS[4:])  # block A, block B
REVIEWS_PER_TRIAL = len(BLOCKS[0])
PILOTS = {"X01": "P01", "X02": "P02"}  # pilot ID -> participant whose sequence it reuses
ASSIGN_SEED = 0
MAX_ATTEMPTS = 1000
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


def _split(trials: list[FrozenTrial], rng: np.random.Generator) -> list[list[FrozenTrial]]:
    """Both blocks' halves of the set, the larger high share to the block with fewer highs"""
    halves: list[list[FrozenTrial]] = [[], []]
    for outcome in QUOTAS:
        ordered = sorted((t for t in trials if t.outcome == outcome), key=lambda t: t.seed)
        if len(ordered) % 2:
            raise AssignmentError(f"{outcome}: {len(ordered)} trials, not divisible by 2")
        highs = _shuffled([t for t in ordered if t.band == "high"], rng)
        lows = _shuffled([t for t in ordered if t.band == "low"], rng)
        first = min((0, 1), key=lambda b: sum(t.band == "high" for t in halves[b]))
        k_high, k_low = (len(highs) + 1) // 2, len(lows) // 2
        halves[first] += highs[:k_high] + lows[:k_low]
        halves[1 - first] += highs[k_high:] + lows[k_low:]
    return halves


def assign(
    trials: list[FrozenTrial], practice: tuple[int, int], seed: int = ASSIGN_SEED
) -> list[Slot]:
    """Every participant's sequence: the practice trials, then their block's half of the set"""
    if {t.seed for t in trials} & set(practice):
        raise AssignmentError("practice seeds must not be in the trial set")
    rng = np.random.default_rng(seed)
    hidden = sum(t.cause == Cause.HIDDEN for t in trials)
    for _ in range(MAX_ATTEMPTS):
        halves = _split(trials, rng)
        if sum(t.cause == Cause.HIDDEN for t in halves[0]) == hidden // 2:
            break
    else:
        raise AssignmentError(f"no split with {hidden // 2} hidden-cause trials in block A")
    own = {
        p: [t.seed for t in half] for block, half in zip(BLOCKS, halves, strict=True) for p in block
    }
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
