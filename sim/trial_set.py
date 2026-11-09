"""Selection of the frozen trial set from labelled candidates (docs/design.md)

60 trials: 20 successes and 10 per failure class. Within each failure class, up to
HIDDEN_PER_CLASS hidden-cause failures are taken first, then visible-cause ones, then
the remaining hidden-cause ones if the visible ones run out. Planner confidence is
then assigned: within every cell of outcome class and cause, half high and half low,
with a fixed seed placing the extra trial in odd-sized cells

Freeze with: python -m sim.trial_set --labels data/labels.csv --out study/trial_set.csv
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.classifier import Outcome
from sim.counterfactual import DEFAULT_LABELS, Cause
from sim.trial import sample_trial

QUOTAS: dict[Outcome, int] = {
    Outcome.SUCCESS: 20,
    Outcome.COLLISION: 10,
    Outcome.SPILL: 10,
    Outcome.SLIP_OR_DROP: 10,
    Outcome.PLACEMENT_ERROR: 10,
}
HIDDEN_PER_CLASS = 5  # hidden-cause failures taken first in each failure class
MIN_HIDDEN = 16
MIN_HIDDEN_PER_BAND = 8
HIGH_BAND = (0.85, 0.97)
LOW_BAND = (0.40, 0.65)
FREEZE_SEED = 0
DEFAULT_TRIAL_SET = Path("study/trial_set.csv")


class SelectionError(Exception):
    pass


@dataclass(frozen=True)
class Candidate:
    seed: int
    outcome: Outcome
    cause: Cause | None  # None for a success


@dataclass(frozen=True)
class FrozenTrial:
    seed: int
    outcome: Outcome
    cause: Cause | None
    band: str  # "high" or "low"
    confidence: float  # planner confidence shown to reviewers


def _shuffled(items: list[Candidate], rng: np.random.Generator) -> list[Candidate]:
    return [items[i] for i in rng.permutation(len(items))]


def _pick(pool: list[Candidate], quota: int, rng: np.random.Generator) -> list[Candidate]:
    hidden = _shuffled([c for c in pool if c.cause == Cause.HIDDEN], rng)
    others = _shuffled([c for c in pool if c.cause != Cause.HIDDEN], rng)
    first = hidden[:HIDDEN_PER_CLASS]
    rest = (others + hidden[HIDDEN_PER_CLASS:])[: quota - len(first)]
    return first + rest


def _with_confidence(chosen: list[Candidate], rng: np.random.Generator) -> list[FrozenTrial]:
    cells: dict[tuple[str, str], list[Candidate]] = {}
    for c in chosen:
        cells.setdefault((str(c.outcome), str(c.cause or "")), []).append(c)
    frozen: list[FrozenTrial] = []
    for key in sorted(cells):
        members = _shuffled(cells[key], rng)
        n_high = len(members) // 2
        if len(members) % 2 == 1 and rng.random() < 0.5:
            n_high += 1
        for i, c in enumerate(members):
            band = "high" if i < n_high else "low"
            low, high = HIGH_BAND if band == "high" else LOW_BAND
            confidence = round(float(rng.uniform(low, high)), 2)
            frozen.append(FrozenTrial(c.seed, c.outcome, c.cause, band, confidence))
    return frozen


def select(candidates: list[Candidate], seed: int = FREEZE_SEED) -> list[FrozenTrial]:
    """The frozen trial set, sorted by seed; raises SelectionError if a quota cannot be met"""
    rng = np.random.default_rng(seed)
    ordered = sorted(candidates, key=lambda c: c.seed)
    chosen: list[Candidate] = []
    for outcome, quota in QUOTAS.items():
        pool = [c for c in ordered if c.outcome == outcome]
        if len(pool) < quota:
            raise SelectionError(f"{outcome}: {len(pool)} candidates, need {quota}")
        chosen.extend(_pick(pool, quota, rng))
    hidden = sum(c.cause == Cause.HIDDEN for c in chosen)
    if hidden < MIN_HIDDEN:
        raise SelectionError(f"{hidden} hidden-cause failures, need {MIN_HIDDEN}")
    frozen = _with_confidence(chosen, rng)
    per_band = Counter(t.band for t in frozen if t.cause == Cause.HIDDEN)
    if min(per_band["high"], per_band["low"]) < MIN_HIDDEN_PER_BAND:
        raise SelectionError(
            f"hidden-cause failures per band {dict(per_band)}, need {MIN_HIDDEN_PER_BAND}"
        )
    return sorted(frozen, key=lambda t: t.seed)


def load_candidates(path: Path) -> list[Candidate]:
    """Executed trials from a labels file written by sim.counterfactual"""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return [
        Candidate(int(r["seed"]), Outcome(r["outcome"]), Cause(r["cause"]) if r["cause"] else None)
        for r in rows
        if r["outcome"]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select and freeze the study's trial set")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="labels CSV")
    parser.add_argument("--out", type=Path, default=DEFAULT_TRIAL_SET, help="trial set CSV")
    args = parser.parse_args(argv)
    frozen = select(load_candidates(args.labels))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        fields = ["seed", "stratum", "outcome", "cause", "band", "confidence"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in frozen:
            writer.writerow(
                {
                    "seed": t.seed,
                    "stratum": sample_trial(t.seed).stratum,
                    "outcome": t.outcome,
                    "cause": t.cause or "",
                    "band": t.band,
                    "confidence": f"{t.confidence:.2f}",
                }
            )
    cells = Counter((str(t.outcome), str(t.cause or "-"), t.band) for t in frozen)
    for (outcome, cause, band), n in sorted(cells.items()):
        print(f"{outcome:16s} {cause:8s} {band:4s} {n}")
    print(f"{len(frozen)} trials -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
