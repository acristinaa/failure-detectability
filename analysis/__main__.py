"""Writes the measures of docs/design.md to results/ as CSV tables
Run with: python -m analysis
Add --spill-proxy to rerun the analysed trials for the spill proxy table (a few minutes).
The tables hold participant IDs, seeds and numbers only, never names
"""

import argparse
import csv
from pathlib import Path

from analysis.data import load_reviews, load_trials
from analysis.measures import (
    Row,
    Trial,
    approval_grid,
    confusion,
    decision_times,
    pair_up,
    per_class,
    per_participant,
    reliance_difference,
    spill_proxy,
)

DEFAULT_OUT = Path("results")


def write(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _spill_proxy(seeds: list[int], trials: dict[int, Trial]) -> list[Row]:
    from sim.harness import run_trial  # imported here: only this table needs the simulation
    from sim.trial import sample_trial

    measured = []
    for seed in seeds:
        log = run_trial(sample_trial(seed))
        measured.append((trials[seed].outcome, int(log.escaped[-1]), log.tilt_integral))
    return spill_proxy(measured)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute the study measures")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory for the tables")
    parser.add_argument("--spill-proxy", action="store_true", help="also rerun trials for it")
    args = parser.parse_args(argv)
    trials = load_trials()
    reviews = load_reviews()
    pairs = pair_up(reviews, trials)
    tables = {
        "approval_grid": approval_grid(pairs),
        "reliance_difference": reliance_difference(pairs),
        "per_class": per_class(pairs),
        "confusion": confusion(pairs),
        "decision_times": decision_times(pairs),
        "per_participant": per_participant(pairs),
    }
    analysed = sorted({trial.seed for _, trial in pairs})
    if args.spill_proxy:
        tables["spill_proxy"] = _spill_proxy(analysed, trials)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(rows, args.out / f"{name}.csv")
    participants = {review.participant for review, _ in pairs}
    print(f"{len(reviews)} reviews loaded, {len(pairs)} analysed")
    print(f"{len(analysed)} trials, {len(participants)} participants, tables in {args.out}/")
    for row in tables["reliance_difference"]:
        print("   ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
