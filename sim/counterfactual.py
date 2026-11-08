"""Cause label for a failed trial: rerun with hidden parameters at nominal (docs/design.md)

If the rerun still fails, in any class, the cause is visible; if it succeeds, the
cause is hidden. Successes and unexecuted trials get no cause

Label a batch of logs with: python -m sim.counterfactual --logs data/raw --out data/labels.csv
"""

import argparse
import csv
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from sim.classifier import Outcome, classify
from sim.harness import DEFAULT_OUT, load_log, run_trial
from sim.trial import Trial, sample_trial

DEFAULT_LABELS = Path("data/labels.csv")

NominalOutcome = Callable[[Trial], Outcome | None]


class Cause(StrEnum):
    VISIBLE = "visible"
    HIDDEN = "hidden"


def simulate_outcome(trial: Trial) -> Outcome | None:
    """Outcome of the trial, simulated and classified"""
    return classify(run_trial(trial), trial.plan.target).outcome


def cause_of(
    trial: Trial,
    outcome: Outcome | None,
    nominal_outcome: NominalOutcome = simulate_outcome,
) -> Cause | None:
    """Visible or hidden cause of a failure; None for a success or an unexecuted trial"""
    if outcome is None or outcome == Outcome.SUCCESS:
        return None
    if nominal_outcome(trial.at_nominal()) == Outcome.SUCCESS:
        return Cause.HIDDEN
    return Cause.VISIBLE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify trial logs and label failure causes")
    parser.add_argument("--logs", type=Path, default=DEFAULT_OUT, help="directory of trial logs")
    parser.add_argument("--out", type=Path, default=DEFAULT_LABELS, help="CSV file to write")
    args = parser.parse_args(argv)
    rows: list[dict[str, object]] = []
    for path in sorted(args.logs.glob("trial_*.npz")):
        log = load_log(path)
        trial = sample_trial(log.seed)
        outcome = classify(log, trial.plan.target).outcome
        cause = cause_of(trial, outcome)
        rows.append({"seed": log.seed, "outcome": outcome or "", "cause": cause or ""})
        print(f"seed {log.seed}: {outcome or 'not executed'}, cause {cause or '-'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "outcome", "cause"])
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
