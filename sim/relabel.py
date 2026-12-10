"""Second labels for the frozen trial set, from the corrected classifier (docs/design.md)
study/trial_set.csv stays as the study used it. study/labels_v2.csv keeps its labels next
to the new outcome and cause, and marks the trials left out of the analysis: those whose
container was never released, a simulation artefact
Make it with: python -m sim.relabel
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from sim.classifier import Outcome
from sim.counterfactual import Cause, simulate_outcome
from sim.trial import sample_trial

TRIAL_SET = Path("study/trial_set.csv")
DEFAULT_OUT = Path("study/labels_v2.csv")
FIELDS = ["seed", "outcome_v1", "cause_v1", "outcome", "cause", "excluded", "note"]


def needs_nominal(outcome: Outcome | None) -> bool:
    """Only failures that stay in the analysis need a rerun at nominal hidden values"""
    return outcome not in (None, Outcome.SUCCESS, Outcome.NOT_RELEASED)


def label_row(
    row: dict[str, str], outcome: Outcome | None, nominal: Outcome | None
) -> dict[str, str]:
    """New labels for one trial-set row; the cause follows sim.counterfactual.cause_of"""
    cause: Cause | None = None
    note = ""
    if outcome == Outcome.NOT_RELEASED:
        note = "not released: simulation artefact"
    elif needs_nominal(outcome):
        if nominal == Outcome.NOT_RELEASED:
            note = "nominal rerun not released: cause unknown"
        else:
            cause = Cause.HIDDEN if nominal == Outcome.SUCCESS else Cause.VISIBLE
    return {
        "seed": row["seed"],
        "outcome_v1": row["outcome"],
        "cause_v1": row["cause"],
        "outcome": outcome or "",
        "cause": cause or "",
        "excluded": "yes" if outcome == Outcome.NOT_RELEASED else "no",
        "note": note,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relabel the trial set with the fixed classifier")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="CSV file to write")
    args = parser.parse_args(argv)
    with TRIAL_SET.open() as f:
        rows = list(csv.DictReader(f))
    labelled = []
    for number, row in enumerate(rows, start=1):
        trial = sample_trial(int(row["seed"]))
        outcome = simulate_outcome(trial)
        nominal = simulate_outcome(trial.at_nominal()) if needs_nominal(outcome) else None
        labelled.append(label_row(row, outcome, nominal))
        print(f"{number}/{len(rows)}", end="\r")
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(labelled)
    kept = [r for r in labelled if r["excluded"] == "no"]
    changed = sum(r["outcome"] != r["outcome_v1"] for r in labelled)
    print(f"\nwritten {args.out}: {len(labelled)} trials, {changed} changed, {len(kept)} kept")
    counts = Counter((r["outcome"], r["cause"] or "-") for r in kept)
    for (label, why), n in sorted(counts.items()):
        print(f"    {label:15s} {why:8s} {n}")
    print(f"kept trials with unknown cause: {sum(bool(r['note']) for r in kept)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
