"""Reads the study's reviews and the trial labels"""

import csv
from collections.abc import Iterable
from pathlib import Path

from analysis.measures import Review, Trial

RESPONSES = (Path("data/responses/responses.csv"), Path("data/pilot/responses.csv"))
TRIAL_SET = Path("study/trial_set.csv")
LABELS = Path("study/labels_v2.csv")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def load_trials(trial_set: Path = TRIAL_SET, labels: Path = LABELS) -> dict[int, Trial]:
    """Confidence band from the trial set, outcome and cause from labels_v2"""
    bands = {int(r["seed"]): r["band"] for r in _read(trial_set)}
    trials: dict[int, Trial] = {}
    for r in _read(labels):
        seed = int(r["seed"])
        trials[seed] = Trial(seed, bands[seed], r["outcome"], r["cause"], r["excluded"] == "yes")
    return trials


def load_reviews(paths: Iterable[Path] = RESPONSES) -> list[Review]:
    """Every review except practice, study and pilot-mode participants alike (docs/design.md)"""
    reviews: list[Review] = []
    for path in paths:
        for r in _read(path):
            if r["practice"] == "1":
                continue
            reviews.append(
                Review(
                    participant=r["participant"],
                    seed=int(r["seed"]),
                    approved=r["decision"] == "approve",
                    expected_class=r["expected_class"],
                    decision_time=float(r["decision_time_s"]),
                )
            )
    return reviews
