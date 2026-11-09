import csv
from collections import Counter
from pathlib import Path

import pytest

from sim.classifier import Outcome
from sim.counterfactual import Cause
from sim.trial_set import (
    HIDDEN_PER_CLASS,
    HIGH_BAND,
    LOW_BAND,
    MIN_HIDDEN,
    MIN_HIDDEN_PER_BAND,
    QUOTAS,
    Candidate,
    SelectionError,
    main,
    select,
)


def make(outcome: Outcome, cause: Cause | None, count: int, first_seed: int) -> list[Candidate]:
    return [Candidate(first_seed + i, outcome, cause) for i in range(count)]


def pool() -> list[Candidate]:
    """Enough of everything; placement runs out of visible ones, collision has no hidden"""
    return [
        *make(Outcome.SUCCESS, None, 30, 0),
        *make(Outcome.COLLISION, Cause.VISIBLE, 15, 100),
        *make(Outcome.SPILL, Cause.HIDDEN, 6, 200),
        *make(Outcome.SPILL, Cause.VISIBLE, 10, 210),
        *make(Outcome.SLIP_OR_DROP, Cause.HIDDEN, 8, 300),
        *make(Outcome.SLIP_OR_DROP, Cause.VISIBLE, 10, 310),
        *make(Outcome.PLACEMENT_ERROR, Cause.HIDDEN, 8, 400),
        *make(Outcome.PLACEMENT_ERROR, Cause.VISIBLE, 2, 410),
    ]


def test_selection_meets_every_quota() -> None:
    chosen = select(pool())
    assert len(chosen) == sum(QUOTAS.values()) == 60
    assert Counter(t.outcome for t in chosen) == QUOTAS


def test_hidden_cause_failures_are_taken_first_up_to_the_cap() -> None:
    hidden = Counter(t.outcome for t in select(pool()) if t.cause == Cause.HIDDEN)
    assert hidden[Outcome.SPILL] == HIDDEN_PER_CLASS
    assert hidden[Outcome.SLIP_OR_DROP] == HIDDEN_PER_CLASS
    assert hidden[Outcome.PLACEMENT_ERROR] == 8  # visible ones run out, hidden ones fill up
    assert hidden[Outcome.COLLISION] == 0


def test_every_selected_trial_is_a_distinct_candidate() -> None:
    seeds = [t.seed for t in select(pool())]
    assert len(set(seeds)) == len(seeds)
    assert set(seeds) <= {c.seed for c in pool()}


def test_confidence_is_split_in_half_within_every_cell() -> None:
    chosen = select(pool())
    cells = Counter((t.outcome, t.cause) for t in chosen)
    for cell in cells:
        bands = Counter(t.band for t in chosen if (t.outcome, t.cause) == cell)
        assert abs(bands["high"] - bands["low"]) <= 1
    for t in chosen:
        low, high = HIGH_BAND if t.band == "high" else LOW_BAND
        assert low <= t.confidence <= high


def test_hidden_cause_failures_reach_the_minimum_in_total_and_per_band() -> None:
    hidden = [t for t in select(pool()) if t.cause == Cause.HIDDEN]
    assert len(hidden) >= MIN_HIDDEN
    bands = Counter(t.band for t in hidden)
    assert min(bands["high"], bands["low"]) >= MIN_HIDDEN_PER_BAND


def test_selection_is_deterministic_and_independent_of_input_order() -> None:
    assert select(pool()) == select(pool())
    assert select(pool()) == select(list(reversed(pool())))


def test_too_few_candidates_in_a_class_fails_loudly() -> None:
    thin = [c for c in pool() if c.outcome != Outcome.PLACEMENT_ERROR] + make(
        Outcome.PLACEMENT_ERROR, Cause.HIDDEN, 9, 400
    )
    with pytest.raises(SelectionError, match="placement_error"):
        select(thin)


def test_too_few_hidden_cause_failures_fails_loudly() -> None:
    few_hidden = [
        *make(Outcome.SUCCESS, None, 30, 0),
        *make(Outcome.COLLISION, Cause.VISIBLE, 15, 100),
        *make(Outcome.SPILL, Cause.VISIBLE, 15, 200),
        *make(Outcome.SLIP_OR_DROP, Cause.VISIBLE, 15, 300),
        *make(Outcome.PLACEMENT_ERROR, Cause.HIDDEN, 3, 400),
        *make(Outcome.PLACEMENT_ERROR, Cause.VISIBLE, 12, 410),
    ]
    with pytest.raises(SelectionError, match="hidden"):
        select(few_hidden)


def test_freeze_command_writes_the_selected_trials(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "outcome", "cause"])
        writer.writeheader()
        writer.writerow({"seed": 999, "outcome": "", "cause": ""})  # not executed
        for c in pool():
            writer.writerow({"seed": c.seed, "outcome": c.outcome, "cause": c.cause or ""})
    out = tmp_path / "study" / "trial_set.csv"
    assert main(["--labels", str(labels), "--out", str(out)]) == 0
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    assert "999" not in {row["seed"] for row in rows}
    assert set(rows[0]) == {"seed", "stratum", "outcome", "cause", "band", "confidence"}
