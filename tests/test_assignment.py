import csv
from collections import Counter
from pathlib import Path

import pytest

from sim.assignment import PARTICIPANTS, REVIEWS_PER_TRIAL, AssignmentError, Slot, assign, main
from sim.classifier import Outcome
from sim.counterfactual import Cause
from sim.trial_set import QUOTAS, FrozenTrial

PRACTICE = (900, 901)


def frozen_set() -> list[FrozenTrial]:
    """60 trials shaped like the real set; slip or drop has 6 high and 4 low"""
    trials: list[FrozenTrial] = []
    seed = 0
    for outcome, quota in QUOTAS.items():
        highs = 6 if outcome == Outcome.SLIP_OR_DROP else quota // 2
        for i in range(quota):
            cause = None if outcome == Outcome.SUCCESS else Cause.VISIBLE
            band = "high" if i < highs else "low"
            trials.append(FrozenTrial(seed, outcome, cause, band, 0.9 if band == "high" else 0.5))
            seed += 1
    return trials


def reviews(slots: list[Slot], participant: str | None = None) -> list[Slot]:
    return [s for s in slots if not s.practice and participant in (None, s.participant)]


def test_every_trial_is_reviewed_exactly_twice() -> None:
    counts = Counter(s.seed for s in reviews(assign(frozen_set(), PRACTICE)))
    assert set(counts) == {t.seed for t in frozen_set()}
    assert set(counts.values()) == {REVIEWS_PER_TRIAL}


def test_no_participant_reviews_the_same_trial_twice() -> None:
    slots = assign(frozen_set(), PRACTICE)
    for p in PARTICIPANTS:
        seeds = [s.seed for s in reviews(slots, p)]
        assert len(seeds) == len(set(seeds))


def test_each_participant_gets_8_successes_and_4_of_each_failure_class() -> None:
    by_seed = {t.seed: t for t in frozen_set()}
    slots = assign(frozen_set(), PRACTICE)
    for p in PARTICIPANTS:
        counts = Counter(by_seed[s.seed].outcome for s in reviews(slots, p))
        assert counts == {o: q * REVIEWS_PER_TRIAL // len(PARTICIPANTS) for o, q in QUOTAS.items()}


def test_confidence_bands_are_balanced_per_participant_and_class() -> None:
    by_seed = {t.seed: t for t in frozen_set()}
    slots = assign(frozen_set(), PRACTICE)
    for p in PARTICIPANTS:
        for outcome in QUOTAS:
            bands = Counter(
                by_seed[s.seed].band
                for s in reviews(slots, p)
                if by_seed[s.seed].outcome == outcome
            )
            assert abs(bands["high"] - bands["low"]) <= 2  # off by one trial at most


def test_practice_trials_come_first_for_everyone() -> None:
    slots = assign(frozen_set(), PRACTICE)
    for p in PARTICIPANTS:
        own = sorted((s for s in slots if s.participant == p), key=lambda s: s.position)
        assert [s.position for s in own] == list(range(1, 27))
        assert [(s.seed, s.practice) for s in own[:2]] == [(900, True), (901, True)]
        assert not any(s.practice for s in own[2:])


def test_practice_seeds_must_not_be_in_the_trial_set() -> None:
    with pytest.raises(AssignmentError, match="practice"):
        assign(frozen_set(), (0, 901))


def test_assignment_is_deterministic_and_orders_differ_between_participants() -> None:
    slots = assign(frozen_set(), PRACTICE)
    assert slots == assign(frozen_set(), PRACTICE)
    orders = {tuple(s.seed for s in reviews(slots, p)) for p in PARTICIPANTS}
    assert len(orders) == len(PARTICIPANTS)


def test_assign_command_writes_one_row_per_slot(tmp_path: Path) -> None:
    trial_set = tmp_path / "trial_set.csv"
    with trial_set.open("w", newline="") as f:
        fields = ["seed", "stratum", "outcome", "cause", "band", "confidence"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in frozen_set():
            writer.writerow(
                {
                    "seed": t.seed,
                    "stratum": "full",
                    "outcome": t.outcome,
                    "cause": t.cause or "",
                    "band": t.band,
                    "confidence": t.confidence,
                }
            )
    out = tmp_path / "assignment.csv"
    args = ["--trial-set", str(trial_set), "--practice", "900", "901", "--out", str(out)]
    assert main(args) == 0
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(PARTICIPANTS) * 26
    assert set(rows[0]) == {"participant", "position", "seed", "practice"}
