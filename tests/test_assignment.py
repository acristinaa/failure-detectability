import csv
from collections import Counter
from pathlib import Path

import pytest

from sim.assignment import (
    BLOCKS,
    DEFAULT_ASSIGNMENT,
    PARTICIPANTS,
    PILOTS,
    REVIEWS_PER_TRIAL,
    AssignmentError,
    Slot,
    assign,
    load_trial_set,
    main,
)
from sim.classifier import Outcome
from sim.counterfactual import Cause
from sim.trial_set import DEFAULT_TRIAL_SET, QUOTAS, FrozenTrial

PRACTICE = (900, 901)
STUDY_PRACTICE = (2, 5)
STUDY_SET = load_trial_set(DEFAULT_TRIAL_SET)
# (high, low) per block and class in the frozen set; block A takes the extra high trial
BLOCK_BANDS = {
    "A": {
        Outcome.SUCCESS: (5, 5),
        Outcome.COLLISION: (3, 2),
        Outcome.SPILL: (2, 3),
        Outcome.SLIP_OR_DROP: (3, 2),
        Outcome.PLACEMENT_ERROR: (3, 2),
    },
    "B": {
        Outcome.SUCCESS: (5, 5),
        Outcome.COLLISION: (2, 3),
        Outcome.SPILL: (3, 2),
        Outcome.SLIP_OR_DROP: (3, 2),
        Outcome.PLACEMENT_ERROR: (2, 3),
    },
}
BLOCK_TOTALS = {"A": (16, 14), "B": (15, 15)}
BLOCK_HIDDEN = {"A": 8, "B": 9}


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


def block_of(participant: str) -> str:
    return "A" if participant in BLOCKS[0] else "B"


def test_blocks_are_p01_to_p04_and_p05_to_p08() -> None:
    assert PARTICIPANTS == tuple(f"P{i:02d}" for i in range(1, 9))
    assert BLOCKS == (PARTICIPANTS[:4], PARTICIPANTS[4:])
    assert REVIEWS_PER_TRIAL == 4


def test_every_trial_is_reviewed_exactly_four_times() -> None:
    counts = Counter(s.seed for s in reviews(assign(STUDY_SET, STUDY_PRACTICE)))
    assert set(counts) == {t.seed for t in STUDY_SET}
    assert set(counts.values()) == {4}
    assert sum(counts.values()) == 240


def test_no_participant_reviews_the_same_trial_twice() -> None:
    slots = assign(STUDY_SET, STUDY_PRACTICE)
    for p in PARTICIPANTS:
        seeds = [s.seed for s in reviews(slots, p)]
        assert len(seeds) == len(set(seeds)) == 30


def test_a_block_shares_its_30_trials_and_the_blocks_split_the_set() -> None:
    slots = assign(STUDY_SET, STUDY_PRACTICE)
    halves = []
    for block in BLOCKS:
        sets = {frozenset(s.seed for s in reviews(slots, p)) for p in block}
        assert len(sets) == 1
        halves.append(sets.pop())
    assert not halves[0] & halves[1]
    assert halves[0] | halves[1] == {t.seed for t in STUDY_SET}


def test_each_participant_gets_10_successes_and_5_of_each_failure_class() -> None:
    by_seed = {t.seed: t for t in STUDY_SET}
    slots = assign(STUDY_SET, STUDY_PRACTICE)
    for p in PARTICIPANTS:
        counts = Counter(by_seed[s.seed].outcome for s in reviews(slots, p))
        assert counts == {
            Outcome.SUCCESS: 10,
            Outcome.COLLISION: 5,
            Outcome.SPILL: 5,
            Outcome.SLIP_OR_DROP: 5,
            Outcome.PLACEMENT_ERROR: 5,
        }


def test_confidence_bands_per_block_and_class_are_exact() -> None:
    by_seed = {t.seed: t for t in STUDY_SET}
    slots = assign(STUDY_SET, STUDY_PRACTICE)
    for p in PARTICIPANTS:
        own = [by_seed[s.seed] for s in reviews(slots, p)]
        for outcome, (high, low) in BLOCK_BANDS[block_of(p)].items():
            bands = Counter(t.band for t in own if t.outcome == outcome)
            assert (bands["high"], bands["low"]) == (high, low), (p, outcome)
        bands = Counter(t.band for t in own)
        assert (bands["high"], bands["low"]) == BLOCK_TOTALS[block_of(p)], p


def test_each_5_trial_class_has_four_participants_with_3_high_and_four_with_2() -> None:
    by_seed = {t.seed: t for t in STUDY_SET}
    slots = assign(STUDY_SET, STUDY_PRACTICE)
    for outcome in (Outcome.COLLISION, Outcome.SPILL, Outcome.PLACEMENT_ERROR):
        highs = Counter(
            sum(
                by_seed[s.seed].band == "high"
                for s in reviews(slots, p)
                if by_seed[s.seed].outcome == outcome
            )
            for p in PARTICIPANTS
        )
        assert highs == {3: 4, 2: 4}, outcome


def test_hidden_cause_trials_split_8_and_9_between_the_blocks() -> None:
    by_seed = {t.seed: t for t in STUDY_SET}
    slots = assign(STUDY_SET, STUDY_PRACTICE)
    for p in PARTICIPANTS:
        hidden = sum(by_seed[s.seed].cause == Cause.HIDDEN for s in reviews(slots, p))
        assert hidden == BLOCK_HIDDEN[block_of(p)], p


def test_pilots_reuse_one_sequence_from_each_block_and_are_not_in_the_assignment() -> None:
    assert PILOTS == {"X01": "P01", "X02": "P05"}  # block A and block B
    assert {s.participant for s in assign(STUDY_SET, STUDY_PRACTICE)} == set(PARTICIPANTS)


def test_the_study_assignment_file_is_up_to_date() -> None:
    with DEFAULT_ASSIGNMENT.open() as f:
        rows = [
            Slot(r["participant"], int(r["position"]), int(r["seed"]), r["practice"] == "1")
            for r in csv.DictReader(f)
        ]
    assert rows == assign(STUDY_SET, STUDY_PRACTICE)


def test_practice_trials_come_first_for_everyone() -> None:
    slots = assign(frozen_set(), PRACTICE)
    for p in PARTICIPANTS:
        own = sorted((s for s in slots if s.participant == p), key=lambda s: s.position)
        assert [s.position for s in own] == list(range(1, 33))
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
    assert len(rows) == len(PARTICIPANTS) * 32
    assert set(rows[0]) == {"participant", "position", "seed", "practice"}
