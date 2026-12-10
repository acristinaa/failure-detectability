from pathlib import Path

from analysis.data import load_reviews
from analysis.measures import (
    Review,
    Trial,
    approval_grid,
    confusion,
    decision_times,
    pair_up,
    per_class,
    per_participant,
    reliance_difference,
    spill_proxy,
    truth,
)

TRIALS = {
    1: Trial(1, "high", "success", "", False),
    2: Trial(2, "low", "success", "", False),
    3: Trial(3, "high", "spill", "hidden", False),
    4: Trial(4, "low", "collision", "visible", False),
    5: Trial(5, "high", "not_released", "", True),
}
REVIEWS = [
    Review("P01", 1, True, "", 4.0),
    Review("P02", 1, False, "spill", 8.0),
    Review("P01", 2, True, "", 6.0),
    Review("P01", 3, True, "", 10.0),
    Review("P02", 3, False, "spill", 20.0),
    Review("P01", 4, False, "collision", 12.0),
    Review("P02", 5, True, "", 3.0),
]
PAIRS = pair_up(REVIEWS, TRIALS)


def test_excluded_trials_are_left_out() -> None:
    assert len(PAIRS) == 6
    assert all(trial.seed != 5 for _, trial in PAIRS)


def test_ground_truth_columns() -> None:
    columns = [truth(TRIALS[seed]) for seed in (1, 3, 4)]
    assert columns == ["would succeed", "hidden cause", "visible cause"]


def test_approval_grid_per_band_and_ground_truth() -> None:
    grid = {(r["band"], r["truth"]): r for r in approval_grid(PAIRS)}
    assert grid[("high", "would succeed")]["reviews"] == 2
    assert grid[("high", "would succeed")]["approval_rate"] == 0.5
    assert grid[("high", "hidden cause")]["approval_rate"] == 0.5
    assert grid[("low", "visible cause")]["approval_rate"] == 0.0


def test_reliance_difference_is_high_minus_low() -> None:
    rows = {r["truth"]: r for r in reliance_difference(PAIRS)}
    assert rows["would succeed"]["difference"] == -0.5  # high 1 of 2, low 1 of 1
    assert rows["hidden cause"]["low"] == ""  # no low-confidence trial in that column
    assert rows["hidden cause"]["difference"] == ""


def test_per_class_sensitivity_and_false_positive_rate() -> None:
    rows = {r["class"]: r for r in per_class(PAIRS)}
    assert rows["success"]["measure"] == "false-positive rate"
    assert rows["success"]["rate"] == 0.333
    assert rows["spill"]["rate"] == 0.5
    assert rows["collision"]["rate"] == 1.0


def test_confusion_counts_actual_class_against_response() -> None:
    counts = {(r["actual"], r["response"]): r["reviews"] for r in confusion(PAIRS)}
    assert counts == {
        ("collision", "collision"): 1,
        ("spill", "approve"): 1,
        ("spill", "spill"): 1,
        ("success", "approve"): 2,
        ("success", "spill"): 1,
    }


def test_decision_times_per_class() -> None:
    rows = {r["class"]: r for r in decision_times(PAIRS)}
    spill = rows["spill"]
    assert (spill["median_s"], spill["q1_s"], spill["q3_s"]) == (15.0, 12.5, 17.5)


def test_per_participant_approval_and_time() -> None:
    rows = {r["participant"]: r for r in per_participant(PAIRS)}
    assert rows["P01"]["approval_rate"] == 0.75
    assert rows["P01"]["median_s"] == 8.0
    assert rows["P02"]["reviews"] == 2  # the excluded trial is not counted


def test_spill_proxy_per_class() -> None:
    rows = {
        r["class"]: r
        for r in spill_proxy([("spill", 10, 2.0), ("spill", 30, 4.0), ("success", 0, 0.1)])
    }
    assert rows["spill"]["trials"] == 2
    assert rows["spill"]["tilt_integral_median"] == 3.0
    assert rows["success"]["escaped_median"] == 0.0


def test_practice_reviews_are_not_loaded(tmp_path: Path) -> None:
    path = tmp_path / "responses.csv"
    path.write_text(
        "participant,position,seed,practice,decision,expected_class,decision_time_s,answered_at\n"
        "P01,1,2,1,approve,,5.0,t\n"
        "P01,3,14,0,reject,spill,7.5,t\n"
    )
    assert load_reviews([path]) == [Review("P01", 14, False, "spill", 7.5)]


def test_approval_grid_counts_trials_as_well_as_reviews() -> None:
    grid = {(r["band"], r["truth"]): r for r in approval_grid(PAIRS)}
    assert grid[("high", "would succeed")]["trials"] == 1  # 2 reviews of one trial
    assert grid[("high", "hidden cause")]["trials"] == 1


def test_per_class_counts_trials_as_well_as_reviews() -> None:
    rows = {r["class"]: r for r in per_class(PAIRS)}
    assert rows["success"]["trials"] == 2
    assert rows["spill"]["trials"] == 1
