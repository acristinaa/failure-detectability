from sim.classifier import Outcome
from sim.relabel import label_row, needs_nominal

ROW = {"seed": "14", "stratum": "full", "outcome": "placement_error", "cause": "hidden"}


def test_not_released_is_excluded_without_a_cause() -> None:
    out = label_row(ROW, Outcome.NOT_RELEASED, None)
    assert out["excluded"] == "yes"
    assert out["cause"] == ""


def test_old_labels_are_kept_next_to_the_new_ones() -> None:
    out = label_row(ROW, Outcome.NOT_RELEASED, None)
    expected = ("14", "placement_error", "hidden", "not_released")
    assert (out["seed"], out["outcome_v1"], out["cause_v1"], out["outcome"]) == expected


def test_success_has_no_cause_and_stays_in() -> None:
    out = label_row(ROW, Outcome.SUCCESS, None)
    assert out["excluded"] == "no"
    assert out["cause"] == ""


def test_failure_that_succeeds_at_nominal_has_a_hidden_cause() -> None:
    assert label_row(ROW, Outcome.SPILL, Outcome.SUCCESS)["cause"] == "hidden"


def test_failure_that_still_fails_at_nominal_has_a_visible_cause() -> None:
    assert label_row(ROW, Outcome.COLLISION, Outcome.COLLISION)["cause"] == "visible"


def test_failure_whose_nominal_rerun_is_not_released_has_no_cause() -> None:
    out = label_row(ROW, Outcome.SPILL, Outcome.NOT_RELEASED)
    assert out["cause"] == ""
    assert out["excluded"] == "no"
    assert "cause unknown" in out["note"]


def test_only_failures_that_stay_in_need_a_nominal_rerun() -> None:
    outcomes = (None, Outcome.SUCCESS, Outcome.NOT_RELEASED, Outcome.SPILL)
    assert [needs_nominal(o) for o in outcomes] == [False, False, False, True]
