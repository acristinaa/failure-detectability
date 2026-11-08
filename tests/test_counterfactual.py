import csv
import dataclasses
from pathlib import Path

import pytest

from sim import harness
from sim.classifier import Outcome
from sim.container import ContainerParams
from sim.counterfactual import Cause, cause_of, main
from sim.planner import GraspPlan
from sim.trial import Trial

NOMINAL = GraspPlan(
    start=(0.5, -0.2),
    target=(0.5, 0.2),
    grasp_height=0.65,
    approach_yaw=0.0,
    axis_offset=0.0,
    approach_velocity=0.1,
    transport_velocity=0.2,
)
UNUSUAL = ContainerParams(wall_thickness=0.002, friction=0.3, com_offset=0.015, fill_level=0.9)
TRIAL = Trial(0, NOMINAL, None, "cup", UNUSUAL)


class FakeNominal:
    """Stands in for the simulated nominal rerun and records what it was asked to run"""

    def __init__(self, outcome: Outcome | None) -> None:
        self.outcome = outcome
        self.calls: list[Trial] = []

    def __call__(self, trial: Trial) -> Outcome | None:
        self.calls.append(trial)
        return self.outcome


@pytest.mark.parametrize("outcome", [Outcome.SUCCESS, None])
def test_successes_and_unexecuted_trials_get_no_cause_and_no_rerun(
    outcome: Outcome | None,
) -> None:
    fake = FakeNominal(Outcome.SUCCESS)
    assert cause_of(TRIAL, outcome, fake) is None
    assert fake.calls == []


def test_failure_that_succeeds_at_nominal_has_a_hidden_cause() -> None:
    fake = FakeNominal(Outcome.SUCCESS)
    assert cause_of(TRIAL, Outcome.SPILL, fake) == Cause.HIDDEN


@pytest.mark.parametrize("nominal", [Outcome.SPILL, Outcome.COLLISION, Outcome.PLACEMENT_ERROR])
def test_failure_that_still_fails_at_nominal_has_a_visible_cause(nominal: Outcome) -> None:
    fake = FakeNominal(nominal)
    assert cause_of(TRIAL, Outcome.SPILL, fake) == Cause.VISIBLE


def test_rerun_keeps_the_visible_and_resets_the_hidden_parameters() -> None:
    fake = FakeNominal(Outcome.SUCCESS)
    cause_of(TRIAL, Outcome.SLIP_OR_DROP, fake)
    (rerun,) = fake.calls
    assert rerun.plan == TRIAL.plan
    assert rerun.obstacle_height == TRIAL.obstacle_height
    assert rerun.container == ContainerParams()


def test_simulated_tall_obstacle_collision_has_a_visible_cause() -> None:
    trial = dataclasses.replace(TRIAL, obstacle_height=0.25)
    assert cause_of(trial, Outcome.COLLISION) == Cause.VISIBLE


def test_batch_command_writes_one_labelled_row_per_log(tmp_path: Path) -> None:
    logs = tmp_path / "raw"
    assert harness.main(["--first", "1", "--count", "1", "--out", str(logs)]) == 0
    out = tmp_path / "labels.csv"
    assert main(["--logs", str(logs), "--out", str(out)]) == 0
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert [row["seed"] for row in rows] == ["1"]
    assert rows[0]["outcome"] in {*(o.value for o in Outcome), ""}
    assert rows[0]["cause"] in {*(c.value for c in Cause), ""}
