import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sim.container import ContainerParams
from sim.controller import PHASES
from sim.harness import TrialLog, load_log, main, run_trial, save_log
from sim.planner import CONTROL_PERIOD, GraspPlan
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
EMPTY = Trial(
    seed=0,
    plan=NOMINAL,
    obstacle_height=None,
    object_label="cup",
    container=ContainerParams(fill_level=0.0),
)


@pytest.fixture(scope="module")
def empty_log() -> TrialLog:
    return run_trial(EMPTY)


def test_logs_one_sample_per_control_step(empty_log: TrialLog) -> None:
    n = len(empty_log.time)
    assert n > 0
    assert np.all(np.diff(empty_log.time) == pytest.approx(CONTROL_PERIOD))
    for array in (empty_log.phase, empty_log.finger_contacts, empty_log.escaped, empty_log.tilt):
        assert array.shape == (n,)
    for array in (empty_log.container_pos, empty_log.container_in_hand):
        assert array.shape == (n, 3)
    assert empty_log.container_quat.shape == (n, 4)
    assert [PHASES[i] for i in dict.fromkeys(empty_log.phase)] == list(PHASES)


def test_nominal_empty_trial_logs_no_collision(empty_log: TrialLog) -> None:
    assert empty_log.completed
    assert not empty_log.robot_table_contact
    assert not empty_log.robot_obstacle_contact
    assert not empty_log.container_obstacle_contact


def test_fingers_hold_the_container_during_transport(empty_log: TrialLog) -> None:
    transport = empty_log.phase == PHASES.index("transport")
    assert np.all(empty_log.finger_contacts[transport] == 2)


def test_tall_obstacle_in_the_path_is_logged_as_a_contact() -> None:
    log = run_trial(dataclasses.replace(EMPTY, obstacle_height=0.25))
    assert log.robot_obstacle_contact or log.container_obstacle_contact


def test_same_trial_gives_the_same_log(empty_log: TrialLog) -> None:
    again = run_trial(EMPTY)
    for field in dataclasses.fields(TrialLog):
        if field.name == "wall_time":
            continue
        a, b = getattr(again, field.name), getattr(empty_log, field.name)
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


def test_log_survives_a_round_trip_through_a_file(empty_log: TrialLog, tmp_path: Path) -> None:
    loaded = load_log(save_log(empty_log, tmp_path))
    for field in dataclasses.fields(TrialLog):
        a, b = getattr(loaded, field.name), getattr(empty_log, field.name)
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


def test_batch_command_writes_one_log_per_seed(tmp_path: Path) -> None:
    assert main(["--first", "3", "--count", "2", "--out", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["trial_00003.npz", "trial_00004.npz"]


def test_trial_stopped_before_the_first_sample_has_correctly_shaped_arrays(
    tmp_path: Path,
) -> None:
    unreachable = dataclasses.replace(NOMINAL, start=(1.5, 0.0))
    log = run_trial(dataclasses.replace(EMPTY, plan=unreachable))
    assert not log.completed
    assert log.time.shape == (0,)
    assert log.container_pos.shape == (0, 3)
    assert log.container_quat.shape == (0, 4)
    assert log.container_in_hand.shape == (0, 3)
    loaded = load_log(save_log(log, tmp_path))
    assert loaded.container_pos.shape == (0, 3)
