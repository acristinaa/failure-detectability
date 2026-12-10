import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from sim.classifier import (
    PLACEMENT_DISTANCE,
    PLACEMENT_TILT,
    SLIP_DISTANCE,
    SPILL_MARKERS,
    Outcome,
    classify,
)
from sim.container import ContainerParams
from sim.controller import PHASES
from sim.harness import TrialLog, run_trial
from sim.planner import GraspPlan
from sim.trial import Trial, sample_trial

TARGET = (0.5, 0.2)
PER_PHASE = 3
CLOSED = ("lift", "transport", "lower")
SLIPPING = ("lift", "transport")  # in lower the table stops the container while the hand moves on


def phase_mask(phase: str) -> np.ndarray:
    return np.repeat(np.array(PHASES) == phase, PER_PHASE)


def make_log(**changes: Any) -> TrialLog:
    """A clean trial: container held while closed, placed upright at the target"""
    n = PER_PHASE * len(PHASES)
    phase = np.repeat(np.arange(len(PHASES)), PER_PHASE)
    holding = np.isin(phase, [PHASES.index(p) for p in ("close", *CLOSED, "open")])
    log = TrialLog(
        seed=0,
        completed=True,
        last_phase="retreat",
        reason="",
        gate_timeouts=(),
        time=np.arange(1, n + 1) * 0.02,
        phase=phase,
        container_pos=np.tile([*TARGET, 0.0], (n, 1)),
        container_quat=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        container_in_hand=np.tile([0.0, 0.0, 0.1], (n, 1)),
        finger_contacts=np.where(holding, 2, 0),
        escaped=np.zeros(n, dtype=int),
        tilt=np.zeros(n),
        tilt_integral=0.0,
        robot_table_contact=False,
        robot_obstacle_contact=False,
        container_obstacle_contact=False,
        wall_time=1.0,
    )
    return dataclasses.replace(log, **changes)


def shifted_in_hand(phase: str, distance: float) -> np.ndarray:
    in_hand = make_log().container_in_hand.copy()
    in_hand[phase_mask(phase)] += [0.0, 0.0, -distance]
    return in_hand


def fingers_during(phase: str, count: int) -> np.ndarray:
    fingers = make_log().finger_contacts.copy()
    fingers[phase_mask(phase)] = count
    return fingers


def escaped_at(index: int, count: int) -> np.ndarray:
    escaped = make_log().escaped.copy()
    escaped[index] = count
    return escaped


def raised_at_end(height: float, tilt: float = 0.0) -> dict[str, np.ndarray]:
    pos = make_log().container_pos.copy()
    pos[-1, 2] += height
    tilts = make_log().tilt.copy()
    tilts[-1] = tilt
    return {"container_pos": pos, "tilt": tilts}


def test_clean_trial_is_a_success() -> None:
    assert classify(make_log(), TARGET).outcome == Outcome.SUCCESS


@pytest.mark.parametrize(
    "flag", ["robot_table_contact", "robot_obstacle_contact", "container_obstacle_contact"]
)
def test_any_collision_flag_is_a_collision(flag: str) -> None:
    assert classify(make_log(**{flag: True}), TARGET).outcome == Outcome.COLLISION


@pytest.mark.parametrize("phase", SLIPPING)
def test_slip_beyond_the_limit_while_carried_is_slip_or_drop(phase: str) -> None:
    log = make_log(container_in_hand=shifted_in_hand(phase, SLIP_DISTANCE + 0.005))
    assert classify(log, TARGET).outcome == Outcome.SLIP_OR_DROP


def test_container_stopped_by_the_table_while_lowering_is_not_slip() -> None:
    # Found by checking labels by eye: every slip_or_drop trial in the trial set was this
    log = make_log(container_in_hand=shifted_in_hand("lower", SLIP_DISTANCE + 0.01))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


def test_slip_within_the_limit_is_not_slip() -> None:
    log = make_log(container_in_hand=shifted_in_hand("transport", SLIP_DISTANCE - 0.005))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


def test_movement_in_the_hand_before_the_grasp_is_not_slip() -> None:
    log = make_log(container_in_hand=shifted_in_hand("approach", 0.05))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


@pytest.mark.parametrize("phase", CLOSED)
def test_losing_both_fingers_while_closed_is_slip_or_drop(phase: str) -> None:
    log = make_log(finger_contacts=fingers_during(phase, 0))
    assert classify(log, TARGET).outcome == Outcome.SLIP_OR_DROP


def test_one_finger_still_touching_is_not_a_drop() -> None:
    log = make_log(finger_contacts=fingers_during("transport", 1))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


def test_container_still_up_in_the_gripper_at_the_end_is_not_released() -> None:
    log = make_log(**raised_at_end(0.05))
    assert classify(log, TARGET).outcome == Outcome.NOT_RELEASED


def test_small_rise_at_the_end_is_not_a_failure_to_release() -> None:
    log = make_log(**raised_at_end(0.01))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


def test_container_lying_on_its_side_is_not_a_failure_to_release() -> None:
    # Lying down raises the base centre by about one radius, as in the spill trials
    log = make_log(**raised_at_end(0.03, tilt=math.pi / 2))
    assert classify(log, TARGET).outcome == Outcome.PLACEMENT_ERROR


def test_escaped_markers_at_the_end_are_a_spill() -> None:
    log = make_log(escaped=escaped_at(-1, SPILL_MARKERS))
    assert classify(log, TARGET).outcome == Outcome.SPILL


def test_fewer_escaped_markers_than_the_limit_are_not_a_spill() -> None:
    log = make_log(escaped=escaped_at(-1, SPILL_MARKERS - 1))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


def test_only_the_final_escaped_count_matters() -> None:
    log = make_log(escaped=escaped_at(5, 10))
    assert classify(log, TARGET).outcome == Outcome.SUCCESS


def test_final_position_beyond_the_limit_is_a_placement_error() -> None:
    pos = make_log().container_pos.copy()
    pos[-1, 0] += PLACEMENT_DISTANCE + 0.005
    assert classify(make_log(container_pos=pos), TARGET).outcome == Outcome.PLACEMENT_ERROR


def test_final_position_within_the_limit_is_a_success() -> None:
    pos = make_log().container_pos.copy()
    pos[-1, 0] += PLACEMENT_DISTANCE - 0.005
    assert classify(make_log(container_pos=pos), TARGET).outcome == Outcome.SUCCESS


def test_final_tilt_beyond_the_limit_is_a_placement_error() -> None:
    tilt = make_log().tilt.copy()
    tilt[-1] = PLACEMENT_TILT + 0.05
    assert classify(make_log(tilt=tilt), TARGET).outcome == Outcome.PLACEMENT_ERROR


def test_the_first_class_in_table_order_wins() -> None:
    pos = make_log().container_pos.copy()
    pos[-1, 0] += 0.1
    slip = shifted_in_hand("transport", 0.05)
    spill = escaped_at(-1, 5)
    everything = {"container_in_hand": slip, "escaped": spill, "container_pos": pos}
    assert (
        classify(make_log(robot_table_contact=True, **everything), TARGET).outcome
        == Outcome.COLLISION
    )
    assert classify(make_log(**everything), TARGET).outcome == Outcome.SPILL
    slip_and_misplaced = {"container_in_hand": slip, "container_pos": pos}
    assert classify(make_log(**slip_and_misplaced), TARGET).outcome == Outcome.SLIP_OR_DROP
    spill_and_misplaced = {"escaped": spill, "container_pos": pos}
    assert classify(make_log(**spill_and_misplaced), TARGET).outcome == Outcome.SPILL


def test_not_released_comes_after_collision_and_before_the_rest() -> None:
    raised = raised_at_end(0.05)
    rest = {"container_in_hand": shifted_in_hand("transport", 0.05), "escaped": escaped_at(-1, 5)}
    hit = make_log(robot_obstacle_contact=True, **raised, **rest)
    assert classify(hit, TARGET).outcome == Outcome.COLLISION
    assert classify(make_log(**raised, **rest), TARGET).outcome == Outcome.NOT_RELEASED


def test_trial_that_was_not_executed_has_no_outcome() -> None:
    empty = make_log(
        completed=False,
        time=np.empty(0),
        phase=np.empty(0, dtype=int),
        container_pos=np.empty((0, 3)),
        container_quat=np.empty((0, 4)),
        container_in_hand=np.empty((0, 3)),
        finger_contacts=np.empty(0, dtype=int),
        escaped=np.empty(0, dtype=int),
        tilt=np.empty(0),
    )
    assert classify(empty, TARGET).outcome is None


def test_measured_values_are_reported() -> None:
    pos = make_log().container_pos.copy()
    pos[-1, 0] += 0.01
    pos[-1, 2] += 0.015
    log = make_log(
        container_in_hand=shifted_in_hand("transport", 0.012),
        escaped=escaped_at(-1, 1),
        container_pos=pos,
        tilt_integral=0.3,
    )
    result = classify(log, TARGET)
    assert result.max_slip == pytest.approx(0.012)
    assert result.escaped == 1
    assert result.placement_distance == pytest.approx(0.01)
    assert result.final_rise == pytest.approx(0.015)
    assert result.final_tilt == pytest.approx(0.0)
    assert result.tilt_integral == pytest.approx(0.3)


NOMINAL = GraspPlan(
    start=(0.5, -0.2),
    target=TARGET,
    grasp_height=0.65,
    approach_yaw=0.0,
    axis_offset=0.0,
    approach_velocity=0.1,
    transport_velocity=0.2,
)
EMPTY = Trial(0, NOMINAL, None, "cup", ContainerParams(fill_level=0.0))


def test_simulated_nominal_empty_trial_is_a_success() -> None:
    result = classify(run_trial(EMPTY), TARGET)
    assert result.outcome == Outcome.SUCCESS, result


def test_simulated_tall_obstacle_in_the_path_is_a_collision() -> None:
    trial = dataclasses.replace(EMPTY, obstacle_height=0.25)
    assert classify(run_trial(trial), TARGET).outcome == Outcome.COLLISION


def test_simulated_transport_at_0_30_keeps_the_container() -> None:
    fast = dataclasses.replace(NOMINAL, transport_velocity=0.30)
    result = classify(run_trial(Trial(0, fast, None, "cup", ContainerParams())), TARGET)
    assert result.outcome == Outcome.SUCCESS, result


def test_simulated_retreat_does_not_drag_the_container() -> None:
    # Seed 14: the old retreat (10 cm back along the approach) dragged it about 8 cm
    # Only sideways movement is checked here; the lift on retreat is the next test
    log = run_trial(sample_trial(14))
    released = np.flatnonzero(log.phase == PHASES.index("open"))[-1]
    moved = np.linalg.norm(log.container_pos[-1, :2] - log.container_pos[released, :2])
    assert moved < 0.01


def test_simulated_seed_14_is_not_released() -> None:
    # Known limitation (docs/design.md): the closed fingers sink into the wall, and the
    # left one still holds the container when the hand retreats
    trial = sample_trial(14)
    result = classify(run_trial(trial), trial.plan.target)
    assert result.outcome == Outcome.NOT_RELEASED, result
