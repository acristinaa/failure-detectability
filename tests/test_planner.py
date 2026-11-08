import math

import mujoco
import numpy as np
import pytest

from sim.container import HEIGHT, ContainerParams
from sim.ik import tcp_pose
from sim.planner import (
    CONTROL_PERIOD,
    PLACE_HEIGHT,
    PREGRASP_BACKOFF,
    RETREAT_LIFT,
    TRANSPORT_HEIGHT,
    GraspPlan,
    plan_motion,
    waypoints,
)
from sim.scene import build_scene, reset_to_home
from sim.trial import sample_trial

NOMINAL = GraspPlan(
    start=(0.5, -0.2),
    target=(0.5, 0.2),
    grasp_height=0.65,
    approach_yaw=0.0,
    axis_offset=0.0,
    approach_velocity=0.1,
    transport_velocity=0.2,
)
MAX_JOINT_STEP = 0.2  # rad between consecutive control steps


def scene(plan: GraspPlan) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = build_scene(ContainerParams(fill_level=0.0), plan.start, plan.target, None)
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    return model, data


def test_waypoints_follow_the_controller_design() -> None:
    w = waypoints(NOMINAL)
    grasp_z = NOMINAL.grasp_height * HEIGHT
    yaw = math.atan2(NOMINAL.start[1], NOMINAL.start[0])
    approach = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    np.testing.assert_allclose(w.grasp, [*NOMINAL.start, grasp_z])
    np.testing.assert_allclose(w.pregrasp, w.grasp - PREGRASP_BACKOFF * approach)
    np.testing.assert_allclose(w.lift, [*NOMINAL.start, TRANSPORT_HEIGHT + grasp_z])
    np.testing.assert_allclose(w.above_target, [*NOMINAL.target, TRANSPORT_HEIGHT + grasp_z])
    np.testing.assert_allclose(w.place, [*NOMINAL.target, PLACE_HEIGHT + grasp_z])
    np.testing.assert_allclose(w.retreat, w.place + [0.0, 0.0, RETREAT_LIFT])
    assert w.retreat[2] > HEIGHT


def test_planned_path_has_no_jumps() -> None:
    model, data = scene(NOMINAL)
    result = plan_motion(model, data, NOMINAL)
    assert result.motion is not None, result.reason
    m = result.motion
    path = np.vstack([m.pregrasp, m.approach, m.lift, m.transport, m.lower, m.retreat])
    assert path.shape[1] == 7
    steps = np.abs(np.diff(np.vstack([data.qpos[:7], path]), axis=0))
    assert steps.max() < MAX_JOINT_STEP


@pytest.mark.parametrize("seed", [0, 6])
def test_plans_that_failed_only_from_a_bad_start_can_be_planned(seed: int) -> None:
    plan = sample_trial(seed).plan
    model, data = scene(plan)
    result = plan_motion(model, data, plan)
    assert result.motion is not None, f"{result.failed_phase}: {result.reason}"


def test_plan_whose_straight_line_is_infeasible_fails_with_the_phase_and_point() -> None:
    # Seed 4: every waypoint is reachable, but no start makes the transport line feasible
    plan = sample_trial(4).plan
    model, data = scene(plan)
    result = plan_motion(model, data, plan)
    assert result.motion is None
    assert result.failed_phase == "transport"
    assert result.reason.startswith("IK failed at")


def test_plan_with_an_unreachable_waypoint_fails_with_a_reason() -> None:
    plan = sample_trial(3).plan
    model, data = scene(plan)
    result = plan_motion(model, data, plan)
    assert result.motion is None
    assert result.failed_phase == "pregrasp"
    assert result.reason == "IK failed above the pre-grasp point"


def test_planning_does_not_change_the_simulation_state() -> None:
    model, data = scene(NOMINAL)
    before = data.qpos.copy()
    plan_motion(model, data, NOMINAL)
    np.testing.assert_array_equal(data.qpos, before)


def test_planning_is_deterministic() -> None:
    plan = sample_trial(6).plan
    model, data = scene(plan)
    first, second = plan_motion(model, data, plan), plan_motion(model, data, plan)
    assert first.motion is not None and second.motion is not None
    np.testing.assert_array_equal(first.motion.transport, second.motion.transport)


def test_line_segments_start_and_end_slowly_and_peak_at_the_plan_velocity() -> None:
    model, data = scene(NOMINAL)
    result = plan_motion(model, data, NOMINAL)
    assert result.motion is not None, result.reason
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    points = []
    for q in result.motion.transport:
        probe.qpos[:7] = q
        mujoco.mj_kinematics(model, probe)
        points.append(tcp_pose(model, probe)[0])
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) / CONTROL_PERIOD
    assert speeds.max() == pytest.approx(NOMINAL.transport_velocity, rel=0.05)
    assert speeds[0] < 0.2 * speeds.max()
    assert speeds[-1] < 0.2 * speeds.max()
