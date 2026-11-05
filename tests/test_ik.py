import math

import mujoco
import numpy as np
import pytest

from sim.container import ContainerParams
from sim.ik import (
    ARM_DOF,
    POS_TOLERANCE,
    ROT_TOLERANCE,
    _solve_from,
    ik_candidates,
    side_grasp_quat,
    solve_ik,
    tcp_pose,
)
from sim.scene import TABLE_GEOM, build_scene, reset_to_home


def scene_at_home() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = build_scene(ContainerParams(), (0.5, -0.2), (0.5, 0.2), None)
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    return model, data


def angle_between(q1: np.ndarray, q2: np.ndarray) -> float:
    return 2 * math.acos(min(1.0, abs(float(np.dot(q1, q2)))))


def robot_parts_on_table(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> set[str]:
    """Names of robot bodies touching the table with the arm at `qpos`."""
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qpos[:ARM_DOF] = qpos
    mujoco.mj_forward(model, probe)
    table = model.geom(TABLE_GEOM).id
    robot_root = model.body("link0").id
    parts: set[str] = set()
    for contact in probe.contact[: probe.ncon]:
        if table not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == table else contact.geom1
        body = model.geom_bodyid[other]
        if model.body_rootid[body] == robot_root:
            parts.add(model.body(body).name)
    return parts


def test_tcp_is_midway_between_the_finger_pads() -> None:
    model, data = scene_at_home()
    left = data.geom_xpos[_first_pad(model, "left_finger")]
    right = data.geom_xpos[_first_pad(model, "right_finger")]
    pos, _ = tcp_pose(model, data)
    np.testing.assert_allclose(pos, (left + right) / 2, atol=1e-4)


def _first_pad(model: mujoco.MjModel, finger: str) -> int:
    body = model.body(finger).id
    boxes = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    return boxes[0]  # fingertip_pad_collision_1, the large central pad


def test_side_grasp_points_the_hand_along_the_approach_direction() -> None:
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, side_grasp_quat(math.radians(30)))
    hand_z = rot.reshape(3, 3)[:, 2]
    expected = [math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0]
    np.testing.assert_allclose(hand_z, expected, atol=1e-12)


@pytest.mark.parametrize("distance", [0.35, 0.85])
@pytest.mark.parametrize("bearing_deg", [-45, 45])
@pytest.mark.parametrize("yaw_offset_deg", [-45, 45])
@pytest.mark.parametrize("height", [0.05, 0.08])
def test_reaches_side_grasps_across_the_design_range(
    distance: float, bearing_deg: float, yaw_offset_deg: float, height: float
) -> None:
    model, data = scene_at_home()
    bearing = math.radians(bearing_deg)
    target_pos = np.array([distance * math.cos(bearing), distance * math.sin(bearing), height])
    target_quat = side_grasp_quat(bearing + math.radians(yaw_offset_deg))

    result = solve_ik(model, data, target_pos, target_quat)

    assert result.success
    data.qpos[:ARM_DOF] = result.qpos
    mujoco.mj_kinematics(model, data)
    pos, quat = tcp_pose(model, data)
    assert np.linalg.norm(pos - target_pos) < POS_TOLERANCE
    assert angle_between(quat, target_quat) < ROT_TOLERANCE
    low, high = model.jnt_range[:ARM_DOF, 0], model.jnt_range[:ARM_DOF, 1]
    assert np.all(result.qpos >= low) and np.all(result.qpos <= high)


def test_unreachable_target_reports_failure() -> None:
    model, data = scene_at_home()
    result = solve_ik(model, data, np.array([2.0, 0.0, 0.5]), side_grasp_quat(0.0))
    assert not result.success
    assert result.pos_error > 0.5


def test_does_not_change_the_simulation_state() -> None:
    model, data = scene_at_home()
    before = data.qpos.copy()
    solve_ik(model, data, np.array([0.5, 0.0, 0.05]), side_grasp_quat(0.0))
    np.testing.assert_array_equal(data.qpos, before)


def test_is_deterministic_when_restarts_are_needed() -> None:
    model, data = scene_at_home()
    target = np.array([0.35, 0.0, 0.08])
    quat = side_grasp_quat(0.0)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    assert not _solve_from(model, scratch, target, quat).success  # first attempt fails
    first = solve_ik(model, data, target, quat)
    assert first.success
    second = solve_ik(model, data, target, quat)
    np.testing.assert_array_equal(first.qpos, second.qpos)


@pytest.mark.parametrize("distance", [0.35, 0.85])
@pytest.mark.parametrize("bearing_deg", [-45, 45])
@pytest.mark.parametrize("yaw_offset_deg", [-45, 45])
@pytest.mark.parametrize("height", [0.05, 0.08])
def test_side_grasps_keep_the_robot_off_the_table(
    distance: float, bearing_deg: float, yaw_offset_deg: float, height: float
) -> None:
    model, data = scene_at_home()
    bearing = math.radians(bearing_deg)
    target_pos = np.array([distance * math.cos(bearing), distance * math.sin(bearing), height])
    target_quat = side_grasp_quat(bearing + math.radians(yaw_offset_deg))

    result = solve_ik(model, data, target_pos, target_quat)

    assert result.success
    parts = robot_parts_on_table(model, data, result.qpos)
    assert not parts, f"on table: {sorted(parts)}, joints {np.round(result.qpos, 2).tolist()}"


def test_ik_candidates_are_distinct_successes_starting_with_solve_ik() -> None:
    model, data = scene_at_home()
    target = np.array([0.5, 0.0, 0.2])
    quat = side_grasp_quat(0.0)
    candidates = ik_candidates(model, data, target, quat, 5)
    assert len(candidates) >= 2
    np.testing.assert_array_equal(candidates[0], solve_ik(model, data, target, quat).qpos)
    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            assert np.linalg.norm(a - b) > 0.1
