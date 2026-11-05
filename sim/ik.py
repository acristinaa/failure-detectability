"""Inverse kinematics for the Panda tool centre point (TCP), by damped least squares.

The TCP is the point midway between the two finger pads. Menagerie's model has no
site there, so it is defined as a fixed offset in the hand body's frame.

A solution is accepted only if no robot part touches the table (the world body).
Several arm postures can reach the same pose; some twist the arm onto the table.
Contacts with other bodies (container, obstacle) are not checked here.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

HAND_BODY = "hand"
ROBOT_ROOT_BODY = "link0"
WORLD_BODY = 0
TCP_OFFSET = np.array([0.0, 0.0, 0.1029])  # m, hand frame, centre of the finger pads
ARM_DOF = 7
HOME_KEY = "home"

DAMPING = 0.05
MAX_STEP = 0.2  # rad, largest joint change per iteration
MAX_ITERATIONS = 300
POS_TOLERANCE = 1e-4  # m
ROT_TOLERANCE = 1e-3  # rad
RESTARTS = 30  # extra start configurations, tried only if the first attempt fails
RESTART_SEED = 0
RESTART_SPREAD = (0.3, 1.5)  # rad, restarts spread from close to far around home
DISTINCT_SOLUTIONS = 0.1  # rad, minimum distance between two IK candidates

Vec = NDArray[np.float64]


@dataclass(frozen=True)
class IKResult:
    qpos: Vec  # 7 arm joint angles
    success: bool  # pose reached and the robot is off the table
    pos_error: float  # m
    rot_error: float  # rad


def side_grasp_quat(approach_yaw: float) -> Vec:
    """Hand orientation for a side grasp of an upright container
    The hand points horizontally along `approach_yaw` (rad, world frame) and the
    fingers close horizontally, perpendicular to the approach direction.
    """
    approach = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0])
    closing = np.array([-math.sin(approach_yaw), math.cos(approach_yaw), 0.0])
    rot = np.column_stack([np.cross(closing, approach), closing, approach])
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


def home_posture(model: mujoco.MjModel) -> Vec:
    """Arm joint angles of Menagerie's home keyframe"""
    result: Vec = model.key_qpos[model.key(HOME_KEY).id][:ARM_DOF].copy()
    return result


def tcp_pose(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[Vec, Vec]:
    """World position (3,) and orientation quaternion (4,, w first) of the TCP"""
    hand = model.body(HAND_BODY).id
    rot = data.xmat[hand].reshape(3, 3)
    pos = data.xpos[hand] + rot @ TCP_OFFSET
    return pos, data.xquat[hand].copy()


def robot_touches_table(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """True if any robot geom touches a geom of the world body, i.e. the table"""
    mujoco.mj_fwdPosition(model, data)
    robot = model.body(ROBOT_ROOT_BODY).id
    for contact in data.contact[: data.ncon]:
        bodies = model.geom_bodyid[[contact.geom1, contact.geom2]]
        if WORLD_BODY in bodies and robot in model.body_rootid[bodies]:
            return True
    return False


def _pose_error(
    model: mujoco.MjModel, data: mujoco.MjData, target_pos: Vec, target_quat: Vec
) -> Vec:
    pos, quat = tcp_pose(model, data)
    conj = np.empty(4)
    mujoco.mju_negQuat(conj, quat)
    diff = np.empty(4)
    mujoco.mju_mulQuat(diff, target_quat, conj)
    rot_err = np.empty(3)
    mujoco.mju_quat2Vel(rot_err, diff, 1.0)
    return np.concatenate([target_pos - pos, rot_err])


def _solve_from(
    model: mujoco.MjModel, scratch: mujoco.MjData, target_pos: Vec, target_quat: Vec
) -> IKResult:
    hand = model.body(HAND_BODY).id
    low, high = model.jnt_range[:ARM_DOF, 0], model.jnt_range[:ARM_DOF, 1]
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    for _ in range(MAX_ITERATIONS):
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        err = _pose_error(model, scratch, target_pos, target_quat)
        if np.linalg.norm(err[:3]) < POS_TOLERANCE and np.linalg.norm(err[3:]) < ROT_TOLERANCE:
            break
        pos, _ = tcp_pose(model, scratch)
        mujoco.mj_jac(model, scratch, jacp, jacr, pos, hand)
        jac = np.vstack([jacp[:, :ARM_DOF], jacr[:, :ARM_DOF]])
        step = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING**2 * np.eye(6), err)
        largest = np.max(np.abs(step))
        if largest > MAX_STEP:
            step *= MAX_STEP / largest
        scratch.qpos[:ARM_DOF] = np.clip(scratch.qpos[:ARM_DOF] + step, low, high)
    mujoco.mj_kinematics(model, scratch)
    err = _pose_error(model, scratch, target_pos, target_quat)
    pos_error, rot_error = float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))
    reached = pos_error < POS_TOLERANCE and rot_error < ROT_TOLERANCE
    return IKResult(
        qpos=scratch.qpos[:ARM_DOF].copy(),
        success=reached and not robot_touches_table(model, scratch),
        pos_error=pos_error,
        rot_error=rot_error,
    )


def _start_configurations(model: mujoco.MjModel, data: mujoco.MjData) -> Iterator[Vec]:
    """The arm configuration in `data`, then RESTARTS seeded ones around home, close to far"""
    yield data.qpos[:ARM_DOF].copy()
    rng = np.random.default_rng(RESTART_SEED)
    low, high = model.jnt_range[:ARM_DOF, 0], model.jnt_range[:ARM_DOF, 1]
    home = home_posture(model)
    for spread in np.linspace(*RESTART_SPREAD, RESTARTS):
        noise = rng.uniform(-spread, spread, ARM_DOF)
        yield np.clip(home + noise, low, high)


def _attempts(
    model: mujoco.MjModel, data: mujoco.MjData, target_pos: Vec, target_quat: Vec
) -> Iterator[IKResult]:
    target_pos = np.asarray(target_pos, dtype=np.float64)
    target_quat = np.asarray(target_quat, dtype=np.float64)
    target_quat = target_quat / np.linalg.norm(target_quat)
    scratch = mujoco.MjData(model)
    for start in _start_configurations(model, data):
        scratch.qpos[:] = data.qpos
        scratch.qpos[:ARM_DOF] = start
        yield _solve_from(model, scratch, target_pos, target_quat)


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: Vec,
    target_quat: Vec,
) -> IKResult:
    """Arm joint angles that put the TCP at the target pose, with the robot off the table.

    Starts from the arm configuration in `data`. If that fails (a local minimum, a
    joint limit, or a posture on the table), retries from RESTARTS seeded
    configurations around the home posture, from close to far, so the result is
    deterministic. Works on a copy, so the simulation state is not changed. Joint
    limits are respected. On failure, returns the closest attempt with success=False.
    """
    best: IKResult | None = None
    for result in _attempts(model, data, target_pos, target_quat):
        if result.success:
            return result
        if best is None or result.pos_error < best.pos_error:
            best = result
    assert best is not None
    return best


def ik_candidates(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: Vec,
    target_quat: Vec,
    limit: int,
) -> list[Vec]:
    """Up to `limit` distinct successful solutions, in the order solve_ik tries them"""
    found: list[Vec] = []
    for result in _attempts(model, data, target_pos, target_quat):
        if result.success and all(
            np.linalg.norm(result.qpos - q) > DISTINCT_SOLUTIONS for q in found
        ):
            found.append(result.qpos)
            if len(found) == limit:
                break
    return found
