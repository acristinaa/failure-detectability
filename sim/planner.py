"""Motion planning for one proposal: the whole joint path, computed before execution

Several IK solutions are tried for the first waypoint, above the pre-grasp point.
From each, the straight-line segments are chained step by step, without restarts, so
the arm never jumps posture mid-motion. The first start from which the whole path
works is used. A plan for which no start works is infeasible, known without simulating
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from sim.container import HEIGHT
from sim.ik import ARM_DOF, Vec, _solve_from, ik_candidates, side_grasp_quat

CONTROL_PERIOD = 0.02  # s, 50 Hz
PREGRASP_BACKOFF = 0.10  # m, TCP distance behind the grasp point before the approach
TRANSPORT_HEIGHT = 0.15  # m, container bottom above the table during transport
PLACE_HEIGHT = 0.003  # m, container bottom above the table when released
RETREAT_LIFT = 0.06  # m, straight up after release, so the fingers clear the rim first
MOVE_TO_PREGRASP_TIME = 2.0  # s
START_CANDIDATES = 8  # IK solutions above the pre-grasp point to try as path starts
PATH_PHASES = ("pregrasp", "approach", "lift", "transport", "lower", "retreat")


@dataclass(frozen=True)
class GraspPlan:
    """Visible parameters of one proposal (docs/design.md)"""

    start: tuple[float, float]  # m, container position on the table
    target: tuple[float, float]  # m
    grasp_height: float  # fraction of container height, 0.5-0.8
    approach_yaw: float  # rad, relative to the line from the robot base to the container
    axis_offset: float  # m, sideways offset of the TCP from the container axis
    approach_velocity: float  # m/s
    transport_velocity: float  # m/s


@dataclass(frozen=True)
class Waypoints:
    """TCP positions, world frame, m"""

    above_pregrasp: Vec
    pregrasp: Vec
    grasp: Vec
    lift: Vec
    above_target: Vec
    place: Vec
    retreat: Vec


@dataclass(frozen=True)
class Motion:
    """Arm joint targets, one row per control step, for each moving phase"""

    pregrasp: Vec
    approach: Vec
    lift: Vec
    transport: Vec
    lower: Vec
    retreat: Vec


@dataclass(frozen=True)
class PlanningResult:
    motion: Motion | None  # None if the plan is infeasible
    waypoints: Waypoints
    failed_phase: str = ""
    reason: str = ""


class _PathError(Exception):
    def __init__(self, phase: str, point: Vec) -> None:
        super().__init__(f"IK failed at {np.round(point, 3).tolist()}")
        self.phase = phase


def world_yaw(plan: GraspPlan) -> float:
    """Direction the hand points in, rad, world frame"""
    return math.atan2(plan.start[1], plan.start[0]) + plan.approach_yaw


def grasp_point(plan: GraspPlan) -> Vec:
    """World TCP position at the grasp"""
    yaw = world_yaw(plan)
    sideways = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    centre = np.array([plan.start[0], plan.start[1], plan.grasp_height * HEIGHT])
    result: Vec = centre + plan.axis_offset * sideways
    return result


def waypoints(plan: GraspPlan) -> Waypoints:
    yaw = world_yaw(plan)
    approach = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    grasp = grasp_point(plan)
    pregrasp = grasp - PREGRASP_BACKOFF * approach
    grasp_z = plan.grasp_height * HEIGHT
    lift_z = TRANSPORT_HEIGHT + grasp_z
    offset = grasp[:2] - np.asarray(plan.start)  # TCP relative to the container axis
    above_target = np.array([plan.target[0] + offset[0], plan.target[1] + offset[1], lift_z])
    place = np.array([above_target[0], above_target[1], PLACE_HEIGHT + grasp_z])
    return Waypoints(
        above_pregrasp=np.array([pregrasp[0], pregrasp[1], lift_z]),
        pregrasp=pregrasp,
        grasp=grasp,
        lift=np.array([grasp[0], grasp[1], lift_z]),
        above_target=above_target,
        place=place,
        retreat=place + np.array([0.0, 0.0, RETREAT_LIFT]),
    )


def _joint_move(q_from: Vec, q_to: Vec, duration: float) -> Vec:
    n = max(1, round(duration / CONTROL_PERIOD))
    s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)  # smooth start and stop
    result: Vec = q_from + s[:, None] * (q_to - q_from)
    return result


def _line(
    model: mujoco.MjModel,
    scratch: mujoco.MjData,
    quat: Vec,
    q_start: Vec,
    a: Vec,
    b: Vec,
    velocity: float,
    phase: str,
) -> Vec:
    # Smooth start and stop: s = 0.5 - 0.5 cos(pi t / T) peaks at velocity when T = pi d / 2v
    n = max(1, math.ceil(math.pi * float(np.linalg.norm(b - a)) / (2 * velocity * CONTROL_PERIOD)))
    rows: list[Vec] = []
    q = q_start
    for i in range(1, n + 1):
        point = a + (b - a) * (0.5 - 0.5 * math.cos(math.pi * i / n))
        scratch.qpos[:ARM_DOF] = q
        result = _solve_from(model, scratch, point, quat)
        if not result.success:
            raise _PathError(phase, point)
        q = result.qpos
        rows.append(q)
    return np.array(rows)


def _chain(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    plan: GraspPlan,
    w: Waypoints,
    quat: Vec,
    q_above: Vec,
) -> Motion:
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    move = _joint_move(data.qpos[:ARM_DOF].copy(), q_above, MOVE_TO_PREGRASP_TIME)
    v_approach, v_transport = plan.approach_velocity, plan.transport_velocity
    descend = _line(
        model, scratch, quat, q_above, w.above_pregrasp, w.pregrasp, v_approach, "pregrasp"
    )
    approach = _line(model, scratch, quat, descend[-1], w.pregrasp, w.grasp, v_approach, "approach")
    lift = _line(model, scratch, quat, approach[-1], w.grasp, w.lift, v_transport, "lift")
    transport = _line(
        model, scratch, quat, lift[-1], w.lift, w.above_target, v_transport, "transport"
    )
    lower = _line(model, scratch, quat, transport[-1], w.above_target, w.place, v_approach, "lower")
    retreat = _line(model, scratch, quat, lower[-1], w.place, w.retreat, v_approach, "retreat")
    return Motion(np.vstack([move, descend]), approach, lift, transport, lower, retreat)


def plan_motion(model: mujoco.MjModel, data: mujoco.MjData, plan: GraspPlan) -> PlanningResult:
    """The whole joint path for the plan, starting from the arm configuration in `data`"""
    w = waypoints(plan)
    quat = side_grasp_quat(world_yaw(plan))
    starts = ik_candidates(model, data, w.above_pregrasp, quat, START_CANDIDATES)
    if not starts:
        return PlanningResult(None, w, "pregrasp", "IK failed above the pre-grasp point")
    furthest: _PathError | None = None
    for q_above in starts:
        try:
            return PlanningResult(_chain(model, data, plan, w, quat, q_above), w)
        except _PathError as error:
            if furthest is None or PATH_PHASES.index(error.phase) > PATH_PHASES.index(
                furthest.phase
            ):
                furthest = error
    assert furthest is not None
    return PlanningResult(None, w, furthest.phase, str(furthest))
