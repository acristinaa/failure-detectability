"""Scripted side-grasp-and-transport controller for the Panda
Uses only the visible plan parameters and the container's fixed outer size. Hidden
container parameters are never read, so the planner is blind to them by
construction, as a real planner would be

Phases: move above the pre-grasp point and descend to it, approach, close, lift,
transport, lower, open, retreat. Straight-line phases move the TCP at the plan's
velocities; each control step solves IK from the previous solution, without
restarts, so the arm never jumps to a different posture mid-motion. Gripper gating
follows ego2robot: the gripper closes or opens only when the TCP is within 1 cm of
its point, and lowering starts only within 2 cm sideways of the target. A gate that
does not open in time is recorded, and the controller carries on
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from sim.container import HEIGHT
from sim.ik import ARM_DOF, Vec, _solve_from, side_grasp_quat, solve_ik, tcp_pose

CONTROL_PERIOD = 0.02  # s, 50 Hz
PREGRASP_BACKOFF = 0.10  # m, TCP distance behind the grasp point before the approach
TRANSPORT_HEIGHT = 0.15  # m, container bottom above the table during transport
PLACE_HEIGHT = 0.003  # m, container bottom above the table when released
RETREAT_DISTANCE = 0.10  # m
MOVE_TO_PREGRASP_TIME = 2.0  # s
GATE_DISTANCE = 0.01  # m, the gripper acts only this close to its point
LOWER_GATE_SIDEWAYS = 0.02  # m
GATE_TIMEOUT = 2.0  # s
GRIPPER_SETTLE_TIME = 0.6  # s
FINAL_SETTLE_TIME = 0.5  # s
GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0

PHASES = (
    "pregrasp",
    "approach",
    "close",
    "lift",
    "transport",
    "lower",
    "open",
    "retreat",
)

StepCallback = Callable[[mujoco.MjModel, mujoco.MjData, str], None]


@dataclass(frozen=True)
class GraspPlan:
    """Visible parameters of one proposal (docs/design.md)."""

    start: tuple[float, float]  # m, container position on the table
    target: tuple[float, float]  # m
    grasp_height: float  # fraction of container height, 0.5-0.8
    approach_yaw: float  # rad, relative to the line from the robot base to the container
    axis_offset: float  # m, sideways offset of the TCP from the container axis
    approach_velocity: float  # m/s
    transport_velocity: float  # m/s


@dataclass(frozen=True)
class ControllerResult:
    completed: bool  # every phase was executed
    last_phase: str
    reason: str = ""  # why execution stopped early, if it did
    gate_timeouts: tuple[str, ...] = ()  # phases whose gate did not open in time


class _PlanningError(Exception):
    pass


def _world_yaw(plan: GraspPlan) -> float:
    return math.atan2(plan.start[1], plan.start[0]) + plan.approach_yaw


def grasp_point(plan: GraspPlan) -> Vec:
    """World TCP position at the grasp."""
    yaw = _world_yaw(plan)
    sideways = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    centre = np.array([plan.start[0], plan.start[1], plan.grasp_height * HEIGHT])
    result: Vec = centre + plan.axis_offset * sideways
    return result


class _Runner:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        plan: GraspPlan,
        on_step: StepCallback | None,
    ) -> None:
        self.model, self.data, self.plan, self.on_step = model, data, plan, on_step
        self.steps_per_control = max(1, round(CONTROL_PERIOD / model.opt.timestep))
        self.quat = side_grasp_quat(_world_yaw(plan))
        self.seed = mujoco.MjData(model)
        self.seed.qpos[:] = data.qpos
        self.q: Vec = data.qpos[:ARM_DOF].copy()
        self.gripper = GRIPPER_OPEN
        self.phase = PHASES[0]
        self.timeouts: list[str] = []

    def step(self) -> None:
        self.data.ctrl[:ARM_DOF] = self.q
        self.data.ctrl[ARM_DOF] = self.gripper
        for _ in range(self.steps_per_control):
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step(self.model, self.data, self.phase)

    def hold(self, duration: float) -> None:
        for _ in range(round(duration / CONTROL_PERIOD)):
            self.step()

    def tcp(self) -> Vec:
        pos, _ = tcp_pose(self.model, self.data)
        return pos

    def commanded_tcp(self) -> Vec:
        self.seed.qpos[:ARM_DOF] = self.q
        mujoco.mj_kinematics(self.model, self.seed)
        pos, _ = tcp_pose(self.model, self.seed)
        return pos

    def solve(self, pos: Vec) -> Vec:
        self.seed.qpos[:ARM_DOF] = self.q
        result = _solve_from(self.model, self.seed, pos, self.quat)
        if not result.success:
            raise _PlanningError(f"IK failed at {np.round(pos, 3).tolist()}")
        return result.qpos

    def move_joint_space(self, goal: Vec, duration: float) -> None:
        start = self.q.copy()
        n = max(1, round(duration / CONTROL_PERIOD))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)  # smooth start and stop
            self.q = start + s * (goal - start)
            self.step()

    def move_line(self, goal: Vec, velocity: float) -> None:
        start = self.commanded_tcp()
        distance = float(np.linalg.norm(goal - start))
        n = max(1, math.ceil(distance / (velocity * CONTROL_PERIOD)))
        for i in range(1, n + 1):
            self.q = self.solve(start + (goal - start) * i / n)
            self.step()

    def gate(self, condition: Callable[[], bool]) -> None:
        for _ in range(round(GATE_TIMEOUT / CONTROL_PERIOD)):
            if condition():
                return
            self.step()
        if not condition():
            self.timeouts.append(self.phase)

    def near(self, point: Vec) -> bool:
        return bool(np.linalg.norm(self.tcp() - point) < GATE_DISTANCE)

    def sideways_within(self, point: Vec, limit: float) -> bool:
        return bool(np.linalg.norm(self.tcp()[:2] - point[:2]) < limit)

    def run(self) -> ControllerResult:
        plan = self.plan
        yaw = _world_yaw(plan)
        approach = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        grasp = grasp_point(plan)
        pregrasp = grasp - PREGRASP_BACKOFF * approach
        grasp_z = plan.grasp_height * HEIGHT
        lift_z = TRANSPORT_HEIGHT + grasp_z
        place_z = PLACE_HEIGHT + grasp_z
        offset = grasp[:2] - np.asarray(plan.start)  # TCP relative to the container axis
        above_target = np.array([plan.target[0] + offset[0], plan.target[1] + offset[1], lift_z])
        place = np.array([above_target[0], above_target[1], place_z])

        try:
            self.phase = "pregrasp"
            above_pregrasp = np.array([pregrasp[0], pregrasp[1], lift_z])
            first = solve_ik(self.model, self.data, above_pregrasp, self.quat)
            if not first.success:
                raise _PlanningError("IK failed above the pre-grasp point")
            self.move_joint_space(first.qpos, MOVE_TO_PREGRASP_TIME)
            self.move_line(pregrasp, plan.approach_velocity)

            self.phase = "approach"
            self.move_line(grasp, plan.approach_velocity)

            self.phase = "close"
            self.gate(lambda: self.near(grasp))
            self.gripper = GRIPPER_CLOSED
            self.hold(GRIPPER_SETTLE_TIME)

            self.phase = "lift"
            self.move_line(np.array([grasp[0], grasp[1], lift_z]), plan.transport_velocity)

            self.phase = "transport"
            self.move_line(above_target, plan.transport_velocity)

            self.phase = "lower"
            self.gate(lambda: self.sideways_within(above_target, LOWER_GATE_SIDEWAYS))
            self.move_line(place, plan.approach_velocity)

            self.phase = "open"
            self.gate(lambda: self.near(place))
            self.gripper = GRIPPER_OPEN
            self.hold(GRIPPER_SETTLE_TIME)

            self.phase = "retreat"
            self.move_line(place - RETREAT_DISTANCE * approach, plan.approach_velocity)
            self.hold(FINAL_SETTLE_TIME)
        except _PlanningError as error:
            return ControllerResult(False, self.phase, str(error), tuple(self.timeouts))
        return ControllerResult(True, self.phase, "", tuple(self.timeouts))


def execute(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    plan: GraspPlan,
    on_step: StepCallback | None = None,
) -> ControllerResult:
    """Run the plan in the simulation. `on_step` is called after every physics step"""
    return _Runner(model, data, plan, on_step).run()
