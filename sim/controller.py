"""Scripted side-grasp-and-transport controller for the Panda

Uses only the visible plan parameters and the container's fixed outer size. Hidden
container parameters are never read, so the planner is blind to them by
construction, as a real planner would be

The whole joint path is planned before anything moves (sim/planner.py); the
controller then follows it. Gripper gating follows ego2robot: the gripper closes or
opens only when the TCP is within 1 cm of its point, and lowering starts only within
2 cm sideways of the target. A gate that does not open in time is recorded, and the
controller carries on
"""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from sim.ik import ARM_DOF, Vec, tcp_pose
from sim.planner import CONTROL_PERIOD, GraspPlan, plan_motion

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
class ControllerResult:
    completed: bool  # every phase was executed
    last_phase: str  # last phase executed, or the phase whose path could not be planned
    reason: str = ""  # why execution did not complete, if it did not
    gate_timeouts: tuple[str, ...] = ()  # phases whose gate did not open in time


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

    def follow(self, joints: Vec) -> None:
        for q in joints:
            self.q = q
            self.step()

    def tcp(self) -> Vec:
        pos, _ = tcp_pose(self.model, self.data)
        return pos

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
        planned = plan_motion(self.model, self.data, self.plan)
        if planned.motion is None:
            return ControllerResult(False, planned.failed_phase, planned.reason)
        motion, w = planned.motion, planned.waypoints

        self.phase = "pregrasp"
        self.follow(motion.pregrasp)

        self.phase = "approach"
        self.follow(motion.approach)

        self.phase = "close"
        self.gate(lambda: self.near(w.grasp))
        self.gripper = GRIPPER_CLOSED
        self.hold(GRIPPER_SETTLE_TIME)

        self.phase = "lift"
        self.follow(motion.lift)

        self.phase = "transport"
        self.follow(motion.transport)

        self.phase = "lower"
        self.gate(lambda: self.sideways_within(w.above_target, LOWER_GATE_SIDEWAYS))
        self.follow(motion.lower)

        self.phase = "open"
        self.gate(lambda: self.near(w.place))
        self.gripper = GRIPPER_OPEN
        self.hold(GRIPPER_SETTLE_TIME)

        self.phase = "retreat"
        self.follow(motion.retreat)
        self.hold(FINAL_SETTLE_TIME)
        return ControllerResult(True, self.phase, "", tuple(self.timeouts))


def execute(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    plan: GraspPlan,
    on_step: StepCallback | None = None,
) -> ControllerResult:
    """Run the plan in the simulation. `on_step` is called after every physics step"""
    return _Runner(model, data, plan, on_step).run()
