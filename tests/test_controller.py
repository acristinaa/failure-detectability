import dataclasses
import inspect
import math

import mujoco
import numpy as np
import pytest

from sim.container import ContainerParams
from sim.controller import PHASES, ControllerResult, execute
from sim.planner import GraspPlan
from sim.scene import TABLE_GEOM, build_scene, reset_to_home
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


@dataclasses.dataclass
class Run:
    model: mujoco.MjModel
    data: mujoco.MjData
    result: ControllerResult
    phases: list[str]
    robot_table_contacts: int


def run(plan: GraspPlan) -> Run:
    model = build_scene(ContainerParams(fill_level=0.0), plan.start, plan.target, None)
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    table = model.geom(TABLE_GEOM).id
    robot = model.body("link0").id
    phases: list[str] = []
    contacts = 0

    def on_step(model: mujoco.MjModel, data: mujoco.MjData, phase: str) -> None:
        nonlocal contacts
        if not phases or phases[-1] != phase:
            phases.append(phase)
        for contact in data.contact[: data.ncon]:
            if table in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == table else contact.geom1
                if model.body_rootid[model.geom_bodyid[other]] == robot:
                    contacts += 1

    result = execute(model, data, plan, on_step)
    return Run(model, data, result, phases, contacts)


@pytest.fixture(scope="module")
def nominal() -> Run:
    return run(NOMINAL)


def test_nominal_trial_runs_every_phase_in_order(nominal: Run) -> None:
    assert nominal.result.completed, nominal.result.reason
    assert nominal.result.gate_timeouts == ()
    assert tuple(nominal.phases) == PHASES


def test_nominal_trial_places_the_container_upright_at_the_target(nominal: Run) -> None:
    body = nominal.model.body("container").id
    pos = nominal.data.xpos[body]
    assert np.linalg.norm(pos[:2] - np.array(NOMINAL.target)) < 0.03
    assert pos[2] < 0.005
    z_axis = nominal.data.xmat[body].reshape(3, 3)[:, 2]
    assert math.degrees(math.acos(min(1.0, z_axis[2]))) < 15


def test_nominal_trial_never_puts_the_robot_on_the_table(nominal: Run) -> None:
    assert nominal.robot_table_contacts == 0


def test_same_plan_gives_the_same_outcome(nominal: Run) -> None:
    again = run(NOMINAL)
    np.testing.assert_array_equal(again.data.qpos, nominal.data.qpos)


def test_unreachable_target_stops_with_a_reason() -> None:
    outcome = run(dataclasses.replace(NOMINAL, target=(1.5, 0.0)))
    assert not outcome.result.completed
    assert outcome.result.last_phase == "transport"
    assert "IK failed" in outcome.result.reason


def test_plan_holds_only_visible_parameters() -> None:
    fields = {f.name for f in dataclasses.fields(GraspPlan)}
    assert fields == {
        "start",
        "target",
        "grasp_height",
        "approach_yaw",
        "axis_offset",
        "approach_velocity",
        "transport_velocity",
    }
    assert set(inspect.signature(execute).parameters) == {"model", "data", "plan", "on_step"}


def test_plan_with_reachable_waypoints_is_executed_to_the_end() -> None:
    # Seed 6: every waypoint is reachable on its own, but step-by-step IK failed in transport
    outcome = run(sample_trial(6).plan)
    assert outcome.result.completed, outcome.result.reason
