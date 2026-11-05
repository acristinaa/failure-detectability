"""Headless trial runner: builds the scene, runs the controller, logs what the classifier needs
Samples are taken once per control step (50 Hz). Contact flags and the tilt integral are
updated at every physics step, so brief contacts between samples are not missed
Run a batch with: python -m sim.harness --first 0 --count 10
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from sim.controller import PHASES, ControllerResult, execute
from sim.ik import HAND_BODY, ROBOT_ROOT_BODY
from sim.markers import container_tilt, count_escaped
from sim.planner import CONTROL_PERIOD
from sim.scene import TABLE_GEOM, build_scene, reset_to_home
from sim.trial import Trial, sample_trial

DEFAULT_OUT = Path("data/raw")
FINGER_BODIES = ("left_finger", "right_finger")
OBSTACLE_GEOM = "obstacle"
SAMPLE_WIDTHS = {"container_pos": 3, "container_quat": 4, "container_in_hand": 3}

Arr = NDArray[Any]


@dataclass(frozen=True)
class TrialLog:
    seed: int
    completed: bool  # controller executed every phase
    last_phase: str
    reason: str  # why the controller stopped early, if it did
    gate_timeouts: tuple[str, ...]
    time: Arr  # (n,) s
    phase: Arr  # (n,) index into PHASES
    container_pos: Arr  # (n, 3) m, world frame, centre of the base
    container_quat: Arr  # (n, 4) w first
    container_in_hand: Arr  # (n, 3) m, container base in the hand's frame
    finger_contacts: Arr  # (n,) fingers touching the container, 0-2
    escaped: Arr  # (n,) markers outside the container
    tilt: Arr  # (n,) rad
    tilt_integral: float  # rad s, over every physics step
    robot_table_contact: bool  # at any physics step
    robot_obstacle_contact: bool
    container_obstacle_contact: bool
    wall_time: float  # s, real time to run the trial


def _geom_or_none(model: mujoco.MjModel, name: str) -> int | None:
    try:
        return int(model.geom(name).id)
    except KeyError:
        return None


class _Recorder:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.timestep = float(model.opt.timestep)
        self.steps_per_sample = max(1, round(CONTROL_PERIOD / self.timestep))
        self.step_count = 0
        self.container = model.body("container").id
        self.hand = model.body(HAND_BODY).id
        self.fingers = [model.body(name).id for name in FINGER_BODIES]
        root = model.body(ROBOT_ROOT_BODY).id
        self.robot = {b for b in range(model.nbody) if model.body_rootid[b] == root}
        self.table = model.geom(TABLE_GEOM).id
        self.obstacle = _geom_or_none(model, OBSTACLE_GEOM)
        self.robot_table = False
        self.robot_obstacle = False
        self.container_obstacle = False
        self.tilt_integral = 0.0
        self.samples: dict[str, list[Any]] = {
            name: []
            for name in (
                "time",
                "phase",
                "container_pos",
                "container_quat",
                "container_in_hand",
                "finger_contacts",
                "escaped",
                "tilt",
            )
        }

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData, phase: str) -> None:
        self.step_count += 1
        self.tilt_integral += container_tilt(model, data) * self.timestep
        self._check_contacts(model, data)
        if self.step_count % self.steps_per_sample == 0:
            self._sample(model, data, phase)

    def _check_contacts(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for contact in data.contact[: data.ncon]:
            geoms = (contact.geom1, contact.geom2)
            bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
            robot = bodies[0] in self.robot or bodies[1] in self.robot
            if robot and self.table in geoms:
                self.robot_table = True
            if self.obstacle is not None and self.obstacle in geoms:
                if robot:
                    self.robot_obstacle = True
                if self.container in bodies:
                    self.container_obstacle = True

    def _fingers_on_container(self, model: mujoco.MjModel, data: mujoco.MjData) -> int:
        touching = set()
        for contact in data.contact[: data.ncon]:
            bodies = {model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]}
            if self.container in bodies:
                touching.update(bodies & set(self.fingers))
        return len(touching)

    def _sample(self, model: mujoco.MjModel, data: mujoco.MjData, phase: str) -> None:
        hand_rot = data.xmat[self.hand].reshape(3, 3)
        in_hand = hand_rot.T @ (data.xpos[self.container] - data.xpos[self.hand])
        s = self.samples
        s["time"].append(data.time)
        s["phase"].append(PHASES.index(phase))
        s["container_pos"].append(data.xpos[self.container].copy())
        s["container_quat"].append(data.xquat[self.container].copy())
        s["container_in_hand"].append(in_hand)
        s["finger_contacts"].append(self._fingers_on_container(model, data))
        s["escaped"].append(count_escaped(model, data))
        s["tilt"].append(container_tilt(model, data))

    def log(self, seed: int, result: ControllerResult, wall_time: float) -> TrialLog:
        arrays = {
            name: np.array(values)
            if values or name not in SAMPLE_WIDTHS
            else np.empty((0, SAMPLE_WIDTHS[name]))
            for name, values in self.samples.items()
        }
        return TrialLog(
            seed=seed,
            completed=result.completed,
            last_phase=result.last_phase,
            reason=result.reason,
            gate_timeouts=result.gate_timeouts,
            tilt_integral=self.tilt_integral,
            robot_table_contact=self.robot_table,
            robot_obstacle_contact=self.robot_obstacle,
            container_obstacle_contact=self.container_obstacle,
            wall_time=wall_time,
            **arrays,
        )


def run_trial(trial: Trial) -> TrialLog:
    started = time.perf_counter()
    plan = trial.plan
    model = build_scene(trial.container, plan.start, plan.target, trial.obstacle_height)
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    recorder = _Recorder(model)
    result = execute(model, data, plan, recorder)
    return recorder.log(trial.seed, result, time.perf_counter() - started)


def save_log(log: TrialLog, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"trial_{log.seed:05d}.npz"
    values: dict[str, Any] = {name: np.asarray(value) for name, value in vars(log).items()}
    values["gate_timeouts"] = np.array(log.gate_timeouts, dtype=str)
    np.savez_compressed(path, **values)
    return path


def load_log(path: Path) -> TrialLog:
    with np.load(path) as f:
        return TrialLog(
            seed=int(f["seed"]),
            completed=bool(f["completed"]),
            last_phase=str(f["last_phase"]),
            reason=str(f["reason"]),
            gate_timeouts=tuple(str(p) for p in f["gate_timeouts"]),
            time=f["time"],
            phase=f["phase"],
            container_pos=f["container_pos"],
            container_quat=f["container_quat"],
            container_in_hand=f["container_in_hand"],
            finger_contacts=f["finger_contacts"],
            escaped=f["escaped"],
            tilt=f["tilt"],
            tilt_integral=float(f["tilt_integral"]),
            robot_table_contact=bool(f["robot_table_contact"]),
            robot_obstacle_contact=bool(f["robot_obstacle_contact"]),
            container_obstacle_contact=bool(f["container_obstacle_contact"]),
            wall_time=float(f["wall_time"]),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sampled trials headless and save their logs")
    parser.add_argument("--first", type=int, default=0, help="first seed")
    parser.add_argument("--count", type=int, default=1, help="number of seeds")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args(argv)
    for seed in range(args.first, args.first + args.count):
        log = run_trial(sample_trial(seed))
        path = save_log(log, args.out)
        status = "completed" if log.completed else f"stopped in {log.last_phase}: {log.reason}"
        print(f"seed {seed}: {status}, {log.wall_time:.1f} s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
