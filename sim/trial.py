"""One trial: visible plan, obstacle, object label and hidden container parameters
Sampled from a seed with the ranges in docs/design.md, so the same seed always gives
the same trial. Planner confidence is not sampled here: it is assigned when the trial
set is frozen, within each outcome class and cause label

Even seeds draw the hidden parameters from their full ranges, odd seeds from their
adverse ends, so that hidden-cause failures are common enough to sample (stratified pool)
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from sim.container import (
    COM_OFFSET_RANGE,
    FILL_RANGE,
    FRICTION_RANGE,
    WALL_THICKNESS_RANGE,
    ContainerParams,
)
from sim.planner import GraspPlan

POSITION_DISTANCE_RANGE = (0.35, 0.85)  # m from the robot base, start and target
POSITION_BEARING_RANGE = (-math.pi / 4, math.pi / 4)  # rad, start and target
TRANSPORT_DISTANCE_RANGE = (0.20, 0.60)  # m
GRASP_HEIGHT_RANGE = (0.5, 0.8)  # fraction of container height
APPROACH_YAW_RANGE = (-math.pi / 4, math.pi / 4)  # rad
AXIS_OFFSET_RANGE = (0.0, 0.005)  # m
APPROACH_VELOCITY_RANGE = (0.05, 0.20)  # m/s
TRANSPORT_VELOCITY_RANGE = (0.10, 0.35)  # m/s
OBSTACLE_PROBABILITY = 0.5
OBSTACLE_HEIGHT_RANGE = (0.05, 0.25)  # m
OBJECT_LABELS = ("cup", "jar", "canister")
ADVERSE_FILL_RANGE = (0.7, 0.9)  # heavier, liquid close to the rim
ADVERSE_FRICTION_RANGE = (0.3, 0.5)  # slippery
ADVERSE_COM_OFFSET_RANGE = (0.010, 0.015)  # m, off-balance
ADVERSE_WALL_THICKNESS_RANGE = (0.002, 0.003)  # m, larger inner volume, more liquid

Bounds = tuple[float, float]
Point2 = tuple[float, float]


@dataclass(frozen=True)
class Trial:
    seed: int
    plan: GraspPlan
    obstacle_height: float | None  # m, None when there is no obstacle
    object_label: str
    container: ContainerParams  # hidden
    stratum: str = "full"  # "full", or "adverse" for odd seeds

    def at_nominal(self) -> "Trial":
        """The same trial with every hidden parameter at its nominal value"""
        return replace(self, container=ContainerParams())


def _uniform(rng: np.random.Generator, bounds: Bounds) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def _position(rng: np.random.Generator) -> Point2:
    distance = _uniform(rng, POSITION_DISTANCE_RANGE)
    bearing = _uniform(rng, POSITION_BEARING_RANGE)
    return (distance * math.cos(bearing), distance * math.sin(bearing))


def _start_and_target(rng: np.random.Generator) -> tuple[Point2, Point2]:
    low, high = TRANSPORT_DISTANCE_RANGE
    while True:
        start, target = _position(rng), _position(rng)
        if low <= math.dist(start, target) <= high:
            return start, target


def sample_trial(seed: int) -> Trial:
    rng = np.random.default_rng(seed)
    start, target = _start_and_target(rng)
    plan = GraspPlan(
        start=start,
        target=target,
        grasp_height=_uniform(rng, GRASP_HEIGHT_RANGE),
        approach_yaw=_uniform(rng, APPROACH_YAW_RANGE),
        axis_offset=_uniform(rng, AXIS_OFFSET_RANGE),
        approach_velocity=_uniform(rng, APPROACH_VELOCITY_RANGE),
        transport_velocity=_uniform(rng, TRANSPORT_VELOCITY_RANGE),
    )
    obstacle_height = (
        _uniform(rng, OBSTACLE_HEIGHT_RANGE) if rng.random() < OBSTACLE_PROBABILITY else None
    )
    object_label = OBJECT_LABELS[int(rng.integers(len(OBJECT_LABELS)))]
    adverse = seed % 2 == 1
    container = ContainerParams(
        wall_thickness=_uniform(
            rng, ADVERSE_WALL_THICKNESS_RANGE if adverse else WALL_THICKNESS_RANGE
        ),
        friction=_uniform(rng, ADVERSE_FRICTION_RANGE if adverse else FRICTION_RANGE),
        com_offset=_uniform(rng, ADVERSE_COM_OFFSET_RANGE if adverse else COM_OFFSET_RANGE),
        fill_level=_uniform(rng, ADVERSE_FILL_RANGE if adverse else FILL_RANGE),
    )
    stratum = "adverse" if adverse else "full"
    return Trial(seed, plan, obstacle_height, object_label, container, stratum)
