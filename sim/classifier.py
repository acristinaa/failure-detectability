"""Outcome classification of one trial log, by the outcome table in docs/design.md

Classes are checked in table order and the first that applies wins. A trial that was
not executed, because its path could not be planned, has no outcome
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from sim.controller import PHASES
from sim.harness import TrialLog

SLIP_DISTANCE = 0.02  # m, container movement relative to the closed gripper
SPILL_MARKERS = 2  # escaped markers at the end of the trial
PLACEMENT_DISTANCE = 0.03  # m, final distance from the target
PLACEMENT_TILT = math.radians(15)  # rad, final tilt
CLOSED_PHASES = ("lift", "transport", "lower")


class Outcome(StrEnum):
    COLLISION = "collision"
    SLIP_OR_DROP = "slip_or_drop"
    SPILL = "spill"
    PLACEMENT_ERROR = "placement_error"
    SUCCESS = "success"


@dataclass(frozen=True)
class Classification:
    outcome: Outcome | None  # None if the trial was not executed
    max_slip: float = 0.0  # m, largest container movement in the closed gripper
    min_fingers: int = 0  # fewest fingers touching the container while closed
    escaped: int = 0  # markers outside the container at the end
    placement_distance: float = 0.0  # m, final distance from the target
    final_tilt: float = 0.0  # rad
    tilt_integral: float = 0.0  # rad s, secondary spill measure


def classify(log: TrialLog, target: tuple[float, float]) -> Classification:
    if not log.completed or len(log.time) == 0:
        return Classification(outcome=None)

    closed = np.isin(log.phase, [PHASES.index(p) for p in CLOSED_PHASES])
    if closed.any():
        in_hand = log.container_in_hand[closed]
        max_slip = float(np.max(np.linalg.norm(in_hand - in_hand[0], axis=1)))
        min_fingers = int(np.min(log.finger_contacts[closed]))
    else:
        max_slip, min_fingers = 0.0, 0
    escaped = int(log.escaped[-1])
    placement_distance = float(np.linalg.norm(log.container_pos[-1, :2] - np.asarray(target)))
    final_tilt = float(log.tilt[-1])

    if log.robot_table_contact or log.robot_obstacle_contact or log.container_obstacle_contact:
        outcome = Outcome.COLLISION
    elif escaped >= SPILL_MARKERS:
        outcome = Outcome.SPILL
    elif max_slip > SLIP_DISTANCE or min_fingers == 0:
        outcome = Outcome.SLIP_OR_DROP
    elif placement_distance > PLACEMENT_DISTANCE or final_tilt > PLACEMENT_TILT:
        outcome = Outcome.PLACEMENT_ERROR
    else:
        outcome = Outcome.SUCCESS

    return Classification(
        outcome=outcome,
        max_slip=max_slip,
        min_fingers=min_fingers,
        escaped=escaped,
        placement_distance=placement_distance,
        final_tilt=final_tilt,
        tilt_integral=log.tilt_integral,
    )
