"""Outcome classification of one trial log, by the outcome table in docs/design.md
Classes are checked in table order and the first that applies wins. A trial that was
not executed, because its path could not be planned, has no outcome. Slip is measured
only while the container is carried: while lowering, the table stops the container
before the hand stops, which is not slip (found when checking labels by eye)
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
RELEASE_RISE = 0.02  # m, final height above the start that means the gripper still holds it
CLOSED_PHASES = ("lift", "transport", "lower")
SLIP_PHASES = ("lift", "transport")


class Outcome(StrEnum):
    COLLISION = "collision"
    NOT_RELEASED = "not_released"
    SLIP_OR_DROP = "slip_or_drop"
    SPILL = "spill"
    PLACEMENT_ERROR = "placement_error"
    SUCCESS = "success"


@dataclass(frozen=True)
class Classification:
    outcome: Outcome | None  # None if the trial was not executed
    max_slip: float = 0.0  # m, largest container movement in the gripper while carried
    min_fingers: int = 0  # fewest fingers touching the container while closed
    escaped: int = 0  # markers outside the container at the end
    placement_distance: float = 0.0  # m, final sideways distance from the target
    final_rise: float = 0.0  # m, final height of the container above its start
    final_tilt: float = 0.0  # rad
    tilt_integral: float = 0.0  # rad s, secondary spill measure


def _phases(log: TrialLog, names: tuple[str, ...]) -> np.ndarray:
    return np.isin(log.phase, [PHASES.index(p) for p in names])


def classify(log: TrialLog, target: tuple[float, float]) -> Classification:
    if not log.completed or len(log.time) == 0:
        return Classification(outcome=None)

    carried = _phases(log, SLIP_PHASES)
    closed = _phases(log, CLOSED_PHASES)
    max_slip = 0.0
    if carried.any():
        in_hand = log.container_in_hand[carried]
        max_slip = float(np.max(np.linalg.norm(in_hand - in_hand[0], axis=1)))
    min_fingers = int(np.min(log.finger_contacts[closed])) if closed.any() else 0
    escaped = int(log.escaped[-1])
    placement_distance = float(np.linalg.norm(log.container_pos[-1, :2] - np.asarray(target)))
    final_rise = float(log.container_pos[-1, 2] - log.container_pos[0, 2])
    final_tilt = float(log.tilt[-1])

    if log.robot_table_contact or log.robot_obstacle_contact or log.container_obstacle_contact:
        outcome = Outcome.COLLISION
    elif final_rise > RELEASE_RISE and final_tilt <= PLACEMENT_TILT:
        outcome = Outcome.NOT_RELEASED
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
        final_rise=final_rise,
        final_tilt=final_tilt,
        tilt_integral=log.tilt_integral,
    )
