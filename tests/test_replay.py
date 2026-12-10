import csv
from pathlib import Path

import numpy as np

from sim.classifier import classify
from sim.harness import run_trial
from sim.proposal import CAMERAS, IMAGE_SIZE
from sim.replay import Frame, blind_sample, contact_sheet, replay_trial
from sim.trial import sample_trial


def _first_trial_set_row() -> dict[str, str]:
    with Path("study/trial_set.csv").open() as f:
        return next(csv.DictReader(f))


def test_replay_runs_the_same_physics_as_the_harness() -> None:
    row = _first_trial_set_row()
    trial = sample_trial(int(row["seed"]))
    expected = run_trial(trial)
    log, frames = replay_trial(trial)
    for name in ("time", "phase", "container_pos", "container_quat", "escaped", "tilt"):
        np.testing.assert_array_equal(getattr(log, name), getattr(expected, name))
    assert log.tilt_integral == expected.tilt_integral
    assert classify(log, trial.plan.target).outcome == classify(expected, trial.plan.target).outcome
    width, height = IMAGE_SIZE
    assert len(frames) > 1
    assert all(frames[-1][name].shape == (height, width, 3) for name in CAMERAS)


def _fake_frames(count: int) -> list[Frame]:
    return [{name: np.full((2, 3, 3), i, dtype=np.uint8) for name in CAMERAS} for i in range(count)]


def test_contact_sheet_runs_from_first_to_last_frame_per_view() -> None:
    sheet = contact_sheet(_fake_frames(30), per_view=8, columns=4)
    assert sheet.shape == (len(CAMERAS) * 2 * 2, 4 * 3, 3)
    assert sheet[0, 0, 0] == 0  # first tile: first frame
    assert sheet[-1, -1, 0] == 29  # last tile: last frame


def test_blind_sample_is_balanced_and_repeatable() -> None:
    rows = [{"seed": str(s), "outcome": "success" if s < 20 else "spill"} for s in range(30)]
    chosen = blind_sample(rows, per_class=4, seed=0)
    assert chosen == blind_sample(rows, per_class=4, seed=0)
    assert len(chosen) == 8 and len(set(chosen)) == 8
    assert sum(s < 20 for s in chosen) == 4
