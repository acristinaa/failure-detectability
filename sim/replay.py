"""Contact sheets of executed trials, for checking the classifier's labels by eye
Unlike the proposal images, a replay runs the trial's real container, so the hidden values
shape what is shown. Markers are drawn in red so that escaped ones stand out on the blue floor.
Rendering and colours only read the state, the physics is the same as in run_trial
(tests/test_replay.py)
Make the blind sample with: python -m sim.replay --per-class 4
Sheets are numbered in shuffled order. key.csv says which seed and label each one is,
so open it only after filling in my_labels.csv
Labels come from study/labels_v2.csv. The check described in docs/design.md was made with
the first labels (study/trial_set.csv), and found the problems that labels_v2 corrects
"""

import argparse
import csv
import random
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from sim.classifier import classify
from sim.controller import execute
from sim.harness import TrialLog, _Recorder
from sim.markers import marker_body_ids
from sim.proposal import CAMERAS, IMAGE_SIZE, Image3
from sim.scene import build_scene, reset_to_home
from sim.trial import Trial, sample_trial

DEFAULT_OUT = Path("data/validation")
LABELS = Path("study/labels_v2.csv")
SAMPLE_SEED = 0  # fixed, so the same sheets come out every time
FRAME_PERIOD = 0.1  # s of simulated time between captured frames
FRAMES_PER_VIEW = 8
COLUMNS = 4
MARKER_RGBA = (1.0, 0.1, 0.1, 1.0)

Frame = dict[str, Image3]


class _Filmer:
    """Step callback that runs the harness's recorder and adds rendered frames"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.recorder = _Recorder(model)
        self.renderer = mujoco.Renderer(model, IMAGE_SIZE[1], IMAGE_SIZE[0])
        self.steps_per_frame = max(1, round(FRAME_PERIOD / float(model.opt.timestep)))
        self.step_count = 0
        self.frames: list[Frame] = []

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData, phase: str) -> None:
        self.recorder(model, data, phase)
        if self.step_count % self.steps_per_frame == 0:
            self.capture(data)
        self.step_count += 1

    def capture(self, data: mujoco.MjData) -> None:
        frame: Frame = {}
        for name, (lookat, distance, elevation, azimuth) in CAMERAS.items():
            camera = mujoco.MjvCamera()
            camera.lookat[:] = lookat
            camera.distance, camera.elevation, camera.azimuth = distance, elevation, azimuth
            self.renderer.update_scene(data, camera=camera)
            frame[name] = self.renderer.render().copy()
        self.frames.append(frame)

    def close(self) -> None:
        self.renderer.close()


def replay_trial(trial: Trial) -> tuple[TrialLog, list[Frame]]:
    """Run a trial like sim.harness.run_trial and keep frames of both cameras"""
    started = time.perf_counter()
    plan = trial.plan
    model = build_scene(trial.container, plan.start, plan.target, trial.obstacle_height)
    for body in marker_body_ids(model):
        model.geom_rgba[model.geom_bodyid == body] = MARKER_RGBA
    model.mat_reflectance[:] = 0.0  # no mirror images in the floor, as in sim/proposal.py
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    filmer = _Filmer(model)
    try:
        result = execute(model, data, plan, filmer)
        filmer.capture(data)  # the final state, after the last phase
    finally:
        filmer.close()
    log = filmer.recorder.log(trial.seed, result, time.perf_counter() - started)
    return log, filmer.frames


def contact_sheet(
    frames: list[Frame], per_view: int = FRAMES_PER_VIEW, columns: int = COLUMNS
) -> Image3:
    """For each camera, `per_view` moments from the first to the last frame, row by row"""
    if per_view % columns:
        raise ValueError("per_view must be a multiple of columns")
    picks = np.linspace(0, len(frames) - 1, per_view).round().astype(int)
    rows = []
    for name in CAMERAS:
        tiles = [frames[i][name] for i in picks]
        for r in range(0, per_view, columns):
            rows.append(np.concatenate(tiles[r : r + columns], axis=1))
    sheet: Image3 = np.concatenate(rows, axis=0)
    return sheet


def blind_sample(rows: list[dict[str, str]], per_class: int, seed: int = SAMPLE_SEED) -> list[int]:
    """`per_class` seeds of each outcome, shuffled so the order reveals nothing"""
    rng = random.Random(seed)
    by_class: dict[str, list[int]] = {}
    for row in rows:
        by_class.setdefault(row["outcome"], []).append(int(row["seed"]))
    chosen: list[int] = []
    for outcome in sorted(by_class):
        seeds = sorted(by_class[outcome])
        chosen += rng.sample(seeds, min(per_class, len(seeds)))
    rng.shuffle(chosen)
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind contact sheets for checking labels by eye")
    parser.add_argument("--per-class", type=int, default=4, help="trials per outcome class")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args(argv)
    labels_path = args.out / "my_labels.csv"
    if labels_path.exists():
        print(f"{labels_path} already exists, not overwriting your labels")
        return 1
    with LABELS.open() as f:
        rows = list(csv.DictReader(f))
    outcomes = {int(r["seed"]): r["outcome"] for r in rows}
    seeds = blind_sample(rows, args.per_class)
    args.out.mkdir(parents=True, exist_ok=True)
    key = []
    for number, seed in enumerate(seeds, start=1):
        sheet = f"sheet_{number:02d}"
        trial = sample_trial(seed)
        log, frames = replay_trial(trial)
        if classify(log, trial.plan.target).outcome != outcomes[seed]:
            print(f"{sheet}: the replay does not match {LABELS}, stopping")
            return 1
        Image.fromarray(contact_sheet(frames)).save(args.out / f"{sheet}.png")
        key.append({"sheet": sheet, "seed": seed, "outcome": outcomes[seed]})
        print(f"{sheet} saved ({number}/{len(seeds)})")  # no seed or label, to keep you blind
    with (args.out / "key.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sheet", "seed", "outcome"])
        writer.writeheader()
        writer.writerows(key)
    with labels_path.open("w", newline="") as f:
        csv.writer(f).writerows([["sheet", "label", "notes"]] + [[k["sheet"], "", ""] for k in key])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
