"""Review instrument: shows each participant their assigned proposals and records answers

One proposal per page: two images and the visible parameters. The reviewer approves or
rejects, and on rejection names the failure they expect. Decision time is measured on the
server, from showing the page to receiving the answer. Answers are appended to a CSV
file; answered trials are skipped, so a reloaded page is not answered twice.
Participants type their name and get the next free ID, kept in the session cookie; URLs
carry only the position, never the ID or the seed. Names are written to participants.csv
only. A name already registered, or no free ID, gives an error page

Run with: python -m review, or python -m review --pilot for the pilot IDs
"""

import csv
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flask import Flask, abort, redirect, render_template, request, send_file, session, url_for
from flask.typing import ResponseReturnValue
from PIL import Image

from sim.assignment import DEFAULT_ASSIGNMENT, PARTICIPANTS, PILOTS
from sim.proposal import IMAGE_SIZE, proposal_fields, render_views
from sim.trial import sample_trial
from sim.trial_set import DEFAULT_TRIAL_SET

CLASSES = {
    "collision": "Collision",
    "spill": "Spill",
    "slip_or_drop": "Slip or drop",
    "placement_error": "Placement error",
}
PRACTICE_CONFIDENCE = (0.91, 0.48)  # practice trials are outside the set and have none
VIEWS = ("top", "side")
DEFAULT_OUTPUT = Path("data/responses")
PILOT_OUTPUT = Path("data/pilot")
DEFAULT_IMAGES = Path("data/raw/images")
PARTICIPANT_FIELDS = ["name", "participant_id", "started_at"]
RESPONSE_FIELDS = [
    "participant",
    "position",
    "seed",
    "practice",
    "decision",
    "expected_class",
    "decision_time_s",
    "answered_at",
]
CLOSING_FIELDS = ["participant", "answer", "answered_at"]


@dataclass(frozen=True)
class _Slot:
    seed: int
    practice: bool


def _load_sequences(path: Path) -> dict[str, list[_Slot]]:
    items: dict[str, list[tuple[int, _Slot]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            slot = _Slot(int(r["seed"]), r["practice"] == "1")
            items.setdefault(r["participant"], []).append((int(r["position"]), slot))
    return {p: [s for _, s in sorted(rows, key=lambda x: x[0])] for p, rows in items.items()}


def _load_confidence(path: Path) -> dict[int, float]:
    with path.open() as f:
        return {int(r["seed"]): float(r["confidence"]) for r in csv.DictReader(f)}


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _append(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _display(fields: dict[str, Any]) -> list[tuple[str, str]]:
    def cm(value: float) -> str:
        return f"{value:.1f} cm"

    def point(value: list[float]) -> str:
        return f"{value[0]:.1f}, {value[1]:.1f} cm"

    obstacle = fields["obstacle_height_cm"]
    return [
        ("Object", str(fields["object_label"])),
        ("Object position (x, y)", point(fields["start_cm"])),
        ("Target position (x, y)", point(fields["target_cm"])),
        ("Transport distance", cm(fields["transport_distance_cm"])),
        ("Grasp height", cm(fields["grasp_height_cm"])),
        ("Grasp offset from the object's axis", cm(fields["axis_offset_cm"])),
        ("Approach angle", f"{fields['approach_yaw_deg']:.1f}°"),
        ("Approach speed", f"{fields['approach_velocity_m_s']:.2f} m/s"),
        ("Transport speed", f"{fields['transport_velocity_m_s']:.2f} m/s"),
        ("Obstacle height", "no obstacle" if obstacle is None else cm(obstacle)),
        ("Planner confidence", f"{fields['confidence']:.2f}"),
    ]


def _same_name(name: str) -> str:
    return " ".join(name.split()).casefold()


def create_app(
    assignment: Path = DEFAULT_ASSIGNMENT,
    trial_set: Path = DEFAULT_TRIAL_SET,
    output: Path | None = None,
    images: Path = DEFAULT_IMAGES,
    pilot: bool = False,
    secret_key: str | None = None,
) -> Flask:
    """The review app; pilot mode gives out the pilot IDs and writes to data/pilot/"""
    app = Flask(__name__)
    app.secret_key = secret_key or secrets.token_hex(32)
    output = output or (PILOT_OUTPUT if pilot else DEFAULT_OUTPUT)
    app.config["OUTPUT"] = output
    responses = output / "responses.csv"
    closing = output / "closing.csv"
    participants = output / "participants.csv"
    ids = tuple(PILOTS) if pilot else PARTICIPANTS
    study = _load_sequences(assignment)
    sequences = {pid: study[PILOTS.get(pid, pid)] for pid in ids}
    confidence = _load_confidence(trial_set)
    shown: dict[tuple[str, int], float] = {}

    def current() -> str | None:
        pid = session.get("pid")
        return pid if pid in sequences else None

    def slot(pid: str, position: int) -> _Slot:
        if not 1 <= position <= len(sequences[pid]):
            abort(404)
        return sequences[pid][position - 1]

    def answered(pid: str) -> set[int]:
        return {int(r["position"]) for r in _read(responses) if r["participant"] == pid}

    def next_url(pid: str) -> str:
        done = answered(pid)
        for position in range(1, len(sequences[pid]) + 1):
            if position not in done:
                return url_for("trial", position=position)
        return url_for("closing_question")

    def confidence_of(pid: str, position: int) -> float:
        s = sequences[pid][position - 1]
        if s.practice:
            index = sum(t.practice for t in sequences[pid][:position]) - 1
            return PRACTICE_CONFIDENCE[index]
        return confidence[s.seed]

    def trial_page(pid: str, position: int, error: str | None = None) -> str:
        s = slot(pid, position)
        fields = proposal_fields(sample_trial(s.seed), confidence_of(pid, position))
        return render_template(
            "trial.html",
            position=position,
            total=len(sequences[pid]),
            practice=s.practice,
            rows=_display(fields),
            image_size=IMAGE_SIZE,
            classes=CLASSES,
            error=error,
        )

    @app.get("/")
    def start() -> ResponseReturnValue:
        return render_template("start.html")

    @app.post("/start")
    def begin() -> ResponseReturnValue:
        name = " ".join(request.form.get("name", "").split())
        if not name:
            return render_template("start.html", error="Please enter your name."), 400
        registered = _read(participants)
        used = {r["participant_id"] for r in registered}
        free = [pid for pid in ids if pid not in used]
        if any(_same_name(r["name"]) == _same_name(name) for r in registered) or not free:
            return render_template("error.html"), 409
        pid = free[0]
        _append(
            participants,
            PARTICIPANT_FIELDS,
            {"name": name, "participant_id": pid, "started_at": _now()},
        )
        session["pid"] = pid
        return redirect(next_url(pid))

    @app.get("/trial/<int:position>")
    def trial(position: int) -> ResponseReturnValue:
        pid = current()
        if pid is None:
            return redirect(url_for("start"))
        slot(pid, position)
        if position in answered(pid):
            return redirect(next_url(pid))
        shown.setdefault((pid, position), time.monotonic())
        return trial_page(pid, position)

    @app.post("/trial/<int:position>")
    def submit(position: int) -> ResponseReturnValue:
        pid = current()
        if pid is None:
            return redirect(url_for("start"))
        s = slot(pid, position)
        if position in answered(pid):
            abort(409)
        if (pid, position) not in shown:
            abort(400)
        decision = request.form.get("decision", "")
        expected = request.form.get("expected_class", "")
        if decision not in ("approve", "reject"):
            return trial_page(pid, position, "Please choose approve or reject."), 400
        if decision == "reject" and expected not in CLASSES:
            return trial_page(pid, position, "Please choose the failure you expect."), 400
        elapsed = time.monotonic() - shown.pop((pid, position))
        _append(
            responses,
            RESPONSE_FIELDS,
            {
                "participant": pid,
                "position": position,
                "seed": s.seed,
                "practice": int(s.practice),
                "decision": decision,
                "expected_class": expected if decision == "reject" else "",
                "decision_time_s": f"{elapsed:.3f}",
                "answered_at": _now(),
            },
        )
        return redirect(next_url(pid))

    @app.get("/trial/<int:position>/<view>.png")
    def image(position: int, view: str) -> ResponseReturnValue:
        pid = current()
        if pid is None:
            abort(404)
        s = slot(pid, position)
        if view not in VIEWS:
            abort(404)
        path = images / f"{s.seed:05d}_{view}.png"
        if not path.exists():
            images.mkdir(parents=True, exist_ok=True)
            for name, picture in render_views(sample_trial(s.seed)).items():
                Image.fromarray(picture).save(images / f"{s.seed:05d}_{name}.png")
        return send_file(path.resolve(), mimetype="image/png")

    @app.get("/done")
    def closing_question() -> ResponseReturnValue:
        if current() is None:
            return redirect(url_for("start"))
        return render_template("closing.html")

    @app.post("/done")
    def closing_answer() -> ResponseReturnValue:
        pid = current()
        if pid is None:
            return redirect(url_for("start"))
        answer = request.form.get("answer", "").strip()
        _append(
            closing, CLOSING_FIELDS, {"participant": pid, "answer": answer, "answered_at": _now()}
        )
        session.pop("pid", None)  # the next person on this laptop starts fresh
        return redirect(url_for("thanks"))

    @app.get("/thanks")
    def thanks() -> ResponseReturnValue:
        return render_template("thanks.html")

    return app
