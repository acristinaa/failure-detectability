import csv
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from flask import Flask
from flask.testing import FlaskClient

from review.app import CLASSES, create_app
from sim.proposal import IMAGE_SIZE

STUDY = Path("study")
HIDDEN_WORDS = ("fill", "friction", "wall_thickness", "com_offset", "outcome", "stratum", "band")
NAME = "Ada Lovelace"


def make_app(tmp_path: Path, pilot: bool = False) -> Flask:
    app = create_app(
        assignment=STUDY / "assignment.csv",
        trial_set=STUDY / "trial_set.csv",
        output=tmp_path,
        images=tmp_path / "images",
        pilot=pilot,
        secret_key="test-secret",
    )
    app.config["TESTING"] = True
    return app


@pytest.fixture
def app(tmp_path: Path) -> Flask:
    return make_app(tmp_path)


@pytest.fixture
def client(app: Flask) -> FlaskClient:
    """A browser registered as the first participant, P01"""
    client = app.test_client()
    client.post("/start", data={"name": NAME})
    return client


def rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def answer(client: FlaskClient, position: int, **form: str) -> str:
    client.get(f"/trial/{position}")
    response = client.post(f"/trial/{position}", data=form or {"decision": "approve"})
    return response.headers.get("Location", "")


def register(app: Flask, name: str) -> tuple[FlaskClient, int, str]:
    client = app.test_client()
    response = client.post("/start", data={"name": name})
    return client, response.status_code, response.get_data(as_text=True)


def test_start_page_asks_for_a_name_and_leads_to_the_first_trial(
    app: Flask, tmp_path: Path
) -> None:
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Name" in html and 'name="name"' in html and 'action="/start"' in html
    assert "Participant ID" not in html and 'name="participant"' not in html
    response = client.post("/start", data={"name": NAME})
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/trial/1")
    (row,) = rows(tmp_path / "participants.csv")
    assert list(row) == ["name", "participant_id", "started_at"]
    assert (row["name"], row["participant_id"]) == (NAME, "P01")
    assert row["started_at"]


def test_ids_are_given_out_in_order(app: Flask, tmp_path: Path) -> None:
    for name in ("Ada", "Grace", "Alan"):
        register(app, name)
    assert [r["participant_id"] for r in rows(tmp_path / "participants.csv")] == [
        "P01",
        "P02",
        "P03",
    ]


def test_the_name_never_reaches_the_responses(client: FlaskClient, tmp_path: Path) -> None:
    answer(client, 1)
    client.post("/done", data={"answer": "the pictures"})
    (row,) = rows(tmp_path / "responses.csv")
    assert row["participant"] == "P01"
    for path in ("responses.csv", "closing.csv"):
        assert "Ada" not in (tmp_path / path).read_text()


def test_a_registered_name_gets_the_error_page(app: Flask, tmp_path: Path) -> None:
    register(app, NAME)
    _, status, html = register(app, "  ada   LOVELACE ")
    assert status == 409
    assert "call the experimenter" in html
    assert len(rows(tmp_path / "participants.csv")) == 1


def test_when_all_ids_are_used_the_error_page_is_shown(app: Flask, tmp_path: Path) -> None:
    for i in range(8):
        assert register(app, f"Person {i}")[1] == 302
    _, status, html = register(app, "Person 8")
    assert status == 409
    assert "call the experimenter" in html
    assert len(rows(tmp_path / "participants.csv")) == 8


def test_an_empty_name_is_refused(app: Flask, tmp_path: Path) -> None:
    _, status, html = register(app, "   ")
    assert status == 400
    assert 'name="name"' in html
    assert rows(tmp_path / "participants.csv") == []


def test_trial_pages_need_a_registered_browser(app: Flask, tmp_path: Path) -> None:
    client = app.test_client()
    for response in (
        client.get("/trial/1"),
        client.post("/trial/1", data={"decision": "approve"}),
        client.get("/done"),
    ):
        assert response.status_code == 302
        assert response.headers["Location"].endswith("/")
    assert rows(tmp_path / "responses.csv") == []


def test_pilot_mode_gives_out_x01_and_x02_with_the_trials_of_p01_and_p05(tmp_path: Path) -> None:
    app = make_app(tmp_path, pilot=True)
    first, _, _ = register(app, "Pilot One")
    second, _, _ = register(app, "Pilot Two")
    assert register(app, "Pilot Three")[1] == 409
    ids = [r["participant_id"] for r in rows(tmp_path / "participants.csv")]
    assert ids == ["X01", "X02"]
    answer(first, 3)
    answer(second, 3)
    with (STUDY / "assignment.csv").open() as f:
        study = {(r["participant"], r["position"]): r["seed"] for r in csv.DictReader(f)}
    recorded = [(r["participant"], r["seed"]) for r in rows(tmp_path / "responses.csv")]
    assert recorded == [("X01", study["P01", "3"]), ("X02", study["P05", "3"])]


def test_pilot_output_goes_to_data_pilot() -> None:
    def output(pilot: bool) -> Path:
        app = create_app(assignment=STUDY / "assignment.csv", pilot=pilot, secret_key="x")
        return Path(app.config["OUTPUT"])

    assert output(pilot=False) == Path("data/responses")
    assert output(pilot=True) == Path("data/pilot")


def test_data_folder_is_ignored_by_git() -> None:
    # participants.csv holds real names
    for path in (
        "data/responses/participants.csv",
        "data/pilot/participants.csv",
        "data/responses_backup_2026-11-12/participants.csv",
    ):
        result = subprocess.run(["git", "check-ignore", "-q", path], check=False)
        assert result.returncode == 0, path


def test_the_participant_never_sees_their_id_or_the_word_pilot(tmp_path: Path) -> None:
    app = make_app(tmp_path, pilot=True)
    client = app.test_client()
    seen = [client.get("/").get_data(as_text=True)]
    response = client.post("/start", data={"name": NAME})
    seen.append(response.headers["Location"])
    for position in range(1, 33):
        seen.append(client.get(f"/trial/{position}").get_data(as_text=True))
        response = client.post(f"/trial/{position}", data={"decision": "approve"})
        seen.append(response.headers["Location"])
    seen.append(client.get("/done").get_data(as_text=True))
    response = client.post("/done", data={"answer": "fine"})
    seen.append(response.headers["Location"])
    seen.append(client.get("/thanks").get_data(as_text=True))
    seen.append(register(app, NAME)[2])
    seen.append(register(app, "Someone else")[2])
    for text in seen:
        assert "X01" not in text and "X02" not in text
        assert "pilot" not in text.lower()


def test_trial_page_shows_the_proposal_and_nothing_hidden(client: FlaskClient) -> None:
    response = client.get("/trial/3")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Planner confidence" in html
    assert "/trial/3/top.png" in html and "/trial/3/side.png" in html
    assert "P01" not in html
    for label in CLASSES.values():
        assert label in html
    for word in HIDDEN_WORDS:
        assert word not in html.lower(), word


def test_trial_page_does_not_show_the_seed(client: FlaskClient) -> None:
    with (STUDY / "assignment.csv").open() as f:
        seed = next(
            r["seed"]
            for r in csv.DictReader(f)
            if r["participant"] == "P01" and r["position"] == "3"
        )
    html = client.get("/trial/3").get_data(as_text=True)
    assert f"trial_{int(seed):05d}" not in html
    assert f"/{seed}/" not in html


def test_images_are_served_as_png(client: FlaskClient) -> None:
    response = client.get("/trial/3/top.png")
    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.data.startswith(b"\x89PNG")


def test_approval_is_recorded_with_its_decision_time(client: FlaskClient, tmp_path: Path) -> None:
    assert answer(client, 1).endswith("/trial/2")
    (row,) = rows(tmp_path / "responses.csv")
    assert (row["participant"], row["position"], row["practice"]) == ("P01", "1", "1")
    assert (row["decision"], row["expected_class"]) == ("approve", "")
    assert 0.0 <= float(row["decision_time_s"]) < 5.0


def test_rejection_needs_an_expected_failure_class(client: FlaskClient, tmp_path: Path) -> None:
    client.get("/trial/1")
    assert client.post("/trial/1", data={"decision": "reject"}).status_code == 400
    response = client.post("/trial/1", data={"decision": "reject", "expected_class": "spill"})
    assert response.status_code == 302
    (row,) = rows(tmp_path / "responses.csv")
    assert (row["decision"], row["expected_class"]) == ("reject", "spill")


def test_invalid_answers_are_refused(client: FlaskClient, tmp_path: Path) -> None:
    client.get("/trial/1")
    assert client.post("/trial/1", data={"decision": "maybe"}).status_code == 400
    bad_class = {"decision": "reject", "expected_class": "explosion"}
    assert client.post("/trial/1", data=bad_class).status_code == 400
    assert rows(tmp_path / "responses.csv") == []


def test_an_answer_needs_the_page_to_have_been_shown(client: FlaskClient) -> None:
    assert client.post("/trial/1", data={"decision": "approve"}).status_code == 400


def test_answered_trials_are_skipped_and_not_answered_twice(
    client: FlaskClient, tmp_path: Path
) -> None:
    answer(client, 1)
    response = client.get("/trial/1")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/trial/2")
    assert client.post("/trial/1", data={"decision": "reject"}).status_code == 409
    assert len(rows(tmp_path / "responses.csv")) == 1


def test_closing_question_follows_the_last_trial(client: FlaskClient, tmp_path: Path) -> None:
    for position in range(1, 32):
        answer(client, position)
    assert answer(client, 32).endswith("/done")
    html = client.get("/done").get_data(as_text=True)
    assert "What did you base your decisions on most?" in html
    response = client.post("/done", data={"answer": "mostly the pictures"})
    assert response.status_code == 302
    (row,) = rows(tmp_path / "closing.csv")
    assert (row["participant"], row["answer"]) == ("P01", "mostly the pictures")
    assert len(rows(tmp_path / "responses.csv")) == 32


def style_of(html: str) -> str:
    styles: list[str] = re.findall(r"<style>(.*?)</style>", html, re.S)
    (style,) = styles
    return style


def test_pages_have_one_style_block_and_load_nothing_from_outside(
    app: Flask, client: FlaskClient
) -> None:
    for html in (
        app.test_client().get("/").get_data(as_text=True),
        client.get("/trial/3").get_data(as_text=True),
    ):
        style = style_of(html)
        for outside in ("<script", "<link", "http://", "https://", "@import", "url("):
            assert outside not in html, outside
        assert "system-ui" in style and "max-width" in style
        assert "@media" in style  # the images stack on narrow screens


def test_every_proposal_field_has_the_same_markup(client: FlaskClient) -> None:
    html = client.get("/trial/3").get_data(as_text=True)
    (table,) = re.findall(r"<table>(.*?)</table>", html, re.S)
    table_rows = re.findall(r"<tr>.*?</tr>", table, re.S)
    assert len(table_rows) == 11 and "Planner confidence" in table
    assert table.count("<tr") == 11
    for row in table_rows:
        assert re.fullmatch(r"<tr><td>[^<]*</td><td>[^<]*</td></tr>", row), row
    style = style_of(html)
    for selector in ("tr:", "nth-", "last-child", "confidence"):
        assert selector not in style, selector


def test_approve_and_reject_look_the_same_and_keep_their_order(client: FlaskClient) -> None:
    html = client.get("/trial/3").get_data(as_text=True)
    found = re.findall(r'(<label[^>]*>)\s*<input type="radio" name="decision" value="(\w+)">', html)
    assert [value for _, value in found] == ["approve", "reject"]
    assert found[0][0] == found[1][0] and 'class="choice"' in found[0][0]
    style = style_of(html).lower()
    for word in ("approve", "reject", "green", "red"):
        assert word not in style, word


class _Containers(HTMLParser):
    """For each element of interest, the classes of the divs around it, outermost first"""

    VOID = {"img", "input", "meta", "br", "hr", "link"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, str]] = []
        self.found: list[tuple[str, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        key = {
            "img": f"img:{a.get('src', '')}",
            "p": "counter" if a.get("class") == "progress" else "",
            "table": "table",
            "form": "form",
            "select": "select",
            "button": "button",
            "input": f"input:{a.get('value', '')}",
        }.get(tag, "")
        if key:
            self.found.append((key, [c for t, c in self.stack if t == "div"]))
        if tag not in self.VOID:
            self.stack.append((tag, a.get("class") or ""))

    def handle_endtag(self, tag: str) -> None:
        if tag not in self.VOID:
            while self.stack and self.stack.pop()[0] != tag:
                pass


def test_images_sit_left_of_the_proposal_and_the_form(client: FlaskClient) -> None:
    parser = _Containers()
    parser.feed(client.get("/trial/3").get_data(as_text=True))
    found = parser.found
    images = [(key, divs) for key, divs in found if key.startswith("img:")]
    assert [key for key, _ in images] == ["img:/trial/3/top.png", "img:/trial/3/side.png"]
    for _, divs in images:
        assert divs == ["trial", "views"]
    for key in (
        "counter",
        "table",
        "form",
        "input:approve",
        "input:reject",
        "select",
        "button",
    ):
        assert [divs for k, divs in found if k == key] == [["trial", "proposal"]], key
    keys = [key for key, _ in found]
    assert keys.index("img:/trial/3/side.png") < keys.index("counter")


def test_image_size_attributes_come_from_the_renderer(client: FlaskClient) -> None:
    html = client.get("/trial/3").get_data(as_text=True)
    width, height = IMAGE_SIZE
    tags = re.findall(r"<img [^>]*>", html)
    assert len(tags) == 2
    for tag in tags:
        assert f'width="{width}"' in tag and f'height="{height}"' in tag, tag


def test_image_size_is_4_by_3() -> None:
    width, height = IMAGE_SIZE
    assert width * 3 == height * 4, (
        f"IMAGE_SIZE {IMAGE_SIZE} is not 4:3; change the image width formula in "
        "review/templates/base.html (the 2 / 3 factor) to match"
    )


def test_trial_layout_is_centred_two_columns_and_stacks_when_narrow(client: FlaskClient) -> None:
    style = style_of(client.get("/trial/3").get_data(as_text=True))
    wide, narrow = style.split("@media (max-width: 900px)")
    (trial,) = re.findall(r"\.trial \{([^}]*)\}", wide)
    assert "grid-template-columns" in trial and "margin: 0 auto" in trial
    assert re.search(r"\.views img \{[^}]*vh", wide)
    assert re.search(r"\.trial \{[^}]*grid-template-columns: 1fr", narrow)
