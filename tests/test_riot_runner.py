"""Fast mocked tests for the Riot hCaptcha runner.

No browser, no network: the Playwright page/frame objects are replaced with
recording fakes and the solvers with deterministic stubs, so the whole
capture-only vs ``--submit`` gating is exercised in milliseconds.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

import steamgen.riot.solvers as riot_solvers
from steamgen.riot.board import (
    FAMILY_ANIMAL,
    FAMILY_ELECTRICITY,
    FAMILY_IDENTIFY_GRID,
    FAMILY_ODD_ROW,
    FAMILY_SHAPE_DRAG,
    FAMILY_SIZE_GRID,
    FAMILY_TOWERS,
    FAMILY_UNSUPPORTED,
    board_advanced,
    build_plan,
    canvas_point_to_page,
    classify_board,
    extract_grid_urls,
    parse_page_indicator,
    prompt_direction,
    sanitize,
    strip_media,
)
from steamgen.riot.runner import (
    AUTHORIZATION_URL,
    EXIT_ERROR,
    EXIT_LOGIN_FAILED,
    EXIT_NO_TARGETS,
    EXIT_OK,
    EXIT_SOLVER_UNAVAILABLE,
    EXIT_UNSUPPORTED,
    EXIT_VERIFICATION_REQUIRED,
    LOGIN_TOKEN_URL,
    PRIMARY_SELECTOR,
    TOKEN_URL,
    USERINFO_URL,
    WEB_CLIENT_ID,
    WEB_REDIRECT_URI,
    canvas_page_box,
    click_canvas_points,
    display_name_from_userinfo,
    drag_canvas_points,
    fetch_display_name,
    find_primary_button,
    handle_login_result,
    is_callback_url,
    is_login_endpoint,
    launch_persistent_context,
    login_url,
    make_auth_state,
    make_pkce,
    make_response_recorder,
    open_browser_session,
    read_board,
    run_challenge,
    sign_in,
    wait_login_result,
    wait_for_pass,
    wait_primary_button,
)
from steamgen.riot.solvers import (
    DEFAULT_ANALYZERS,
    SolverUnavailable,
    analyze_odd_row_board,
)

ROOT = Path(__file__).resolve().parents[1]
PROBE_DOM = (
    ROOT
    / "artifacts"
    / "runs"
    / "riot_probe"
    / "20261218_234149"
    / "attempt01_c01"
    / "dom.json"
)

IFRAME = {"x": 100.0, "y": 50.0, "width": 520.0, "height": 570.0}


# ---------------------------------------------------------------------------
# Board fixtures
# ---------------------------------------------------------------------------


def task_boxes() -> list[dict]:
    return [
        {"x": 10.0 + 130.0 * (i % 3), "y": 130.0 + 130.0 * (i // 3), "w": 120.0, "h": 120.0}
        for i in range(9)
    ]


def grid_board(prompt: str = "Click all items bigger than the reference object") -> dict:
    return {
        "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge",
        "prompt": prompt,
        "tasks": [
            {
                "index": i,
                "aria": f"Challenge Image {i + 1}",
                "pressed": "false",
                "rect": dict(box),
                "bg": f"https://imgs3.hcaptcha.com/tip/tile{i + 1}.jpeg",
                "inner_bg": "",
            }
            for i, box in enumerate(task_boxes())
        ],
        "reference": "https://imgs.hcaptcha.com/reference-object",
        "canvas": None,
        "buttons": [
            {
                "tag": "DIV",
                "text": "Skip",
                "aria": "Skip Challenge",
                "cls": "button-submit button",
                "disabled": False,
                "rect": {"x": 306, "y": 551, "w": 84, "h": 39},
            }
        ],
        "crumbs": 0,
        "error_text": "",
    }


def shape_drag_board(prompt: str = "Move the vial into the empty slot matching its shape") -> dict:
    return {
        "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge",
        "prompt": prompt,
        "tasks": [],
        "reference": "",
        "canvas": {
            "rect": {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0},
            "iw": 1000,
            "ih": 940,
            "png": "data:image/png;base64,cGFnZTE=",
        },
        "buttons": [
            {
                "tag": "DIV",
                "text": "Skip",
                "aria": "Skip Challenge",
                "cls": "button-submit button",
                "disabled": False,
                "rect": {"x": 426, "y": 521, "w": 84, "h": 39},
            }
        ],
        "crumbs": 0,
        "error_text": "",
    }


def animal_board(
    png: str = "data:image/png;base64,cGFnZTE=", page_of: int = 1, pages: int = 2
) -> dict:
    return {
        "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge",
        "prompt": "Click the animal with paws",
        "tasks": [],
        "reference": "",
        "canvas": {
            "rect": {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0},
            "iw": 1000,
            "ih": 940,
            "png": png,
        },
        "buttons": [
            {
                "tag": "DIV",
                "text": "Skip",
                "aria": f"Skip Challenge, page {page_of} of {pages}",
                "cls": "button-submit button",
                "disabled": False,
                "rect": {"x": 426, "y": 521, "w": 84, "h": 39},
            }
        ],
        "crumbs": pages,
        "error_text": "Please try again. \u26a0",
    }


def electricity_board(
    png: str = "data:image/png;base64,cGFnZTE=", page_of: int = 1, pages: int = 2
) -> dict:
    board = animal_board(png=png, page_of=page_of, pages=pages)
    board["prompt"] = "Select the item that uses electricity to work"
    return board


def towers_board(
    png: str = "data:image/png;base64,cGFnZTE=",
    page_of: int = 1,
    pages: int = 2,
    prompt: str = "Click on the TWO shortest towers",
) -> dict:
    board = animal_board(png=png, page_of=page_of, pages=pages)
    board["prompt"] = prompt
    return board


# ---------------------------------------------------------------------------
# Fake Playwright objects
# ---------------------------------------------------------------------------


class FakeMouse:
    def __init__(self, page: "FakePage") -> None:
        self.page = page

    def move(self, x, y, steps=None):
        self.page.events.append(("move", float(x), float(y)))

    def down(self):
        self.page.events.append(("down",))

    def up(self):
        self.page.events.append(("up",))
        self.page.ups += 1


class FakePage:
    def __init__(self, *, token_after: int | None = None) -> None:
        self.events: list[tuple] = []
        self.ups = 0
        self.token_after = token_after
        self.mouse = FakeMouse(self)
        self.screenshots: list[str] = []
        self.handlers: list[tuple] = []
        self.url = "https://authenticate.riotgames.com/login"

    def wait_for_timeout(self, ms):
        self.events.append(("wait", int(ms)))

    def evaluate(self, script, *args):
        if "h-captcha-response" in script:
            if self.token_after is not None and self.ups >= self.token_after:
                return 200
            return 0
        raise AssertionError(f"unexpected page.evaluate: {script[:60]!r}")

    def screenshot(self, path=None, **kwargs):
        self.screenshots.append(str(path))
        if path:
            Path(path).write_bytes(b"")

    def on(self, event, handler):
        self.handlers.append((event, handler))

    @property
    def frames(self):
        return []

    # helpers
    def mouse_downs(self) -> list[tuple]:
        return [event for event in self.events if event[0] == "down"]

    def mouse_moves(self) -> list[tuple]:
        return [event for event in self.events if event[0] == "move"]


class FakeLocator:
    def __init__(self, items: list[dict]) -> None:
        self.items = list(items)

    def count(self) -> int:
        return len(self.items)

    def nth(self, index: int) -> "FakeLocator":
        return FakeLocator([self.items[index]])

    def bounding_box(self):
        return dict(self.items[0]["bbox"]) if self.items else None

    def inner_text(self) -> str:
        return self.items[0].get("text", "") if self.items else ""

    def get_attribute(self, name: str):
        return (self.items[0].get("attrs") or {}).get(name) if self.items else None


class FakeElement:
    def __init__(self, box: dict, screenshots: list[str] | None = None) -> None:
        self.box = box
        self.screenshots = screenshots if screenshots is not None else []

    def bounding_box(self):
        return dict(self.box)

    def screenshot(self, path=None, **kwargs):
        if path:
            self.screenshots.append(str(path))
            Path(path).write_bytes(b"")


def button_item(label: str, *, disabled: bool = False, aria: str | None = None) -> dict:
    attrs = {}
    if disabled:
        attrs["aria-disabled"] = "true"
    return {
        "text": label,
        "attrs": {"aria-label": label if aria is None else aria, **attrs},
        "bbox": {"x": 426.0, "y": 521.0, "width": 84.0, "height": 39.0},
    }


class FakeFrame:
    def __init__(self, page, board, *, button_provider=None, iframe=IFRAME) -> None:
        self.page = page
        self._board = board
        self._board_index = 0
        self.iframe = dict(iframe)
        self.button_provider = button_provider or (lambda frame: [button_item("Skip")])
        self.button_scans = 0
        self.screenshot_paths: list[str] = []

    def evaluate(self, script):
        if isinstance(self._board, list):
            index = min(self._board_index, len(self._board) - 1)
            self._board_index += 1
            return self._board[index]
        return self._board

    def locator(self, selector):
        if selector == ".task":
            # Playwright locator boxes are page-space, so the fake adds the
            # iframe origin to the frame-local task rects.
            return FakeLocator(
                [
                    {
                        "bbox": {
                            "x": IFRAME["x"] + box["x"],
                            "y": IFRAME["y"] + box["y"],
                            "width": box["w"],
                            "height": box["h"],
                        }
                    }
                    for box in task_boxes()
                ]
            )
        if selector == PRIMARY_SELECTOR:
            self.button_scans += 1
            return FakeLocator(self.button_provider(self))
        return FakeLocator([])

    def frame_element(self):
        return FakeElement(self.iframe, self.screenshot_paths)


def skip_only(frame) -> list[dict]:
    return [button_item("Skip", aria="Skip Challenge")]


def skip_then(verify_label: str):
    def provider(frame):
        if frame.page.ups == 0:
            return [button_item("Skip", aria="Skip Challenge")]
        return [button_item(verify_label)]

    return provider


# ---------------------------------------------------------------------------
# Classification / parsing
# ---------------------------------------------------------------------------


def test_classify_size_grid_family():
    classification = classify_board(grid_board())
    assert classification["family"] == FAMILY_SIZE_GRID
    assert classification["supported"] is True
    assert classification["direction"] == "bigger"
    assert (classification["page"], classification["pages"]) == (1, 1)


def test_classify_size_grid_smaller_prompt():
    classification = classify_board(
        grid_board("Click all items smaller than the reference object")
    )
    assert classification["family"] == FAMILY_SIZE_GRID
    assert classification["direction"] == "smaller"


def test_classify_identify_grid_family():
    classification = classify_board(
        grid_board("Identify everything that you can see in the example image")
    )
    assert classification["family"] == FAMILY_IDENTIFY_GRID
    assert classification["supported"] is True
    assert classification["reason"].startswith("9 challenge tiles with a header example")


def test_classify_animal_canvas_family_and_pages():
    classification = classify_board(animal_board())
    assert classification["family"] == FAMILY_ANIMAL
    assert classification["supported"] is True
    assert (classification["page"], classification["pages"]) == (1, 2)


def test_classify_electricity_canvas_family_and_pages():
    classification = classify_board(electricity_board())
    assert classification["family"] == FAMILY_ELECTRICITY
    assert classification["supported"] is True
    assert (classification["page"], classification["pages"]) == (1, 2)
    assert classification["prompt"] == "Select the item that uses electricity to work"


def test_classify_towers_canvas_family_and_pages():
    classification = classify_board(towers_board())
    assert classification["family"] == FAMILY_TOWERS
    assert classification["supported"] is True
    assert (classification["page"], classification["pages"]) == (1, 2)
    assert classification["prompt"] == "Click on the TWO shortest towers"


def test_classify_home_sticker_canvas_as_icons_family():
    board = animal_board()
    board["prompt"] = "Select the item or pet commonly found at home"
    classification = classify_board(board)
    assert classification["family"] == FAMILY_ELECTRICITY
    assert classification["supported"] is True
    assert (classification["page"], classification["pages"]) == (1, 2)
    assert classification["reason"] == "single large canvas household item/pet sticker scene"


def test_classify_tallest_tower_prompt():
    classification = classify_board(towers_board(prompt="Click on the tallest tower"))
    assert classification["family"] == FAMILY_TOWERS
    assert classification["supported"] is True


def test_classify_unsupported_grid_prompt():
    classification = classify_board(grid_board("Click all items related to sports"))
    assert classification["family"] == FAMILY_UNSUPPORTED
    assert classification["supported"] is False
    assert "size-comparison" in classification["reason"]


def test_classify_unsupported_empty_board():
    classification = classify_board({})
    assert classification["family"] == FAMILY_UNSUPPORTED
    assert classification["supported"] is False


def test_classify_unsupported_grid_without_reference():
    board = grid_board()
    board["reference"] = ""
    classification = classify_board(board)
    assert classification["family"] == FAMILY_UNSUPPORTED
    assert "reference" in classification["reason"]


def test_classify_unsupported_tiny_canvas():
    board = animal_board()
    board["canvas"]["rect"] = {"x": 10, "y": 10, "w": 200, "h": 150}
    board["canvas"]["iw"] = 400
    board["canvas"]["ih"] = 300
    assert classify_board(board)["family"] == FAMILY_UNSUPPORTED


def test_prompt_direction():
    assert prompt_direction("Click all items bigger than the reference object") == "bigger"
    assert prompt_direction("Click all items smaller than the reference object") == "smaller"
    assert prompt_direction("Click the animal with paws") == ""


def test_parse_page_indicator():
    assert parse_page_indicator("", [{"aria": "Skip Challenge, page 2 of 3"}]) == (2, 3)
    assert parse_page_indicator("click things, page 1 of 2") == (1, 2)
    assert parse_page_indicator("", [], 4) == (1, 4)
    assert parse_page_indicator("no pages here") == (1, 1)


# ---------------------------------------------------------------------------
# Grid image extraction
# ---------------------------------------------------------------------------


def test_extract_grid_urls_from_probe_dom_json():
    if not PROBE_DOM.is_file():
        pytest.skip("riot_probe dom.json fixture is not present")
    payload = json.loads(PROBE_DOM.read_text(encoding="utf8"))
    urls = extract_grid_urls(payload)
    assert urls["complete"] is True
    assert urls["source"] == "media"
    assert len(urls["tiles"]) == 9
    assert len(set(urls["tiles"])) == 9
    assert urls["reference"].startswith("https://imgs.hcaptcha.com/")
    assert all(url.startswith("https://imgs3.hcaptcha.com/tip/") for url in urls["tiles"])

    # DOM order must follow "Challenge Image N", not the media array order.
    first_tile = next(
        item
        for item in payload["media"]
        if (item.get("rect") or {}).get("x") == 10
        and (item.get("rect") or {}).get("y") == 130
    )
    assert first_tile["bg"].strip('url(")') == urls["tiles"][0]


def test_extract_grid_urls_handles_task_style_and_data_uri():
    payload = {
        "tasks": [
            {
                "aria": f"Challenge Image {i + 1}",
                "bg": "",
                "inner_bg": f'url("https://imgs3.hcaptcha.com/tip/tile{i + 1}.jpeg")',
            }
            for i in range(9)
        ],
        "reference": 'url("data:image/png;base64,AAAA") 50% 50% / 90px 90px',
    }
    urls = extract_grid_urls(payload)
    assert urls["complete"] is True
    assert urls["tiles"][3] == "https://imgs3.hcaptcha.com/tip/tile4.jpeg"
    assert urls["reference"].startswith("data:image/png;base64,")


def test_extract_grid_urls_incomplete_without_reference():
    payload = {
        "tasks": [{"aria": f"Challenge Image {i + 1}", "bg": "https://x/t.jpeg"} for i in range(9)],
        "reference": "",
    }
    assert extract_grid_urls(payload)["complete"] is False


# ---------------------------------------------------------------------------
# Coordinate mapping
# ---------------------------------------------------------------------------


def test_canvas_point_to_page_formula():
    rect = {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0}
    assert canvas_point_to_page(rect, IFRAME, 0, 0) == (110.0, 60.0)
    assert canvas_point_to_page(rect, IFRAME, 1000, 940) == (610.0, 530.0)

    x, y = canvas_point_to_page(rect, IFRAME, 692, 632)
    assert x == pytest.approx(110.0 + 346.0)
    assert y == pytest.approx(60.0 + 316.0)

    # x and y scale independently: CSS box 500x470 over a 1000x940 backing.
    x, y = canvas_point_to_page(rect, {"x": 0.0, "y": 0.0}, 500, 470)
    assert (x, y) == (260.0, 245.0)


def test_canvas_page_box_uses_iframe_offset():
    page = FakePage()
    frame = FakeFrame(page, animal_board())
    box = canvas_page_box(frame, animal_board())
    assert box is not None
    assert box["mapped"] is True
    assert box["iframe"]["x"] == IFRAME["x"]
    assert box["rect"]["w"] == 500.0


def test_click_canvas_points_maps_into_page_space():
    page = FakePage()
    frame = FakeFrame(page, animal_board())
    box = canvas_page_box(frame, animal_board())
    clicks = click_canvas_points(page, box, [[500.0, 470.0]])
    assert clicks[0]["page"] == [360.0, 295.0]
    assert page.mouse_downs()
    assert page.mouse_moves()[-1][1:] == pytest.approx((360.0, 295.0))


# ---------------------------------------------------------------------------
# Button gating
# ---------------------------------------------------------------------------


def test_find_primary_button_never_returns_skip():
    page = FakePage()
    frame = FakeFrame(page, grid_board(), button_provider=skip_only)
    assert find_primary_button(frame) is None


def test_find_primary_button_prefers_verify_over_skip():
    page = FakePage()
    frame = FakeFrame(
        page,
        grid_board(),
        button_provider=lambda f: [
            button_item("Skip", aria="Skip Challenge"),
            button_item("Verify"),
        ],
    )
    button = find_primary_button(frame)
    assert button is not None
    assert button["label"] == "Verify"
    assert button["index"] == 1


def test_find_primary_button_ignores_disabled():
    page = FakePage()
    frame = FakeFrame(
        page, grid_board(), button_provider=lambda f: [button_item("Verify", disabled=True)]
    )
    assert find_primary_button(frame) is None


def test_wait_primary_button_waits_for_label_change():
    page = FakePage()
    frame = FakeFrame(page, grid_board(), button_provider=skip_then("Verify"))
    assert find_primary_button(frame) is None
    page.ups = 1  # tiles have been clicked
    button = wait_primary_button(page, frame, timeout_ms=500, poll_ms=100)
    assert button is not None
    assert button["label"] == "Verify"


# ---------------------------------------------------------------------------
# read_board / artifact hygiene
# ---------------------------------------------------------------------------


def test_read_board_normalises_geometry_and_strips_secrets():
    raw = {
        "url": "https://x/hcaptcha.html#frame=challenge",
        "prompt": "Click all items bigger than the reference object",
        "tasks": [
            {
                "index": i,
                "aria": f"Challenge Image {i + 1}",
                "rect": {"x": 10, "y": 130, "w": 120, "h": 120},
                "bg": 'url("https://imgs3.hcaptcha.com/tip/t.jpeg")',
                "inner_bg": "",
            }
            for i in range(9)
        ],
        "reference": 'url("https://imgs.hcaptcha.com/ref")',
        "canvas": None,
        "buttons": [],
        "crumbs": 0,
        "error_text": "",
    }
    page = FakePage()
    frame = FakeFrame(page, raw)
    board = read_board(frame)
    assert board["tasks"][0]["rect"]["w"] == 120.0
    assert board["reference"] == "https://imgs.hcaptcha.com/ref"
    assert board["tasks"][0]["bg"] == "https://imgs3.hcaptcha.com/tip/t.jpeg"


def test_strip_media_and_sanitize_drop_pixels():
    board = animal_board()
    stripped = strip_media(board)
    assert "png" not in stripped["canvas"]
    detail = {"png": "data:image/png;base64," + "A" * 200, "points": [[1, 2]]}
    clean = sanitize(detail)
    assert "png" not in clean
    assert clean["points"] == [[1, 2]]


# ---------------------------------------------------------------------------
# Capture-only gating
# ---------------------------------------------------------------------------


def test_capture_only_never_clicks_grid(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, grid_board(), button_provider=skip_only)
    calls: list[str] = []

    def analyzer(board, out_dir):
        calls.append(board["prompt"])
        return {"family": FAMILY_SIZE_GRID, "selected": [1, 4, 7], "detail": {"selected": [1, 4, 7]}}

    result = run_challenge(
        page, frame, tmp_path, submit=False, analyzers={FAMILY_SIZE_GRID: analyzer}
    )

    assert result["exit_code"] == EXIT_OK
    assert result["clicks"] == []
    assert calls and calls[0].startswith("Click all items bigger")
    assert not any(event[0] in ("down", "up") for event in page.events)
    assert frame.button_scans == 0

    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["supported"] is True
    assert plan["submit"] is False
    assert plan["targets"] == [1, 4, 7]
    assert [action["index"] for action in plan["actions"]] == [1, 4, 7]
    # tile 1 centre = iframe(100,50) + task rect (140,130) + 60
    assert plan["actions"][0]["center_page"] == [300.0, 240.0]
    assert (tmp_path / "analysis.json").is_file()
    assert (tmp_path / "page.png").is_file()
    assert (tmp_path / "frame.png").is_file()
    board_json = (tmp_path / "board.json").read_text(encoding="utf8")
    assert "data:image" not in board_json


def test_capture_only_canvas_plan_maps_points(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, animal_board(), button_provider=skip_only)

    def analyzer(board, out_dir):
        return {"family": FAMILY_ANIMAL, "points": [[500.0, 470.0]], "detail": {"points": [[500.0, 470.0]]}}

    result = run_challenge(
        page, frame, tmp_path, submit=False, analyzers={FAMILY_ANIMAL: analyzer}
    )

    assert result["exit_code"] == EXIT_OK
    assert not any(event[0] in ("down", "up") for event in page.events)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["pages"] == 2
    assert plan["actions"][0]["point"] == [500.0, 470.0]
    assert plan["actions"][0]["page"] == [360.0, 295.0]
    assert any("2 pages" in note for note in plan["notes"])
    assert (tmp_path / "canvas.png").read_bytes() == b"page1"


# ---------------------------------------------------------------------------
# Submit path
# ---------------------------------------------------------------------------


def test_submit_grid_clicks_tiles_and_verify_once(tmp_path):
    page = FakePage(token_after=4)
    frame = FakeFrame(page, grid_board(), button_provider=skip_then("Verify"))

    def analyzer(board, out_dir):
        return {"family": FAMILY_SIZE_GRID, "selected": [1, 4, 7], "detail": {}}

    result = run_challenge(
        page, frame, tmp_path, submit=True, analyzers={FAMILY_SIZE_GRID: analyzer}
    )

    assert result["exit_code"] == EXIT_OK
    assert result["token"] is True
    assert result["passed"] is True
    assert len(page.mouse_downs()) == 4  # 3 tiles + exactly one Verify
    assert len(result["pages"]) == 1
    assert result["pages"][0]["button"] == "Verify"
    assert [click["index"] for click in result["clicks"]] == [1, 4, 7]

    # Each selected tile was clicked inside its page-space rectangle.
    moves = page.mouse_moves()
    for index in (1, 4, 7):
        rect = task_boxes()[index]
        left = IFRAME["x"] + rect["x"]
        top = IFRAME["y"] + rect["y"]
        assert any(
            left <= x <= left + rect["w"] and top <= y <= top + rect["h"]
            for _, x, y in moves
        ), index

    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["button"]["label"] == "Verify"
    assert plan["button"]["clicked"] is not None


def test_submit_identify_grid_clicks_tiles_and_verify_once(tmp_path):
    page = FakePage(token_after=4)
    board = grid_board("Identify everything that you can see in the example image")
    frame = FakeFrame(page, board, button_provider=skip_then("Verify"))

    def analyzer(board, out_dir):
        return {"family": FAMILY_IDENTIFY_GRID, "selected": [1, 6, 8], "detail": {}}

    result = run_challenge(
        page, frame, tmp_path, submit=True, analyzers={FAMILY_IDENTIFY_GRID: analyzer}
    )

    assert result["exit_code"] == EXIT_OK
    assert result["family"] == FAMILY_IDENTIFY_GRID
    assert result["token"] is True
    assert result["passed"] is True
    assert len(page.mouse_downs()) == 4  # 3 tiles + exactly one Verify
    assert [click["index"] for click in result["clicks"]] == [1, 6, 8]
    assert result["pages"][0]["button"] == "Verify"


def test_submit_canvas_two_pages_solves_twice(tmp_path):
    page = FakePage(token_after=4)
    boards = [animal_board(png="data:image/png;base64,cGFnZTE="), animal_board(png="data:image/png;base64,cGFnZTI=")]
    frame = FakeFrame(
        page,
        boards,
        button_provider=lambda f: [button_item("Skip")]
        if page.ups == 0
        else [button_item("Next" if page.ups == 1 else "Verify")],
    )
    analysed: list[str] = []

    def analyzer(board, out_dir):
        analysed.append(board["canvas"]["png"])
        point = [[100.0, 300.0]] if len(analysed) == 1 else [[200.0, 400.0]]
        return {"family": FAMILY_ANIMAL, "points": point, "detail": {"points": point}}

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ANIMAL: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_OK
    assert len(analysed) == 2
    assert analysed[0] != analysed[1]
    assert [page_info["button"] for page_info in result["pages"]] == ["Next", "Verify"]
    assert len(page.mouse_downs()) == 4  # point+Next, point+Verify
    assert result["pages"][1]["points"] == [[200.0, 400.0]]
    assert result["token"] is True


def test_capture_only_electricity_plan_maps_point(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, electricity_board(), button_provider=skip_only)

    def analyzer(board, out_dir):
        return {
            "family": FAMILY_ELECTRICITY,
            "points": [[335.0, 544.0]],
            "detail": {"points": [[335.0, 544.0]]},
        }

    result = run_challenge(
        page, frame, tmp_path, submit=False, analyzers={FAMILY_ELECTRICITY: analyzer}
    )

    assert result["exit_code"] == EXIT_OK
    assert result["family"] == FAMILY_ELECTRICITY
    assert not any(event[0] in ("down", "up") for event in page.events)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["solver"] == "icons"
    assert plan["pages"] == 2
    assert plan["targets"] == [[335.0, 544.0]]
    assert plan["actions"][0]["kind"] == "canvas"
    assert plan["actions"][0]["point"] == [335.0, 544.0]
    # iframe(100,50) + canvas(10,10) + (335/1000*500, 544/940*470)
    assert plan["actions"][0]["page"] == [277.5, 332.0]
    assert plan["button"]["selector"] == PRIMARY_SELECTOR
    assert any("2 pages" in note for note in plan["notes"])
    assert (tmp_path / "canvas.png").read_bytes() == b"page1"


def test_submit_electricity_two_pages_solves_twice(tmp_path):
    page = FakePage(token_after=4)
    boards = [
        electricity_board(png="data:image/png;base64,cGFnZTE=", page_of=1, pages=2),
        electricity_board(png="data:image/png;base64,cGFnZTI=", page_of=2, pages=2),
    ]
    frame = FakeFrame(
        page,
        boards,
        button_provider=lambda f: [button_item("Skip")]
        if page.ups == 0
        else [button_item("Next" if page.ups == 1 else "Verify")],
    )
    analysed: list[str] = []

    def analyzer(board, out_dir):
        analysed.append(board["canvas"]["png"])
        point = [[335.0, 544.0]] if len(analysed) == 1 else [[620.0, 410.0]]
        return {"family": FAMILY_ELECTRICITY, "points": point, "detail": {"points": point}}

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ELECTRICITY: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_OK
    assert len(analysed) == 2
    assert analysed[0] != analysed[1]
    assert [page_info["button"] for page_info in result["pages"]] == ["Next", "Verify"]
    assert len(page.mouse_downs()) == 4  # point+Next, point+Verify
    assert all(click["kind"] == "canvas" for click in result["clicks"])
    assert result["pages"][0]["points"] == [[335.0, 544.0]]
    assert result["pages"][1]["points"] == [[620.0, 410.0]]
    assert result["token"] is True
    assert result["passed"] is True


def test_default_analyzers_register_electricity_family():
    assert FAMILY_ELECTRICITY in DEFAULT_ANALYZERS
    assert callable(DEFAULT_ANALYZERS[FAMILY_ELECTRICITY])


def test_capture_only_towers_plan_maps_two_points(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, towers_board(), button_provider=skip_only)

    points = [[292.0, 565.0], [557.0, 612.0]]

    def analyzer(board, out_dir):
        return {"family": FAMILY_TOWERS, "points": points, "detail": {"points": points}}

    result = run_challenge(
        page, frame, tmp_path, submit=False, analyzers={FAMILY_TOWERS: analyzer}
    )

    assert result["exit_code"] == EXIT_OK
    assert result["family"] == FAMILY_TOWERS
    assert not any(event[0] in ("down", "up") for event in page.events)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["solver"] == "towers"
    assert plan["pages"] == 2
    assert plan["targets"] == points
    assert [action["kind"] for action in plan["actions"]] == ["canvas", "canvas"]
    # iframe(100,50) + canvas(10,10) + (292/1000*500, 565/940*470)
    assert plan["actions"][0]["page"] == [256.0, 342.5]
    assert any("2 pages" in note for note in plan["notes"])


def test_submit_towers_two_pages_solves_twice(tmp_path):
    page = FakePage(token_after=6)
    boards = [
        towers_board(png="data:image/png;base64,cGFnZTE=", page_of=1, pages=2),
        towers_board(png="data:image/png;base64,cGFnZTI=", page_of=2, pages=2),
    ]
    frame = FakeFrame(
        page,
        boards,
        button_provider=lambda f: [button_item("Skip")]
        if page.ups == 0
        else [button_item("Next" if page.ups == 2 else "Verify")],
    )
    analysed: list[str] = []

    def analyzer(board, out_dir):
        analysed.append(board["canvas"]["png"])
        points = (
            [[292.0, 565.0], [557.0, 612.0]]
            if len(analysed) == 1
            else [[200.0, 400.0], [700.0, 500.0]]
        )
        return {"family": FAMILY_TOWERS, "points": points, "detail": {"points": points}}

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_TOWERS: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_OK
    assert len(analysed) == 2
    assert analysed[0] != analysed[1]
    assert [page_info["button"] for page_info in result["pages"]] == ["Next", "Verify"]
    assert len(page.mouse_downs()) == 6  # (2 points + Next) + (2 points + Verify)
    assert result["pages"][0]["points"] == [[292.0, 565.0], [557.0, 612.0]]
    assert result["pages"][1]["points"] == [[200.0, 400.0], [700.0, 500.0]]
    assert result["family"] == FAMILY_TOWERS
    assert result["solver"] == "towers"
    assert result["token"] is True
    assert result["passed"] is True


def test_default_analyzers_register_towers_family():
    assert FAMILY_TOWERS in DEFAULT_ANALYZERS
    assert callable(DEFAULT_ANALYZERS[FAMILY_TOWERS])


# ---------------------------------------------------------------------------
# Fail-closed paths
# ---------------------------------------------------------------------------


def test_unsupported_family_fails_closed_without_clicks(tmp_path):
    page = FakePage()
    frame = FakeFrame(
        page, grid_board("Click all items related to sports"), button_provider=skip_only
    )
    result = run_challenge(page, frame, tmp_path, submit=True, analyzers={})

    assert result["exit_code"] == EXIT_UNSUPPORTED
    assert not page.mouse_downs()
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["supported"] is False
    assert "size-comparison" in " ".join(plan["notes"])


def test_no_targets_fails_closed_without_clicks(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, grid_board(), button_provider=skip_then("Verify"))

    def analyzer(board, out_dir):
        return {"family": FAMILY_SIZE_GRID, "selected": [], "detail": {"selected": []}}

    result = run_challenge(
        page, frame, tmp_path, submit=True, analyzers={FAMILY_SIZE_GRID: analyzer}
    )

    assert result["exit_code"] == EXIT_NO_TARGETS
    assert not page.mouse_downs()
    assert frame.button_scans == 0


def test_solver_unavailable_fails_closed(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, grid_board(), button_provider=skip_then("Verify"))

    def analyzer(board, out_dir):
        raise SolverUnavailable("size_grid solver unavailable: ImportError")

    result = run_challenge(
        page, frame, tmp_path, submit=True, analyzers={FAMILY_SIZE_GRID: analyzer}
    )

    assert result["exit_code"] == EXIT_SOLVER_UNAVAILABLE
    assert not page.mouse_downs()
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["supported"] is False
    assert "unavailable" in " ".join(plan["notes"])


def test_missing_verify_button_never_clicks_skip(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, grid_board(), button_provider=skip_only)

    def analyzer(board, out_dir):
        return {"family": FAMILY_SIZE_GRID, "selected": [2], "detail": {}}

    result = run_challenge(
        page, frame, tmp_path, submit=True, analyzers={FAMILY_SIZE_GRID: analyzer}
    )

    assert result["exit_code"] != EXIT_OK
    assert "Skip" in result["error"]
    # one tile click happened, but no Skip/Verify press
    assert len(page.mouse_downs()) == 1
    assert all(click["kind"] == "tile" for click in result["clicks"])


# ---------------------------------------------------------------------------
# Plan builder edge cases
# ---------------------------------------------------------------------------


def test_build_plan_drops_invalid_tile_indices():
    board = grid_board()
    classification = classify_board(board)
    plan = build_plan(
        board, classification, {"selected": [0, 9, -1, "x", 3]}, submit=False
    )
    assert plan["targets"] == [0, 3]
    assert [action["index"] for action in plan["actions"]] == [0, 3]


# ---------------------------------------------------------------------------
# Login response capture / display name (in-memory only)
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, url, status=200, method="PUT", data=None, *, raise_json=False):
        self.url = url
        self.status = status
        self.request = type("Req", (), {"method": method})()
        self._data = data
        self._raise_json = raise_json

    def json(self):
        if self._raise_json:
            raise ValueError("no json")
        return self._data


def test_response_recorder_keeps_login_token_out_of_events():
    events: list[dict] = []
    state: dict = {}
    recorder = make_response_recorder(events, login_state=state)
    secret_token = "SECRET-LOGIN-TOKEN-123"
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="PUT",
            data={"type": "response", "success": {"login_token": secret_token}},
        )
    )
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="GET",
            data={"type": "auth"},
        )
    )
    recorder(
        FakeResponse("https://authenticate.riotgames.com/api/v1/other", status=200)
    )
    assert len(events) == 2
    assert events[0] == {
        "path": "/api/v1/login",
        "status": 200,
        "method": "PUT",
        "has_success": True,
        "type": "response",
    }
    assert events[1]["method"] == "GET"
    assert events[1]["has_success"] is False
    # token lives only in the caller-owned in-memory state
    assert state["login_token"] == secret_token
    assert secret_token not in json.dumps(events)


def test_response_recorder_ignores_unparseable_or_failed_login():
    events: list[dict] = []
    state: dict = {}
    recorder = make_response_recorder(events, login_state=state)
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="PUT",
            raise_json=True,
        )
    )
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="PUT",
            data={"type": "response", "error": {"captcha": "invalid"}},
        )
    )
    assert state == {}
    assert [e["has_success"] for e in events] == [False, False]


def test_response_recorder_keeps_safe_error_codes_without_echoing_text():
    events: list[dict] = []
    recorder = make_response_recorder(events, login_state={})
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="PUT",
            data={
                "type": "response",
                "error": {
                    "captcha": "invalid",
                    "message": "User demo_account_xyz: bad password hunter2",
                    "username": "demo_account_xyz",
                },
            },
        )
    )
    assert events[0]["has_success"] is False
    assert events[0]["error"] == {"type": "response", "error": {"captcha": "invalid"}}
    dumped = json.dumps(events)
    assert "demo_account_xyz" not in dumped
    assert "hunter2" not in dumped


def test_wait_login_result_reports_put_success():
    class P:
        url = "https://authenticate.riotgames.com/login"

        def wait_for_timeout(self, ms):
            pass

    events = [
        {"path": "/api/v1/login", "status": 200, "method": "GET", "has_success": False},
        {
            "path": "/api/v1/login",
            "status": 200,
            "method": "PUT",
            "has_success": True,
            "login_token": "NEVER-SURFACES",
        },
    ]
    result = wait_login_result(P(), events)
    assert result["posted"] is True
    assert result["status"] == 200
    assert result["method"] == "PUT"
    assert result["has_success"] is True
    assert "login_token" not in json.dumps(result)


def test_wait_login_result_waits_past_get_until_put_success():
    events: list[dict] = [
        {"path": "/api/v1/login", "status": 200, "method": "GET", "has_success": False}
    ]

    class P:
        url = "https://authenticate.riotgames.com/login"

        def __init__(self):
            self.polls = 0

        def wait_for_timeout(self, ms):
            self.polls += 1
            if self.polls == 2:
                events.append(
                    {
                        "path": "/api/v1/login",
                        "status": 200,
                        "method": "PUT",
                        "has_success": True,
                    }
                )

    p = P()
    result = wait_login_result(p, events, timeout=2.0)
    assert p.polls == 2
    assert result["posted"] is True
    assert result["method"] == "PUT"
    assert result["status"] == 200
    assert result["has_success"] is True


def test_wait_login_result_get_only_times_out_unposted():
    events: list[dict] = [
        {"path": "/api/v1/login", "status": 200, "method": "GET", "has_success": False}
    ]

    class P:
        url = "https://authenticate.riotgames.com/login"

        def wait_for_timeout(self, ms):
            pass

    result = wait_login_result(P(), events, timeout=0.0)
    assert result["posted"] is False
    assert result["method"] == ""
    assert result["status"] is None
    assert result["has_success"] is False
    assert result["redirected"] is False


def test_wait_login_result_detects_redirect_after_solve():
    class P:
        url = "https://authenticate.riotgames.com/login"

        def wait_for_timeout(self, ms):
            self.url = "https://play.riotgames.com/"

    p = P()
    result = wait_login_result(p, [], timeout=2.0)
    assert result["posted"] is False
    assert result["redirected"] is True
    assert result["url"] == "https://play.riotgames.com/"


def test_display_name_from_userinfo_prefers_acct_fields():
    data = {
        "acct": {
            "game_name": "HiddenFox",
            "tag_line": "NA1",
            "email": "private@example.com",
            "puuid": "p",
        },
        "sub": "x",
    }
    assert display_name_from_userinfo(data) == {
        "game_name": "HiddenFox",
        "tag_line": "NA1",
        "display_name": "HiddenFox#NA1",
    }
    assert display_name_from_userinfo({"game_name": "Solo"}) == {
        "game_name": "Solo",
        "tag_line": "",
        "display_name": "Solo",
    }
    assert display_name_from_userinfo({"acct": {"email": "x@y"}}) is None
    assert display_name_from_userinfo(None) is None


class FakeApiResponse:
    def __init__(self, status=200, data=None):
        self.status = status
        self._data = data

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


class FakeRequestClient:
    def __init__(self, *, authorize_uri=True, userinfo=None):
        self.calls: list[dict] = []
        self.authorize_uri = authorize_uri
        self.userinfo = userinfo if userinfo is not None else {
            "acct": {"game_name": "HiddenFox", "tag_line": "NA1"}
        }

    def post(self, url, *, data=None, headers=None, timeout=None):
        self.calls.append({"url": url, "data": data, "headers": headers or {}})
        if url == LOGIN_TOKEN_URL:
            return FakeApiResponse(200, {"ok": True})
        if url == AUTHORIZATION_URL:
            if not self.authorize_uri:
                return FakeApiResponse(200, {"type": "auth"})
            uri = (
                "http://localhost/redirect#access_token=SECRET-ACCESS"
                "&id_token=SECRET-ID&expires_in=3600&scope=openid"
            )
            return FakeApiResponse(
                200, {"type": "response", "response": {"parameters": {"uri": uri}}}
            )
        if url == USERINFO_URL:
            return FakeApiResponse(200, self.userinfo)
        raise AssertionError(f"unexpected url {url}")


def test_fetch_display_name_uses_and_drops_login_token():
    client = FakeRequestClient()
    state = {"login_token": "ONE-TIME-TOKEN"}
    identity = fetch_display_name(client, state)
    assert identity["ok"] is True
    assert identity["display_name"] == "HiddenFox#NA1"
    assert identity["stages"] == {
        "login_token_status": 200,
        "authorization_status": 200,
        "userinfo_status": 200,
    }
    assert state["login_token"] is None
    # login token was sent only to login-token; bearer only to userinfo
    urls = [c["url"] for c in client.calls]
    assert urls == [LOGIN_TOKEN_URL, AUTHORIZATION_URL, USERINFO_URL]
    assert client.calls[0]["data"]["login_token"] == "ONE-TIME-TOKEN"
    assert "Authorization" not in client.calls[0]["headers"]
    assert client.calls[2]["headers"]["Authorization"] == "Bearer SECRET-ACCESS"
    # nothing secret is present in the returned summary
    dumped = json.dumps(identity)
    assert "ONE-TIME-TOKEN" not in dumped
    assert "SECRET-ACCESS" not in dumped
    assert "SECRET-ID" not in dumped
    assert "HiddenFox#NA1" in dumped


def test_fetch_display_name_fails_closed_without_token():
    client = FakeRequestClient(authorize_uri=False)
    identity = fetch_display_name(client, {"login_token": "T"})
    assert identity["ok"] is False
    assert identity["display_name"] == ""
    assert identity["error"] == "authorization did not return a token"
    assert identity["stages"]["authorization_status"] == 200
    assert all(c["url"] != USERINFO_URL for c in client.calls)


def test_fetch_display_name_handles_missing_userinfo_name():
    client = FakeRequestClient(userinfo={"acct": {"email": "hidden@example.com"}})
    identity = fetch_display_name(client, {})
    assert identity["ok"] is False
    assert identity["display_name"] == ""
    assert identity["error"] == "userinfo did not include a display name"
    assert "hidden@example.com" not in json.dumps(identity)


# ---------------------------------------------------------------------------
# Shape-drag ("Move the vial into the empty slot matching its shape")
# ---------------------------------------------------------------------------


def shape_analyzer(board=None, out_dir=None):
    return {
        "family": FAMILY_SHAPE_DRAG,
        "drag": {"from": [237.0, 432.0], "to": [538.0, 379.0]},
        "detail": {"chosen_bbox": [493, 344, 95, 180], "iou_margin": 0.16},
    }


def test_classify_shape_drag_family():
    board = shape_drag_board()
    result = classify_board(board)
    assert result["family"] == FAMILY_SHAPE_DRAG
    assert result["supported"] is True
    assert result["reason"] == "drag the movable object into the matching empty slot"


def test_shape_drag_capture_only_records_plan_without_mouse(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, shape_drag_board(), button_provider=skip_only)
    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=False,
        analyzers={FAMILY_SHAPE_DRAG: shape_analyzer},
    )
    assert result["exit_code"] == EXIT_OK
    assert result["family"] == FAMILY_SHAPE_DRAG
    assert result["solver"] == "shape_drag"
    assert result["targets"] == [[538.0, 379.0]]
    assert result["clicks"] == []
    assert not page.mouse_downs()
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["drag"] == {"from": [237.0, 432.0], "to": [538.0, 379.0]}
    action = plan["actions"][0]
    assert action["kind"] == "drag"
    assert action["page_from"] == [228.5, 276.0]
    assert action["page_to"] == [379.0, 249.5]


def test_shape_drag_submit_drags_once_then_clicks_verify(tmp_path):
    page = FakePage(token_after=2)
    frame = FakeFrame(
        page,
        shape_drag_board(),
        button_provider=skip_then("Verify"),
    )
    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_SHAPE_DRAG: shape_analyzer},
    )
    assert result["exit_code"] == EXIT_OK
    assert result["passed"] is True
    assert result["token"] is True
    assert len(result["clicks"]) == 1
    drag = result["clicks"][0]
    assert drag["kind"] == "drag"
    assert drag["from"] == [237.0, 432.0]
    assert drag["to"] == [538.0, 379.0]
    assert result["pages"][0]["button"] == "Verify"

    # One press for the drag and one for Verify; never Skip.
    downs = page.mouse_downs()
    assert len(downs) == 2
    events = page.events
    down_indices = [i for i, e in enumerate(events) if e[0] == "down"]
    up_indices = [i for i, e in enumerate(events) if e[0] == "up"]
    first_down, first_up = down_indices[0], up_indices[0]
    # The drag releases at the mapped target page coordinates.
    release_moves = [
        e for e in events[first_down:first_up] if e[0] == "move"
    ]
    assert release_moves[-1][1:] == (379.0, 249.5)
    assert len(release_moves) >= 18
    # The only post-drag button press is Verify (the initial Skip was never clicked).
    assert frame.button_provider(frame)[0]["text"] == "Verify"


def test_shape_drag_missing_endpoint_fails_closed(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, shape_drag_board(), button_provider=skip_only)

    def analyzer(board, out_dir):
        return {"family": FAMILY_SHAPE_DRAG, "drag": {}, "detail": {}}

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_SHAPE_DRAG: analyzer},
    )
    assert result["exit_code"] == EXIT_NO_TARGETS
    assert not page.mouse_downs()


def test_drag_canvas_points_maps_both_ends():
    page = FakePage()
    box = {
        "rect": {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0},
        "iframe": {"x": 100.0, "y": 50.0, "width": 520.0, "height": 570.0},
        "iw": 1000.0,
        "ih": 940.0,
    }
    drag = drag_canvas_points(page, box, [100.0, 200.0], [800.0, 600.0])
    assert drag == {
        "kind": "drag",
        "from": [100.0, 200.0],
        "to": [800.0, 600.0],
        "page_from": [160.0, 160.0],
        "page_to": [510.0, 360.0],
    }
    assert len(page.mouse_downs()) == 1
    mouse_events = [e for e in page.events if e[0] in ("down", "up", "move")]
    assert mouse_events[-1] == ("up",)


# ---------------------------------------------------------------------------
# Odd-row ("Click the object that is different from its row")
# ---------------------------------------------------------------------------

ODD_ROW_BOARD_JSON = (
    ROOT
    / "artifacts"
    / "runs"
    / "riot_solve"
    / "20261219_123740"
    / "board.json"
)
ODD_ROW_PROMPT = "Click the object that is different from its row"
# Page-local canvas-backing points returned by the (stubbed) odd-row solver.
# Each page has a single odd object, so there is exactly one click per page.
ODD_ROW_POINTS = [[250.0, 120.0]]
ODD_ROW_POINTS_PAGE2 = [[750.0, 350.0]]


def odd_row_board(
    *,
    png: str = "data:image/png;base64,cGFnZTE=",
    page_of: int = 1,
    pages: int = 2,
    prompt: str = ODD_ROW_PROMPT,
) -> dict:
    """Captured odd-row page shape: large canvas, Skip-only footer, no tasks."""
    return {
        "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge",
        "prompt": prompt,
        "tasks": [],
        "reference": "",
        "canvas": {
            "rect": {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0},
            "iw": 1000,
            "ih": 940,
            "png": png,
        },
        "buttons": [
            {
                "tag": "DIV",
                "text": "Skip",
                "aria": f"Skip Challenge, page {page_of} of {pages}",
                "title": f"Skip Challenge, page {page_of} of {pages}",
                "cls": "button-submit button",
                "disabled": False,
                "rect": {"x": 426, "y": 521, "w": 84, "h": 39},
            },
            {
                "tag": "DIV",
                "text": "EN",
                "aria": "EN - English, Select a language",
                "title": "",
                "cls": "button",
                "disabled": False,
                "rect": {"x": 10, "y": 490, "w": 26, "h": 16},
            },
            {
                "tag": "BUTTON",
                "text": "",
                "aria": "About hCaptcha & Accessibility Options",
                "title": "About hCaptcha & Accessibility Options",
                "cls": "button",
                "disabled": False,
                "rect": {"x": 10, "y": 520.5, "w": 37, "h": 37},
            },
            {
                "tag": "A",
                "text": "",
                "aria": "",
                "title": "hCaptcha logo, opens new window with more information",
                "cls": "hcaptcha-logo",
                "disabled": False,
                "rect": {"x": 244, "y": 521, "w": 35, "h": 35},
            },
        ],
        "crumbs": pages,
        "error_text": "Please try again. \u26a0\ufe0f",
    }


def odd_row_analyzer(board=None, out_dir=None):
    return {
        "family": FAMILY_ODD_ROW,
        "points": [list(point) for point in ODD_ROW_POINTS],
        "rows": [{"row": index, "odd_index": 1} for index in range(4)],
        "detail": {"rows": 4, "page_prompt": (board or {}).get("prompt", "")},
    }


class OddRowFrame(FakeFrame):
    """Stateful fake odd-row canvas: the page advances after its odd click.

    ``page.ups`` (one per mouse release) drives the state, mirroring how real
    hCaptcha swaps the canvas after the single odd-object click.  ``verify_pages``
    lists 0-based pages that show a Verify/Next button once their click is done;
    every other page (like captured odd-row page 1) only shows Skip.
    """

    def __init__(
        self,
        page,
        boards,
        *,
        advance_after: int = 1,
        auto_advance: bool = True,
        verify_pages=(),
        verify_labels=None,
        iframe=IFRAME,
    ) -> None:
        super().__init__(page, boards[0], iframe=iframe)
        self.boards = list(boards)
        self.page_index = 0
        self.page_start_ups = 0
        self.advance_after = advance_after
        self.auto_advance = auto_advance
        self.verify_pages = set(verify_pages)
        self.verify_labels = dict(verify_labels or {})
        self.reads = 0
        self.button_provider = self._buttons

    def page_clicks(self) -> int:
        return self.page.ups - self.page_start_ups

    def _sync(self) -> None:
        if not self.auto_advance:
            return
        if self.page_clicks() < self.advance_after:
            return
        if self.page_index + 1 < len(self.boards):
            self.page_index += 1
            self.page_start_ups = self.page.ups

    def evaluate(self, script):
        self.reads += 1
        self._sync()
        # Copy so one read can never mutate the stored page.
        return json.loads(json.dumps(self.boards[self.page_index]))

    def _buttons(self, frame):
        if (
            self.page_index in self.verify_pages
            and self.page_clicks() >= self.advance_after
        ):
            label = self.verify_labels.get(self.page_index, "Verify")
            verify = button_item(label)
            # Distinct bbox (x 300..390) so a Verify click is distinguishable
            # from a Skip click (x 426..510, y 521..560).
            verify["bbox"] = {"x": 300.0, "y": 521.0, "width": 90.0, "height": 39.0}
            return [button_item("Skip", aria="Skip Challenge"), verify]
        return [
            button_item(
                "Skip",
                aria=(
                    f"Skip Challenge, page {self.page_index + 1} of "
                    f"{len(self.boards)}"
                ),
            )
        ]


def click_positions(page: FakePage) -> list[tuple[float, float]]:
    """Page-space coordinates of each mouse press (the preceding move)."""
    positions: list[tuple[float, float]] = []
    last_move: tuple[float, float] | None = None
    for event in page.events:
        if event[0] == "move":
            last_move = (event[1], event[2])
        elif event[0] == "down" and last_move is not None:
            positions.append(last_move)
    return positions


def in_skip_box(point: tuple[float, float]) -> bool:
    x, y = point
    return 426.0 <= x <= 510.0 and 521.0 <= y <= 560.0


# --- classification / plan -------------------------------------------------


def test_classify_odd_row_from_captured_board_fixture():
    if not ODD_ROW_BOARD_JSON.is_file():
        pytest.skip("odd-row board.json fixture is not present")
    board = json.loads(ODD_ROW_BOARD_JSON.read_text(encoding="utf8"))
    classification = classify_board(board)
    assert classification["family"] == FAMILY_ODD_ROW
    assert classification["supported"] is True
    assert classification["prompt"] == ODD_ROW_PROMPT
    assert (classification["page"], classification["pages"]) == (1, 2)
    assert "row" in classification["reason"]


def test_classify_odd_row_minimal_board_before_animal_fallback():
    board = {
        "prompt": ODD_ROW_PROMPT,
        "tasks": [],
        "reference": "",
        "canvas": {
            "rect": {"x": 10, "y": 10, "w": 500, "h": 470},
            "iw": 1000,
            "ih": 940,
        },
        "buttons": [{"text": "Skip", "aria": "Skip Challenge, page 1 of 2"}],
        "crumbs": 2,
    }
    classification = classify_board(board)
    assert classification["family"] == FAMILY_ODD_ROW
    assert classification["supported"] is True
    assert (classification["page"], classification["pages"]) == (1, 2)


def test_odd_row_classification_stays_fail_closed_off_family():
    # Same canvas with an animal prompt still falls through to animal_scene.
    assert classify_board(odd_row_board(prompt="Click the animal with paws"))["family"] == FAMILY_ANIMAL
    # Small canvas with the odd-row prompt is not classified as odd_row.
    tiny = odd_row_board()
    tiny["canvas"]["rect"] = {"x": 10, "y": 10, "w": 200, "h": 150}
    tiny["canvas"]["iw"] = 400
    tiny["canvas"]["ih"] = 300
    assert classify_board(tiny)["family"] == FAMILY_UNSUPPORTED


def test_build_plan_odd_row_shape_maps_points_and_never_skip():
    board = odd_row_board()
    classification = classify_board(board)
    box = {
        "rect": {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0},
        "iframe": IFRAME,
        "iw": 1000.0,
        "ih": 940.0,
    }
    plan = build_plan(
        board,
        classification,
        {"points": ODD_ROW_POINTS, "rows": [{"row": i} for i in range(4)], "detail": {}},
        canvas_box=box,
        submit=False,
    )
    assert plan["family"] == FAMILY_ODD_ROW
    assert plan["supported"] is True
    assert plan["solver"] == "odd_row"
    assert plan["pages"] == 2
    assert plan["submit"] is False
    assert plan["targets"] == ODD_ROW_POINTS
    assert len(plan["targets"]) == 1
    assert len(plan["actions"]) == 1
    assert all(action["kind"] == "canvas" for action in plan["actions"])
    assert [action["point"] for action in plan["actions"]] == ODD_ROW_POINTS
    # page = iframe(100,50) + canvas rect(10,10) + backing point scaled by 0.5
    assert plan["actions"][0]["page"] == [235.0, 120.0]

    expected = [label.lower() for label in plan["button"]["expected"]]
    assert plan["button"]["selector"] == PRIMARY_SELECTOR
    assert expected == ["verify", "next", "submit"]
    assert "skip" not in expected
    assert not any(action.get("kind") == "tile" for action in plan["actions"])
    notes = " ".join(plan["notes"]).lower()
    assert "2 pages" in notes
    assert "skip" in notes  # the plan states Skip is never clicked

    # No box yet (no rect) still yields the canvas target without page coords.
    bare = build_plan(board, classification, {"points": ODD_ROW_POINTS}, submit=False)
    assert len(bare["actions"]) == 1
    assert all("page" not in action for action in bare["actions"])


def test_board_advanced_detects_indicator_bitmap_and_ignores_button_morph():
    page1 = odd_row_board(page_of=1, pages=2)
    page2 = odd_row_board(page_of=2, pages=2)
    assert board_advanced(page1, page2) is True
    assert board_advanced(page1, json.loads(json.dumps(page1))) is False

    # A Verify button appearing on the same page is not a page advance.
    with_button = dict(page1, buttons=[{"text": "Verify", "aria": "Verify"}])
    assert board_advanced(page1, with_button) is False

    # Changed bitmap without a page indicator still counts as a new page.
    new_bitmap = odd_row_board(
        png="data:image/png;base64,b3RoZXI=", page_of=1, pages=2
    )
    assert board_advanced(page1, new_bitmap) is True

    # A board with no canvas never counts as advanced.
    assert board_advanced(page1, dict(page2, canvas=None)) is False


# --- analyzer bridge -------------------------------------------------------


def _inject_odd_row_module(monkeypatch, analyze_fn) -> None:
    module = types.ModuleType("steamgen.solvers.odd_row")
    module.analyze_odd_row = analyze_fn
    monkeypatch.setitem(sys.modules, "steamgen.solvers.odd_row", module)


def test_default_analyzers_registers_odd_row_board():
    assert DEFAULT_ANALYZERS[FAMILY_ODD_ROW] is analyze_odd_row_board


def test_analyze_odd_row_board_normalises_points_and_passes_debug_path(
    tmp_path, monkeypatch
):
    calls: list[dict] = []
    rows = [{"row": index, "odd_index": index % 4} for index in range(4)]
    raw = {
        "points": [
            [250.5, 120.25],
            ["750", "350"],
            [None, 1],
            [4],
            [250, 600, 99],
            ("750", 820),
        ],
        "rows": rows,
        "detail": {"grid": [4, 4]},
    }

    def fake_analyze(image_bgr, prompt, debug_path=None):
        calls.append({"image": image_bgr, "prompt": prompt, "debug_path": debug_path})
        return raw

    _inject_odd_row_module(monkeypatch, fake_analyze)
    sentinel = object()
    monkeypatch.setattr(riot_solvers, "decode_data_uri", lambda data_url: sentinel)
    board = odd_row_board()
    board["canvas"]["png"] = "data:image/png;base64,AAAA"

    result = analyze_odd_row_board(board, tmp_path)

    assert result["family"] == FAMILY_ODD_ROW
    assert result["points"] == [
        [250.5, 120.25],
        [750.0, 350.0],
        [250.0, 600.0],
        [750.0, 820.0],
    ]
    assert result["rows"] == rows
    assert result["detail"] == raw
    assert calls == [
        {
            "image": sentinel,
            "prompt": ODD_ROW_PROMPT,
            "debug_path": str(tmp_path / "odd_row_debug.png"),
        }
    ]

    # Without an output directory no debug_path keyword is sent.
    again = analyze_odd_row_board(board)
    assert again["points"] == result["points"]
    assert calls[-1]["debug_path"] is None


def test_analyze_odd_row_board_failure_modes_are_solver_unavailable(monkeypatch):
    board = odd_row_board()
    monkeypatch.setattr(riot_solvers, "decode_data_uri", lambda data_url: object())

    # Missing solver module.
    monkeypatch.setitem(sys.modules, "steamgen.solvers.odd_row", None)
    with pytest.raises(SolverUnavailable, match="odd_row solver unavailable"):
        analyze_odd_row_board(board)

    # Solver crash is wrapped as SolverUnavailable.
    def crashing(image_bgr, prompt, debug_path=None):
        raise RuntimeError("boom")

    _inject_odd_row_module(monkeypatch, crashing)
    with pytest.raises(SolverUnavailable, match="odd_row analyze failed"):
        analyze_odd_row_board(board)

    # The solver's own SolverUnavailable (e.g. unknown prompt) passes through.
    def refusing(image_bgr, prompt, debug_path=None):
        raise SolverUnavailable("odd_row: prompt not recognised")

    _inject_odd_row_module(monkeypatch, refusing)
    with pytest.raises(SolverUnavailable, match="prompt not recognised"):
        analyze_odd_row_board(board)

    # Non-dict result is rejected cleanly.
    _inject_odd_row_module(monkeypatch, lambda image, prompt, debug_path=None: None)
    with pytest.raises(SolverUnavailable, match="returned no result"):
        analyze_odd_row_board(board)

    # Missing canvas snapshot.
    _inject_odd_row_module(
        monkeypatch,
        lambda image, prompt, debug_path=None: {"points": [[1, 2]], "rows": []},
    )
    monkeypatch.setattr(riot_solvers, "decode_data_uri", lambda data_url: None)
    with pytest.raises(SolverUnavailable, match="canvas snapshot missing"):
        analyze_odd_row_board(board)


# --- capture-only / submit runner -----------------------------------------


def test_odd_row_capture_only_plans_without_clicks_or_advance(tmp_path):
    page = FakePage()
    frame = FakeFrame(page, odd_row_board(), button_provider=skip_only)
    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=False,
        analyzers={FAMILY_ODD_ROW: odd_row_analyzer},
    )

    assert result["exit_code"] == EXIT_OK
    assert result["family"] == FAMILY_ODD_ROW
    assert result["solver"] == "odd_row"
    assert result["clicks"] == []
    assert result["pages"] == []
    assert result["targets"] == ODD_ROW_POINTS
    assert not page.mouse_downs()
    assert frame.button_scans == 0

    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["family"] == FAMILY_ODD_ROW
    assert plan["solver"] == "odd_row"
    assert plan["pages"] == 2
    assert plan["submit"] is False
    assert len(plan["targets"]) == 1
    assert len(plan["actions"]) == 1
    assert all(action["kind"] == "canvas" for action in plan["actions"])
    assert all("page" in action for action in plan["actions"])
    assert "skip" not in json.dumps(plan["button"]).lower()
    assert any("2 pages" in note for note in plan["notes"])
    assert (tmp_path / "analysis.json").is_file()
    assert (tmp_path / "page.png").is_file()
    assert (tmp_path / "frame.png").is_file()
    assert (tmp_path / "canvas.png").read_bytes() == b"page1"
    assert "data:image" not in (tmp_path / "board.json").read_text(encoding="utf8")


def test_odd_row_submit_solves_two_pages_auto_advance_then_verify(tmp_path):
    page = FakePage(token_after=3)  # 1 odd click + 1 odd click + one Verify
    boards = [
        odd_row_board(png="data:image/png;base64,cGFnZTE=", page_of=1, pages=2),
        odd_row_board(png="data:image/png;base64,cGFnZTI=", page_of=2, pages=2),
    ]
    frame = OddRowFrame(page, boards, verify_pages={1})
    analysed: list[str] = []

    def analyzer(board, out_dir):
        analysed.append(board["canvas"]["png"])
        points = ODD_ROW_POINTS if len(analysed) == 1 else ODD_ROW_POINTS_PAGE2
        return {
            "family": FAMILY_ODD_ROW,
            "points": points,
            "rows": [],
            "detail": {"points": points},
        }

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ODD_ROW: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_OK
    assert result["passed"] is True
    assert result["token"] is True
    assert result["error"] is None
    assert len(analysed) == 2
    assert analysed[0] != analysed[1]
    assert len(result["clicks"]) == 2
    assert all(click["kind"] == "canvas" for click in result["clicks"])
    assert len(result["pages"]) == 2

    page1, page2 = result["pages"]
    assert page1["page"] == 1
    assert page1["button"] is None  # page 1 had no Verify/Next button
    assert page1["button_click"] is None
    assert page1["advanced"] is True
    assert len(page1["clicks"]) == 1
    assert page1["points"] == ODD_ROW_POINTS
    assert page2["page"] == 2
    assert page2["button"] == "Verify"
    assert page2["button_click"] is not None
    assert page2["advanced"] is False
    assert [click["point"] for click in page2["clicks"]] == ODD_ROW_POINTS_PAGE2

    # Exactly 3 mouse presses: 1 + 1 canvas clicks and one Verify.  Skip was
    # never clicked, and page 2's fresh canvas was saved.
    positions = click_positions(page)
    assert len(positions) == 3
    assert len(page.mouse_downs()) == 3
    assert not any(in_skip_box(point) for point in positions)
    verify_click = page2["button_click"]
    assert 300.0 <= verify_click["x"] <= 390.0
    assert 521.0 <= verify_click["y"] <= 560.0
    assert (tmp_path / "canvas.png").read_bytes() == b"page2"
    assert (tmp_path / "board_page2.json").is_file()
    assert (tmp_path / "analysis_page2.json").is_file()
    assert (tmp_path / "plan_page2.json").is_file()
    # The page-1 plan is still the top-level plan and is never a Skip plan.
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf8"))
    assert plan["family"] == FAMILY_ODD_ROW
    assert plan["solver"] == "odd_row"


def test_odd_row_submit_presses_one_primary_next_then_solves_page2(tmp_path):
    page = FakePage(token_after=4)  # 1 odd click + Next + 1 odd click + Verify
    boards = [
        odd_row_board(png="data:image/png;base64,cGFnZTE=", page_of=1, pages=2),
        odd_row_board(png="data:image/png;base64,cGFnZTI=", page_of=2, pages=2),
    ]
    frame = OddRowFrame(
        page,
        boards,
        verify_pages={0, 1},
        verify_labels={0: "Next", 1: "Verify"},
    )
    analysed: list[str] = []

    def analyzer(board, out_dir):
        analysed.append(board["canvas"]["png"])
        points = ODD_ROW_POINTS if len(analysed) == 1 else ODD_ROW_POINTS_PAGE2
        return {"family": FAMILY_ODD_ROW, "points": points, "rows": [], "detail": {}}

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ODD_ROW: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_OK
    assert result["passed"] is True
    assert [entry["button"] for entry in result["pages"]] == ["Next", "Verify"]
    assert result["pages"][0]["advanced"] is True
    assert result["pages"][1]["advanced"] is False
    # 1 + Next + 1 + Verify = 4 presses; nothing else, never Skip.
    positions = click_positions(page)
    assert len(positions) == 4
    assert not any(in_skip_box(point) for point in positions)
    assert len(result["clicks"]) == 2


def test_odd_row_fail_closed_when_board_does_not_advance(tmp_path):
    page = FakePage()
    frame = OddRowFrame(
        page,
        [odd_row_board(page_of=1, pages=2)],
        auto_advance=False,
    )
    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ODD_ROW: odd_row_analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_ERROR
    assert result["passed"] is False
    assert result["error"] is not None
    assert "did not advance" in result["error"]
    assert "Skip" in result["error"]
    # Only the single planned canvas click happened: no extra clicks, no button.
    assert len(result["clicks"]) == 1
    assert all(click["kind"] == "canvas" for click in result["clicks"])
    assert len(page.mouse_downs()) == 1
    assert not any(in_skip_box(point) for point in click_positions(page))
    assert len(result["pages"]) == 1
    assert result["pages"][0]["button"] is None
    assert result["pages"][0]["advanced"] is False
    assert (tmp_path / "plan.json").is_file()


def test_odd_row_fail_closed_when_next_page_is_another_family(tmp_path):
    page = FakePage()
    boards = [
        odd_row_board(png="data:image/png;base64,cGFnZTE=", page_of=1, pages=2),
        animal_board(png="data:image/png;base64,cGFnZTI=", page_of=2, pages=2),
    ]
    frame = OddRowFrame(page, boards)
    analysed: list[str] = []

    def analyzer(board, out_dir):
        analysed.append(board["prompt"])
        return odd_row_analyzer(board, out_dir)

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ODD_ROW: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_ERROR
    assert result["error"] is not None
    assert "animal_scene" in result["error"]
    # Page 1's single canvas click only; page 2 was classified differently and
    # never solved or clicked.
    assert analysed == [ODD_ROW_PROMPT]
    assert len(result["clicks"]) == 1
    assert len(page.mouse_downs()) == 1
    assert len(result["pages"]) == 1
    assert result["pages"][0]["advanced"] is True


def test_odd_row_fail_closed_when_page2_has_no_targets(tmp_path):
    page = FakePage()
    boards = [
        odd_row_board(png="data:image/png;base64,cGFnZTE=", page_of=1, pages=2),
        odd_row_board(png="data:image/png;base64,cGFnZTI=", page_of=2, pages=2),
    ]
    frame = OddRowFrame(page, boards)
    calls: list[str] = []

    def analyzer(board, out_dir):
        calls.append(board["canvas"]["png"])
        if len(calls) == 1:
            return odd_row_analyzer(board, out_dir)
        return {"family": FAMILY_ODD_ROW, "points": [], "rows": [], "detail": {}}

    result = run_challenge(
        page,
        frame,
        tmp_path,
        submit=True,
        analyzers={FAMILY_ODD_ROW: analyzer},
        max_pages=2,
    )

    assert result["exit_code"] == EXIT_NO_TARGETS
    assert result["error"] is not None
    assert "no targets" in result["error"]
    # Page 1 still ran; page 2 returned nothing so no page-2 clicks happened.
    assert len(calls) == 2
    assert len(result["clicks"]) == 1
    assert len(page.mouse_downs()) == 1


# ---------------------------------------------------------------------------
# Web SSO flow, PKCE, persistent profile, login outcomes
# ---------------------------------------------------------------------------


def test_make_pkce_generates_matching_s256_pair():
    import base64
    import hashlib

    verifier, challenge = make_pkce()
    assert 43 <= len(verifier) <= 128
    expected = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert challenge == expected
    assert make_pkce() != (verifier, challenge)


def test_login_url_uses_web_sso_authorize_with_dynamic_pkce():
    from urllib.parse import parse_qs, urlparse

    state = make_auth_state()
    url = login_url(state)
    parsed = urlparse(url)
    assert parsed.scheme == "https"
    assert parsed.netloc == "auth.riotgames.com"
    assert parsed.path == "/authorize"
    query = parse_qs(parsed.query)
    assert query["client_id"] == [WEB_CLIENT_ID]
    assert query["code_challenge"] == [state["code_challenge"]]
    assert query["code_challenge_method"] == ["S256"]
    assert query["redirect_uri"] == [WEB_REDIRECT_URI]
    assert query["response_type"] == ["code"]
    assert query["scope"] == ["openid account email offline_access"]
    assert query["state"] == [state["state"]]
    # The old hand-built authenticate.riotgames.com URL carried platform /
    # security_profile and made Riot render "Oops! Something went wrong".
    assert "platform=" not in url
    assert "security_profile" not in url
    assert "riot-client" not in url
    assert "oSeJcRP9spwa2DObSWCdurKSle1hdv1IsYBbtC8AC64" not in url
    assert "+" not in url
    # a second build generates a different challenge
    other = make_auth_state()
    other_url = login_url(other)
    assert other_url != url
    assert other["code_challenge"] != state["code_challenge"]


class LoginPage:
    def __init__(self):
        self.url = ""
        self.actions: list[tuple] = []

    def goto(self, url, **kwargs):
        self.url = url
        self.actions.append(("goto", url))

    def wait_for_selector(self, selector, **kwargs):
        pass

    def wait_for_timeout(self, ms):
        pass

    def fill(self, selector, value):
        self.actions.append(("fill", selector, value))

    def click(self, selector, **kwargs):
        self.actions.append(("click", selector))

    def locator(self, selector):
        class Loc:
            def count(self):
                return 0

        return Loc()


def test_sign_in_stores_pkce_state_and_submits_once():
    state: dict = {}
    page = LoginPage()
    sign_in(page, "dummy-user", "dummy-pass", wait_ms=0, auth_state=state)
    assert state["code_verifier"]
    assert state["code_challenge"]
    assert "code_challenge=" in page.url
    assert "client_id=prod-xsso-riotgames" in page.url
    fills = [a for a in page.actions if a[0] == "fill"]
    clicks = [a for a in page.actions if a[0] == "click"]
    assert fills == [
        ("fill", 'input[data-testid="input-username"]', "dummy-user"),
        ("fill", 'input[data-testid="input-password"]', "dummy-pass"),
    ]
    assert clicks == [("click", 'button[data-testid="btn-signin-submit"]')]


def test_sign_in_refuses_oops_page_without_submitting():
    import pytest

    class OopsPage(LoginPage):
        def wait_for_selector(self, selector, **kwargs):
            raise TimeoutError("no form")

        def inner_text(self, selector):
            return "Oops! Something went wrong Sorry, we're having some trouble right now."

    page = OopsPage()
    with pytest.raises(RuntimeError, match="Oops! Something went wrong"):
        sign_in(page, "dummy-user", "dummy-pass", wait_ms=0)
    assert [a for a in page.actions if a[0] in ("fill", "click")] == []


class FakeBrowser:
    def __init__(self, log):
        self.log = log

    def new_context(self, **kwargs):
        self.log.append(("new_context", kwargs))
        return FakeContext()


class FakeContext:
    pages: list = []


class FakePlaywright:
    def __init__(self):
        self.calls: list[tuple] = []

    @property
    def chromium(self):
        return self

    def launch(self, **kwargs):
        self.calls.append(("launch", kwargs))
        return FakeBrowser(self.calls)

    def launch_persistent_context(self, **kwargs):
        self.calls.append(("persistent", kwargs))
        return FakeContext()


def test_launch_persistent_context_uses_dedicated_profile(tmp_path):
    profile = tmp_path / "riot-profile"
    pw = FakePlaywright()
    ctx = launch_persistent_context(pw, headed=True, profile_dir=profile)
    assert isinstance(ctx, FakeContext)
    kind, kwargs = pw.calls[0]
    assert kind == "persistent"
    assert kwargs["user_data_dir"] == str(profile)
    assert profile.is_dir()
    assert kwargs["headless"] is False
    assert "Chrome/" in kwargs["user_agent"]
    assert "HeadlessChrome" not in kwargs["user_agent"]
    assert "--enable-automation" in kwargs["ignore_default_args"]


def test_open_browser_session_fresh_vs_persistent(tmp_path):
    pw = FakePlaywright()
    browser, context = open_browser_session(
        pw, headed=False, profile_dir=tmp_path / "p", fresh_profile=True
    )
    assert isinstance(browser, FakeBrowser)
    assert isinstance(context, FakeContext)
    assert [c[0] for c in pw.calls] == ["launch", "new_context"]
    pw2 = FakePlaywright()
    browser2, context2 = open_browser_session(
        pw2, headed=False, profile_dir=tmp_path / "p2", fresh_profile=False
    )
    assert browser2 is None
    assert isinstance(context2, FakeContext)
    assert pw2.calls[0][0] == "persistent"


def test_login_endpoint_and_callback_matching():
    assert is_login_endpoint("https://authenticate.riotgames.com/api/v1/login")
    assert not is_login_endpoint("https://auth.riotgames.com/api/v1/login-token")
    assert not is_login_endpoint("https://evil.example/api/v1/login")
    assert is_callback_url("https://xsso.riotgames.com/redirect?code=abc&state=xyz")
    assert not is_callback_url("https://xsso.riotgames.com/redirect?state=xyz")
    assert not is_callback_url("https://evil.example/redirect?code=abc")


def test_response_recorder_flags_multifactor_without_leaking_email():
    events: list[dict] = []
    state: dict = {}
    recorder = make_response_recorder(events, login_state=state)
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="PUT",
            data={
                "type": "multifactor",
                "multifactor": {
                    "method": "email",
                    "email": "gro**@****.com",
                    "mode": "auth",
                },
            },
        )
    )
    assert events[0]["verification_required"] is True
    assert events[0]["verification_method"] == "email"
    assert state == {}
    assert "gro**" not in json.dumps(events)


def test_response_recorder_saves_callback_uri_only_in_memory():
    events: list[dict] = []
    state: dict = {}
    recorder = make_response_recorder(events, login_state=state)
    callback = "https://xsso.riotgames.com/redirect?code=SECRET-CODE&state=st1"
    recorder(
        FakeResponse(
            "https://authenticate.riotgames.com/api/v1/login",
            status=200,
            method="PUT",
            data={"type": "response", "response": {"parameters": {"uri": callback}}},
        )
    )
    assert events[0]["has_success"] is True
    assert state["callback_uri"] == callback
    assert "SECRET-CODE" not in json.dumps(events)


def test_wait_login_result_detects_verification_page():
    class P:
        url = "https://authenticate.riotgames.com/"

        def wait_for_timeout(self, ms):
            pass

        def inner_text(self, selector):
            return "Verification Required\nEnter the code we've emailed to gro**@****.com"

    result = wait_login_result(P(), [], timeout=1.0)
    assert result["posted"] is False
    assert result["verification_required"] is True


def test_wait_login_result_reports_auth_failure_error():
    class P:
        url = "https://authenticate.riotgames.com/"

        def wait_for_timeout(self, ms):
            pass

        def inner_text(self, selector):
            return "Sign in"

    events = [
        {
            "path": "/api/v1/login",
            "status": 200,
            "method": "PUT",
            "has_success": False,
            "type": "auth",
            "error": {"type": "auth", "error": "auth_failure"},
        }
    ]
    result = wait_login_result(P(), events, timeout=1.0)
    assert result["posted"] is True
    assert result["has_success"] is False
    assert result["error"] == {"type": "auth", "error": "auth_failure"}


def test_wait_for_pass_fails_when_iframe_closes_without_token():
    class P:
        def evaluate(self, script):
            return 0

        def wait_for_timeout(self, ms):
            pass

        @property
        def frames(self):
            return []

    res = wait_for_pass(P(), timeout=0.5, poll_ms=10)
    assert res["passed"] is False
    assert res["token"] is False


class OutcomePage:
    def __init__(self, text=""):
        self.text = text
        self.url = "https://authenticate.riotgames.com/"

    def screenshot(self, path=None):
        Path(path).write_bytes(b"png")

    def inner_text(self, selector):
        return self.text

    def wait_for_timeout(self, ms):
        pass


class OutcomeRequest:
    def __init__(self, *, should_fail=False):
        self.called = False
        self.should_fail = should_fail

    def post(self, url, **kwargs):
        self.called = True
        if self.should_fail:
            raise AssertionError("identity lookup must not run")
        if url == LOGIN_TOKEN_URL:
            return FakeApiResponse(200, {"ok": True})
        if url == AUTHORIZATION_URL:
            uri = "http://localhost/redirect#access_token=SECRET-ACCESS"
            return FakeApiResponse(
                200, {"type": "response", "response": {"parameters": {"uri": uri}}}
            )
        if url == USERINFO_URL:
            return FakeApiResponse(
                200, {"acct": {"game_name": "HiddenFox", "tag_line": "NA1"}}
            )
        raise AssertionError(f"unexpected url {url}")


class OutcomeContext:
    def __init__(self, request):
        self.request = request


def test_handle_login_result_auth_failure_sets_nonzero_exit(tmp_path):
    summary = {"exit_code": EXIT_OK, "error": None}
    request = OutcomeRequest(should_fail=True)
    login = {
        "posted": True,
        "status": 200,
        "method": "PUT",
        "has_success": False,
        "verification_required": False,
        "error": {"type": "auth", "error": "auth_failure"},
    }
    events = [
        {
            "path": "/api/v1/login",
            "status": 200,
            "method": "PUT",
            "has_success": False,
            "type": "auth",
            "error": {"type": "auth", "error": "auth_failure"},
        }
    ]
    code = handle_login_result(
        OutcomePage(),
        OutcomeContext(request),
        tmp_path,
        summary,
        events,
        [],
        {},
        login,
        verification_wait=0.0,
    )
    assert code == EXIT_LOGIN_FAILED
    assert summary["exit_code"] == EXIT_LOGIN_FAILED
    assert request.called is False
    assert (tmp_path / "login_events.json").is_file()


def test_handle_login_result_verification_required_takes_priority(tmp_path):
    summary = {"exit_code": EXIT_OK, "error": None}
    request = OutcomeRequest(should_fail=True)
    login = {
        "posted": True,
        "status": 200,
        "method": "PUT",
        "has_success": True,
        "verification_required": True,
    }
    code = handle_login_result(
        OutcomePage(),
        OutcomeContext(request),
        tmp_path,
        summary,
        [],
        [],
        {},
        login,
        verification_wait=0.0,
    )
    assert code == EXIT_VERIFICATION_REQUIRED
    assert summary["exit_code"] == EXIT_VERIFICATION_REQUIRED
    assert summary["error"] == "email verification required"
    assert request.called is False
    assert "display_name" not in summary


def test_handle_login_result_detects_verification_text_after_login(tmp_path):
    summary = {"exit_code": EXIT_OK, "error": None}
    request = OutcomeRequest(should_fail=True)
    login = {"posted": True, "has_success": True, "verification_required": False}
    page = OutcomePage(
        "Verification Required\nEnter the code we've emailed to gro**@****.com"
    )
    code = handle_login_result(
        page,
        OutcomeContext(request),
        tmp_path,
        summary,
        [],
        [],
        {},
        login,
        verification_wait=0.2,
    )
    assert code == EXIT_VERIFICATION_REQUIRED
    assert request.called is False


def test_handle_login_result_success_resolves_display_name(tmp_path):
    summary = {"exit_code": EXIT_ERROR, "error": None}
    request = OutcomeRequest()
    login = {"posted": True, "has_success": True, "verification_required": False}
    code = handle_login_result(
        OutcomePage(),
        OutcomeContext(request),
        tmp_path,
        summary,
        [],
        [],
        {"login_token": "ONE-TIME"},
        login,
        verification_wait=0.0,
    )
    assert code == EXIT_OK
    assert summary["exit_code"] == EXIT_OK
    assert summary["display_name"] == "HiddenFox#NA1"
    assert request.called is True
    dumped = json.dumps(summary)
    assert "ONE-TIME" not in dumped
    assert "SECRET-ACCESS" not in dumped


class FormTokenClient:
    def __init__(self):
        self.calls: list[dict] = []

    def post(self, url, *, data=None, form=None, headers=None, timeout=None):
        self.calls.append({"url": url, "data": data, "form": form, "headers": headers or {}})
        if url == TOKEN_URL:
            return FakeApiResponse(200, {"access_token": "SECRET-ACCESS"})
        if url == USERINFO_URL:
            return FakeApiResponse(
                200, {"acct": {"game_name": "HiddenFox", "tag_line": "NA1"}}
            )
        raise AssertionError(f"unexpected url {url}")


def test_fetch_display_name_exchanges_callback_code_with_pkce_verifier():
    state = make_auth_state()
    state["callback_uri"] = (
        "https://xsso.riotgames.com/redirect?code=SECRET-CODE&state="
        f"{state['state']}"
    )
    client = FormTokenClient()
    identity = fetch_display_name(client, state)
    assert identity["ok"] is True
    assert identity["display_name"] == "HiddenFox#NA1"
    assert state["callback_uri"] is None
    assert [c["url"] for c in client.calls] == [TOKEN_URL, USERINFO_URL]
    token_call = client.calls[0]
    assert token_call["form"]["grant_type"] == "authorization_code"
    assert token_call["form"]["code"] == "SECRET-CODE"
    assert token_call["form"]["code_verifier"] == state["code_verifier"]
    assert token_call["form"]["redirect_uri"] == WEB_REDIRECT_URI
    assert token_call["form"]["client_id"] == WEB_CLIENT_ID
    assert client.calls[1]["headers"]["Authorization"] == "Bearer SECRET-ACCESS"
    dumped = json.dumps(identity)
    assert "SECRET-CODE" not in dumped
    assert "SECRET-ACCESS" not in dumped
    assert state["code_verifier"] not in dumped


def test_fetch_display_name_rejects_callback_with_wrong_state():
    state = make_auth_state()
    state["callback_uri"] = (
        "https://xsso.riotgames.com/redirect?code=SECRET-CODE&state=wrong-state"
    )

    class NoTokenClient:
        def __init__(self):
            self.urls: list[str] = []

        def post(self, url, **kwargs):
            self.urls.append(url)
            if url == TOKEN_URL:
                raise AssertionError("wrong-state callback must not be exchanged")
            if url == AUTHORIZATION_URL:
                return FakeApiResponse(200, {"type": "auth"})
            raise AssertionError(f"unexpected url {url}")

    client = NoTokenClient()
    identity = fetch_display_name(client, state)
    assert identity["ok"] is False
    assert client.urls == [AUTHORIZATION_URL]
    assert state["callback_uri"] == (
        "https://xsso.riotgames.com/redirect?code=SECRET-CODE&state=wrong-state"
    )


def test_fetch_display_name_login_token_uses_pkce_verifier():
    state = make_auth_state()
    state["login_token"] = "ONE-TIME"
    client = FakeRequestClient()
    identity = fetch_display_name(client, state)
    assert identity["ok"] is True
    assert client.calls[0]["url"] == LOGIN_TOKEN_URL
    assert client.calls[0]["data"]["code_verifier"] == state["code_verifier"]
    assert state["login_token"] is None


class FakeNativeChrome:
    """Scripted stand-in for the plain-Chrome OS-input driver."""

    plan: dict = {}
    last = None

    def __init__(self):
        self.pid = 4321
        self.events: list[tuple] = []
        self.clicks: list[tuple] = []
        self.typed: list[str] = []
        self.closed = False
        self.launch_args = None

    @classmethod
    def launch(
        cls,
        profile_dir,
        url,
        out_dir,
        *,
        chrome_path,
        window_timeout,
        background=False,
    ):
        inst = cls()
        inst.background = bool(background)
        inst.launch_args = (
            profile_dir,
            url,
            out_dir,
            chrome_path,
            window_timeout,
            background,
        )
        cls.last = inst
        return inst

    def _plan(self):
        return type(self).plan

    def wait_for_title(self, prefix, *, timeout=30.0):
        self.events.append(("wait", prefix))
        return self._plan().get("titles", {}).get(prefix, True)

    def wait_for_any_title(self, prefixes, *, timeout=30.0, poll=0.25):
        self.events.append(("wait_any", tuple(prefixes)))
        return self._plan().get("outcome")

    def wait_for_login_outcome(
        self, prefixes, *, timeout=30.0, poll=0.1, uia_poll=0.25
    ):
        self.events.append(("wait_outcome", tuple(prefixes)))
        if self._plan().get("bad_credentials"):
            return None, "bad_credentials"
        if self._plan().get("captcha_challenge"):
            return None, "captcha_challenge"
        return self._plan().get("outcome"), None

    def captcha_challenge_prompt(self):
        if self._plan().get("captcha_challenge"):
            return self._plan().get(
                "captcha_prompt",
                "click the object that does not fit the row pattern",
            )
        return None

    def save_challenge_image(self, path):
        self.events.append(("save_challenge", str(path)))
        return self._plan().get("save_challenge", True)

    def warm_uia(self):
        self.events.append(("warm_uia",))

    def wait_for_signin_button(self, *, timeout=25.0, poll=0.25):
        self.events.append(("wait_signin_button",))
        return self._plan().get("signin_button", True)

    def has_homepage_signin(self):
        self.events.append(("has_homepage_signin",))
        return self._plan().get("signin_button", True)

    def focus(self):
        self.events.append(("focus",))
        return self._plan().get("focus", True)

    def click_ref(self, ix, iy):
        self.events.append(("click", ix, iy))
        self.clicks.append((ix, iy))
        if self._plan().get("fail_click_at") == len(self.clicks) - 1:
            return False
        return True

    def click_home_signin(self, *, timeout=10.0):
        from steamgen.riot.native_chrome import COORD_SIGNIN

        return self.click_ref(*COORD_SIGNIN)

    def click_field(self, label, *, timeout=5.0):
        from steamgen.riot.native_chrome import COORD_PASSWORD, COORD_USERNAME

        coord = COORD_PASSWORD if label == "password" else COORD_USERNAME
        return self.click_ref(*coord)

    def click_remember(self, *, timeout=5.0):
        from steamgen.riot.native_chrome import COORD_REMEMBER

        return self.click_ref(*COORD_REMEMBER)

    def click_submit(self, *, timeout=5.0):
        from steamgen.riot.native_chrome import COORD_SUBMIT

        return self.click_ref(*COORD_SUBMIT)

    def type_text(self, text):
        self.events.append(("type", text))
        self.typed.append(text)
        return self._plan().get("type_ok", True)

    def fill_text_field(self, label, text):
        self.events.append(("fill", label))
        plan = self._plan()
        if plan.get("fill_unavailable"):
            return None
        if plan.get("fill_ok") is False:
            return False
        self.typed.append(text)
        return True

    def snapshot(self, name, *, redact=()):
        self.events.append(("snapshot", name, tuple(redact)))
        return None

    def has_auth_session(self):
        self.events.append(("has_auth_session",))
        # Before any click this models a pre-existing profile session; after
        # the form interaction it models the cookies stored post-login.
        if not self.clicks:
            return bool(self._plan().get("existing_session", False))
        return self._plan().get("auth_session", True)

    def wait_for_auth_session(self, *, timeout=3.0, poll=0.15):
        self.events.append(("wait_auth_session",))
        return self._plan().get("auth_session", True)

    def close(self):
        self.events.append(("close",))
        self.closed = True


def _run_native(tmp_path, monkeypatch, plan, extra_args=()):
    import steamgen.riot.runner as rr

    FakeNativeChrome.plan = plan
    FakeNativeChrome.last = None
    monkeypatch.setattr(rr, "NativeChrome", FakeNativeChrome)
    monkeypatch.setattr(rr, "resolve_chrome_path", lambda **kwargs: rr.CHROME)
    monkeypatch.setattr(rr, "configure_profile", lambda profile_dir: None)
    monkeypatch.setenv("RIOT_USER", "dummy-user")
    monkeypatch.setenv("RIOT_PASS", "dummy-pass-123")
    out = tmp_path / "out"
    profile = tmp_path / "native-profile"
    args = rr.parse_args(
        [
            "--native",
            "--out",
            str(out),
            "--profile-dir",
            str(profile),
            *extra_args,
        ]
    )
    code, summary = rr.run_session(args)
    return rr, code, summary, out, profile, FakeNativeChrome.last


def test_native_session_signs_in_via_main_site_without_otp(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import (
        COORD_PASSWORD,
        COORD_REMEMBER,
        COORD_SIGNIN,
        COORD_SUBMIT,
        COORD_USERNAME,
        RIOT_HOME_TITLE,
    )

    rr, code, summary, out, profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": RIOT_HOME_TITLE,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_OK == 0
    assert chrome is not None
    prof, url, outdir, chrome_path, _, background = chrome.launch_args
    assert prof == profile
    assert url == rr.NATIVE_HOME_URL == "https://www.riotgames.com/en"
    assert outdir == out
    assert chrome_path == rr.CHROME
    assert background is False
    assert chrome.typed == ["dummy-user", "dummy-pass-123"]
    assert chrome.clicks == [
        COORD_SIGNIN,
        COORD_USERNAME,
        COORD_PASSWORD,
        COORD_REMEMBER,
        COORD_SUBMIT,
    ]
    assert chrome.clicks.count(COORD_SUBMIT) == 1
    actions = [
        e[0]
        for e in chrome.events
        if e[0] in ("focus", "snapshot", "click", "fill")
    ]
    assert actions == [
        "focus",
        "snapshot",
        "click",
        "focus",
        "snapshot",
        "click",
        "fill",
        "click",
        "fill",
        "click",
        "snapshot",
        "click",
        "snapshot",
    ]
    names = [e[1] for e in chrome.events if e[0] == "snapshot"]
    assert names == [
        "native_home.png",
        "native_ready.png",
        "native_filled.png",
        "native_logged_in.png",
    ]
    snapshots = [e for e in chrome.events if e[0] == "snapshot"]
    assert snapshots[0][2] == ()  # public homepage, no credentials yet
    for evt in snapshots[1:]:
        assert len(evt[2]) == 2  # form + password popup redacted
    # Successful main-site login closes the window (cookies persist on disk).
    assert chrome.closed is True
    assert summary["engine"] == "native"
    assert summary["login"]["posted"] is True
    assert summary["login"]["has_success"] is True
    assert summary["login"]["verification_required"] is False
    assert summary["login"]["flow"] == "riotgames.com"
    assert summary["error"] is None
    assert summary["exit_code"] == EXIT_OK
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["login"]["has_success"] is True
    assert json.loads((out / "login_events.json").read_text(encoding="utf-8")) == []
    assert json.loads((out / "login_request.json").read_text(encoding="utf-8")) == []
    for path in out.rglob("*"):
        if path.is_file():
            blob = path.read_bytes()
            assert b"dummy-pass-123" not in blob
            assert b"dummy-user" not in blob


def test_native_falls_back_to_typing_when_uia_unavailable(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": RIOT_HOME_TITLE,
            "fill_unavailable": True,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_OK
    assert chrome.typed == ["dummy-user", "dummy-pass-123"]
    assert [e[0] for e in chrome.events if e[0] in ("fill", "type")] == [
        "fill",
        "type",
        "fill",
        "type",
    ]
    assert summary["login"]["has_success"] is True


def test_native_aborts_before_submit_when_field_fill_fails(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import COORD_SUBMIT, RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": RIOT_HOME_TITLE,
            "fill_ok": False,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_ERROR
    assert COORD_SUBMIT not in chrome.clicks
    assert chrome.closed is True
    assert "could not fill" in summary["error"]


def test_native_background_session_passes_flag_and_never_leaves_window_open(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": RIOT_HOME_TITLE,
        },
        ("--submit", "--background", "--timeout", "1"),
    )
    assert code == EXIT_OK
    assert chrome.launch_args[-1] is True
    assert summary["background"] is True
    assert chrome.closed is True
    assert chrome.typed == ["dummy-user", "dummy-pass-123"]
    assert summary["login"]["has_success"] is True


def test_native_background_verification_gate_closes_instead_of_leaving_window(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE, VERIFICATION_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": VERIFICATION_TITLE,
        },
        ("--submit", "--background", "--timeout", "1"),
    )
    assert code == EXIT_VERIFICATION_REQUIRED == 8
    assert summary["background"] is True
    assert summary["login"]["verification_required"] is True
    assert chrome.closed is True


def test_native_verification_gate_leaves_window_open(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE, VERIFICATION_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": VERIFICATION_TITLE,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_VERIFICATION_REQUIRED == 8
    assert chrome.closed is False
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_home.png",
        "native_ready.png",
        "native_filled.png",
        "native_verification.png",
    ]
    assert summary["login"]["posted"] is True
    assert summary["login"]["verification_required"] is True
    assert summary["error"] == "email verification required"
    assert summary["exit_code"] == EXIT_VERIFICATION_REQUIRED
    assert summary["pid"] == 4321


def test_native_capture_only_loads_home_without_typing_or_clicking(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {"titles": {RIOT_HOME_TITLE: True}, "signin_button": True},
    )
    assert code == EXIT_OK
    assert chrome.typed == []
    assert chrome.clicks == []
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == ["native_home.png"]
    assert chrome.closed is True
    assert summary["login"]["posted"] is False
    assert summary["error"] is None


def test_native_focus_failure_refuses_to_type_or_submit(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {"titles": {RIOT_HOME_TITLE: True}, "focus": False},
        ("--submit",),
    )
    assert code == EXIT_ERROR
    assert chrome.typed == []
    assert chrome.clicks == []
    assert not any(e[0] == "wait_signin_button" for e in chrome.events)
    assert chrome.closed is True
    assert "focus" in summary["error"]


def test_native_refuses_when_homepage_does_not_load(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {"titles": {RIOT_HOME_TITLE: False}},
        ("--submit",),
    )
    assert code == EXIT_ERROR
    assert chrome.typed == []
    assert chrome.clicks == []
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_loaded.png"
    ]
    assert chrome.closed is True
    assert "homepage did not load" in summary["error"]


def test_native_refuses_when_signin_button_missing(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {"titles": {RIOT_HOME_TITLE: True}, "signin_button": False},
        ("--submit",),
    )
    assert code == EXIT_ERROR
    assert chrome.typed == []
    assert chrome.clicks == []
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_loaded.png"
    ]
    assert chrome.closed is True
    assert "Sign In button did not appear" in summary["error"]


def test_native_refuses_when_signin_form_does_not_load(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import COORD_SIGNIN, RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {"titles": {RIOT_HOME_TITLE: True, "Sign in": False}},
        ("--submit",),
    )
    assert code == EXIT_ERROR
    assert chrome.typed == []
    assert chrome.clicks == [COORD_SIGNIN]
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_home.png",
        "native_loaded.png",
    ]
    assert chrome.closed is True
    assert "sign-in form did not load" in summary["error"]


def test_native_timeout_after_submit_never_retries_and_closes(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import COORD_SUBMIT, RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {"titles": {RIOT_HOME_TITLE: True, "Sign in": True}, "outcome": None},
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_ERROR
    assert [c for c in chrome.clicks if c == COORD_SUBMIT] == [COORD_SUBMIT]
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_home.png",
        "native_ready.png",
        "native_filled.png",
        "native_after_login.png",
    ]
    assert chrome.closed is True
    assert summary["login"]["posted"] is True
    assert summary["login"]["has_success"] is False
    assert summary["login"]["verification_required"] is False
    assert "did not reach" in summary["error"]


def test_native_visible_bad_credentials_message_returns_early(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import COORD_SUBMIT, RIOT_HOME_TITLE

    rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "outcome": None,
            "bad_credentials": True,
        },
        ("--submit", "--timeout", "10"),
    )
    assert code == EXIT_LOGIN_FAILED
    assert [c for c in chrome.clicks if c == COORD_SUBMIT] == [COORD_SUBMIT]
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_home.png",
        "native_ready.png",
        "native_filled.png",
        "native_after_login.png",
    ]
    assert ("warm_uia",) in chrome.events
    assert ("wait_outcome", (RIOT_HOME_TITLE, "Verification Required")) in (
        chrome.events
    )
    assert chrome.closed is True
    assert summary["login"]["posted"] is True
    assert summary["login"]["has_success"] is False
    assert summary["login"]["verification_required"] is False
    assert "rejected the username or password" in summary["error"]


def test_native_captcha_challenge_is_reported_as_unsupported_not_bad_credentials(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import COORD_SUBMIT, RIOT_HOME_TITLE

    rr, code, summary, out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "outcome": None,
            "captcha_challenge": True,
            "captcha_prompt": "click on the two characters that are partly blocked by a line",
        },
        ("--submit", "--timeout", "10"),
    )
    assert code == EXIT_UNSUPPORTED
    assert [c for c in chrome.clicks if c == COORD_SUBMIT] == [COORD_SUBMIT]
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_home.png",
        "native_ready.png",
        "native_filled.png",
        "native_after_login.png",
    ]
    assert ("save_challenge", str(out / "native_challenge.png")) in chrome.events
    assert chrome.closed is True
    assert summary["captcha_challenge"] is True
    assert summary["captcha_prompt"].startswith("click on the two characters")
    assert "hCaptcha" in summary["error"]
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["exit_code"] == EXIT_UNSUPPORTED
    assert saved["captcha_challenge"] is True


def test_native_existing_profile_session_skips_login_without_typing(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    rr, code, summary, out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True},
            "existing_session": True,
            "signin_button": False,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_OK
    assert chrome.typed == []
    assert chrome.clicks == []
    assert chrome.closed is True
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_logged_in.png"
    ]
    assert summary["login"]["posted"] is False
    assert summary["login"]["has_success"] is True
    assert summary["login"]["already_logged_in"] is True
    assert summary["error"] is None
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))[
        "login"
    ]["already_logged_in"] is True


def test_native_stored_profile_session_is_detected_before_chrome_locks_cookies(
    tmp_path, monkeypatch
):
    from steamgen.riot.native_chrome import RIOT_HOME_TITLE

    import steamgen.riot.runner as rr

    monkeypatch.setattr(rr, "profile_has_auth_session", lambda _profile: True)
    _rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True},
            "existing_session": False,
            "signin_button": False,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_OK
    assert chrome.typed == []
    assert chrome.clicks == []
    assert chrome.closed is True
    assert [e[1] for e in chrome.events if e[0] == "snapshot"] == [
        "native_logged_in.png"
    ]
    assert summary["login"]["already_logged_in"] is True
    assert summary["error"] is None


def test_native_stale_stored_session_with_signin_button_logs_in(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import COORD_SIGNIN, RIOT_HOME_TITLE

    import steamgen.riot.runner as rr

    monkeypatch.setattr(rr, "profile_has_auth_session", lambda _profile: True)
    _rr, code, summary, _out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "existing_session": False,
            "signin_button": True,
            "outcome": RIOT_HOME_TITLE,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_OK
    assert chrome.typed == ["dummy-user", "dummy-pass-123"]
    assert chrome.clicks[0] == COORD_SIGNIN
    assert summary["login"]["posted"] is True
    assert "already_logged_in" not in summary["login"]


def test_native_homepage_without_stored_session_is_not_success(tmp_path, monkeypatch):
    from steamgen.riot.native_chrome import COORD_SUBMIT, RIOT_HOME_TITLE

    rr, code, summary, out, _profile, chrome = _run_native(
        tmp_path,
        monkeypatch,
        {
            "titles": {RIOT_HOME_TITLE: True, "Sign in": True},
            "signin_button": True,
            "outcome": RIOT_HOME_TITLE,
            "auth_session": False,
        },
        ("--submit", "--timeout", "1"),
    )
    assert code == EXIT_ERROR
    assert [c for c in chrome.clicks if c == COORD_SUBMIT] == [COORD_SUBMIT]
    assert chrome.closed is True
    assert summary["login"]["posted"] is True
    assert summary["login"]["has_success"] is False
    assert summary["login"]["verification_required"] is False
    assert "without storing a login session" in summary["error"]
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))[
        "login"
    ]["has_success"] is False


def test_native_profile_has_auth_session_reads_only_cookie_metadata(
    tmp_path, monkeypatch
):
    import sqlite3
    import time

    from steamgen.riot import native_chrome as nc

    profile = tmp_path / "profile"
    db = profile / "Default" / "Network" / "Cookies"
    db.parent.mkdir(parents=True)
    con = sqlite3.connect(db)
    con.execute(
        "create table cookies (host_key text, name text, expires_utc integer, value text)"
    )
    future = int((time.time() + 86400 + 11644473600) * 1_000_000)
    past = int((time.time() - 86400 + 11644473600) * 1_000_000)
    con.execute(
        "insert into cookies values (?,?,?,?)",
        (".riotgames.com", "__Secure-access_token", future, "secret-value"),
    )
    con.commit()
    con.close()
    assert nc.profile_has_auth_session(profile) is True

    con = sqlite3.connect(db)
    con.execute("delete from cookies")
    con.execute(
        "insert into cookies values (?,?,?,?)",
        (".riotgames.com", "__Secure-access_token", past, "secret-value"),
    )
    con.execute(
        "insert into cookies values (?,?,?,?)",
        (".example.com", "__Secure-session_state", future, "secret-value"),
    )
    con.commit()
    con.close()
    assert nc.profile_has_auth_session(profile) is False
    assert nc.profile_has_auth_session(tmp_path / "missing-profile") is False


def test_native_wait_for_auth_session_returns_as_soon_as_cookie_exists(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    answers = iter([False, False, True])
    monkeypatch.setattr(chrome, "has_auth_session", lambda: next(answers))
    monkeypatch.setattr(nc.time, "sleep", lambda _seconds: None)
    assert chrome.wait_for_auth_session(timeout=1.0) is True


def test_native_visible_bad_credentials_text_is_detected(tmp_path, monkeypatch):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    monkeypatch.setattr(
        chrome,
        "page_texts",
        lambda: [
            "Sign in",
            "Your username or password may be incorrect. "
            "Check your details and try again.",
        ],
    )
    assert chrome.has_bad_credentials_error() is True

    monkeypatch.setattr(
        chrome, "page_texts", lambda: ["Sign in", "Stay signed in"]
    )
    assert chrome.has_bad_credentials_error() is False


def test_native_wait_for_login_outcome_returns_on_visible_error(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    monkeypatch.setattr(chrome, "title", lambda: "Sign in - Google Chrome")
    monkeypatch.setattr(chrome, "has_bad_credentials_error", lambda: True)
    monkeypatch.setattr(nc.time, "sleep", lambda _seconds: None)
    assert chrome.wait_for_login_outcome(
        (nc.RIOT_HOME_TITLE,), timeout=1.0
    ) == (None, nc.LOGIN_ERROR_BAD_CREDENTIALS)


def test_native_wait_for_login_outcome_prefers_title_over_error_text(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    monkeypatch.setattr(chrome, "title", lambda: "Riot Games - Google Chrome")
    monkeypatch.setattr(chrome, "has_bad_credentials_error", lambda: True)
    assert chrome.wait_for_login_outcome(
        (nc.RIOT_HOME_TITLE,), timeout=1.0
    ) == (nc.RIOT_HOME_TITLE, None)


def test_native_wait_for_login_outcome_returns_on_captcha_challenge(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    monkeypatch.setattr(chrome, "title", lambda: "Sign in - Google Chrome")
    monkeypatch.setattr(chrome, "has_bad_credentials_error", lambda: False)
    monkeypatch.setattr(chrome, "has_captcha_challenge", lambda: True)
    monkeypatch.setattr(nc.time, "sleep", lambda _seconds: None)
    assert chrome.wait_for_login_outcome(
        (nc.RIOT_HOME_TITLE,), timeout=1.0
    ) == (None, nc.LOGIN_ERROR_CAPTCHA_CHALLENGE)


def test_native_captcha_challenge_prompt_detects_skip_button_and_prompt_text(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    monkeypatch.setattr(chrome, "_render_target", lambda: 2)
    monkeypatch.setattr(nc, "window_rect", lambda _target: (0, 0, 1024, 720))
    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (nc.UIA_BUTTON, "skip challenge, page 1 of 2", (689, 682, 768, 718), None),
        ],
    )
    assert chrome.captcha_challenge_prompt() == "skip challenge, page 1 of 2"
    assert chrome.has_captcha_challenge() is True

    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (
                nc.UIA_TEXT,
                "click on the two characters that are partly blocked by a line",
                (280, 180, 740, 230),
                None,
            ),
        ],
    )
    assert chrome.captcha_challenge_prompt().startswith("click on the two")
    assert chrome.has_captcha_challenge() is True

    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (nc.UIA_BUTTON, "sign in", (460, 642, 549, 730), None),
            (nc.UIA_TEXT, "this site is protected by hcaptcha and its", (300, 650, 700, 680), None),
        ],
    )
    assert chrome.captcha_challenge_prompt() is None
    assert chrome.has_captcha_challenge() is False


def test_native_captcha_challenge_prompt_ignores_controls_outside_render_widget(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "profile", tmp_path / "out")
    monkeypatch.setattr(chrome, "_render_target", lambda: 2)
    monkeypatch.setattr(nc, "window_rect", lambda _target: (0, 0, 1024, 720))
    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (nc.UIA_BUTTON, "skip", (1200, 100, 1280, 140), None),
        ],
    )
    assert chrome.captcha_challenge_prompt() is None


def test_native_bad_credentials_text_variants():
    from steamgen.riot.native_chrome import looks_like_bad_credentials

    assert looks_like_bad_credentials(
        "Your username or password may be incorrect. "
        "Check your details and try again."
    )
    assert looks_like_bad_credentials("Incorrect username or password")
    assert looks_like_bad_credentials("Your password is invalid")
    assert not looks_like_bad_credentials("Oops! Something went wrong")
    assert not looks_like_bad_credentials("")


def test_native_lean_chrome_flags_and_background_variants():
    from steamgen.riot import native_chrome as nc

    foreground = nc.chrome_launch_flags(background=False)
    background = nc.chrome_launch_flags(background=True)
    assert foreground == ["--start-maximized", *nc.LEAN_CHROME_FLAGS]
    assert any(
        flag.startswith("--disable-features=")
        and "NetworkServiceSandbox" in flag
        for flag in foreground
    )
    assert background == [
        "--start-maximized",
        *nc.LEAN_CHROME_FLAGS,
        *nc.BACKGROUND_CHROME_FLAGS,
    ]
    for flag in (
        "--no-first-run",
        "--disable-extensions",
        "--disable-sync",
        "--disable-translate",
        "--disable-component-update",
        "--disable-background-networking",
        "--disable-breakpad",
        "--disable-crash-reporter",
    ):
        assert flag in foreground
        assert flag in background
    assert not any("headless" in f or "automation" in f for f in foreground)


def test_native_prune_profile_bloat_keeps_session_data(tmp_path):
    from steamgen.riot import native_chrome as nc

    profile = tmp_path / "profile"
    for rel in nc.PROFILE_BLOAT_DIRS:
        target = profile / rel
        target.mkdir(parents=True, exist_ok=True)
        (target / "junk.bin").write_bytes(b"x" * 10)
    keep = [
        profile / "Default" / "Network" / "Cookies",
        profile / "Default" / "Local Storage" / "leveldb" / "data.ldb",
        profile / "Default" / "IndexedDB" / "riot.indexeddb.leveldb" / "data",
        profile / "Default" / "Preferences",
        profile / "Local State",
    ]
    for path in keep:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")
    nc.prune_profile_bloat(profile)
    for rel in nc.PROFILE_BLOAT_DIRS:
        assert not (profile / rel).exists()
    for path in keep:
        assert path.read_bytes() == b"keep"


def test_native_click_home_signin_uses_mobile_menu(tmp_path, monkeypatch):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "p", tmp_path / "o")
    burger_rect = (945, 95, 993, 143)
    sign_rect = (541, 442, 993, 477)
    clicks = []
    opened = {"menu": False}

    def find(names, control_types=None):
        if "burgernav" in names:
            return None, burger_rect
        if "sign in" in names and opened["menu"]:
            return None, sign_rect
        return None

    def click(rect):
        clicks.append(rect)
        if rect == burger_rect:
            opened["menu"] = True
        return True

    def wait(names, control_types=None, *, timeout=5.0, poll=0.12):
        return (None, sign_rect) if opened["menu"] else None

    monkeypatch.setattr(chrome, "_find_visible_control", find)
    monkeypatch.setattr(chrome, "_click_control_rect", click)
    monkeypatch.setattr(chrome, "_wait_for_visible_control", wait)
    assert chrome.click_home_signin(timeout=1.0) is True
    assert clicks == [burger_rect, sign_rect]


def test_native_click_submit_uses_live_uia_button(tmp_path, monkeypatch):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "p", tmp_path / "o")
    rect = (460, 586, 549, 674)
    seen = []
    monkeypatch.setattr(
        chrome, "dismiss_consent_banner", lambda *, timeout=1.0: False
    )
    monkeypatch.setattr(
        chrome,
        "_wait_for_visible_control",
        lambda names, types=None, *, timeout=5.0, poll=0.12: (
            None,
            rect,
        )
        if types == (nc.UIA_BUTTON,)
        else None,
    )
    monkeypatch.setattr(
        chrome,
        "_click_control_rect",
        lambda r, *, safe=False: seen.append((r, safe)) or True,
    )
    assert chrome.click_submit(timeout=1.0) is True
    assert seen == [(rect, True)]


def test_native_safe_click_point_avoids_overlapping_consent_link(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "p", tmp_path / "o")
    button = (460, 594, 549, 682)
    privacy_link = (500, 631, 610, 651)
    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (nc.UIA_BUTTON, "sign in", button, None),
            (nc.UIA_HYPERLINK, "privacy notice", privacy_link, None),
        ],
    )
    px, py = chrome._safe_click_point(button)
    assert button[0] <= px < button[2]
    assert button[1] <= py < button[3]
    assert not (
        privacy_link[0] <= px < privacy_link[2]
        and privacy_link[1] <= py < privacy_link[3]
    )


def test_native_dismiss_consent_banner_clicks_close_button(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "p", tmp_path / "o")
    close_rect = (978, 626, 1003, 651)
    clicked = []
    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (nc.UIA_BUTTON, "close this consent banner", close_rect, None)
        ],
    )
    monkeypatch.setattr(
        chrome, "_click_control_rect", lambda r, **kw: clicked.append(r) or True
    )
    monkeypatch.setattr(nc.time, "sleep", lambda _s: None)
    assert chrome.dismiss_consent_banner(timeout=0.5) is True
    assert clicked == [close_rect]


def test_native_background_re_resolves_render_widget_after_navigation(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    live = {1}

    class _User32:
        @staticmethod
        def IsWindow(hwnd):
            return hwnd in live

    monkeypatch.setattr(nc, "WINDOWS", True)
    monkeypatch.setattr(nc, "user32", _User32)
    monkeypatch.setattr(nc, "_find_render_widget", lambda hwnd: 3 if hwnd == 1 else None)
    chrome = nc.NativeChrome(
        100, 1, tmp_path / "p", tmp_path / "o", background=True, render_hwnd=2
    )
    assert chrome.render_hwnd == 2
    # Navigation replaced the render widget; _render_target picks the new one.
    assert chrome._render_target() == 3
    assert chrome.render_hwnd == 3
    live.clear()
    assert chrome._render_target() is None


def test_native_rejects_fresh_profile_without_launching(tmp_path, monkeypatch):
    import steamgen.riot.runner as rr

    class ExplodingChrome:
        @classmethod
        def launch(cls, *args, **kwargs):
            raise AssertionError("must not launch with --fresh-profile")

    monkeypatch.setattr(rr, "NativeChrome", ExplodingChrome)
    monkeypatch.setenv("RIOT_USER", "dummy-user")
    monkeypatch.setenv("RIOT_PASS", "dummy-pass-123")
    out = tmp_path / "out"
    args = rr.parse_args(
        [
            "--native",
            "--submit",
            "--fresh-profile",
            "--out",
            str(out),
            "--profile-dir",
            str(tmp_path / "p"),
        ]
    )
    code, summary = rr.run_session(args)
    assert code == EXIT_ERROR
    assert "--fresh-profile" in summary["error"]
    assert summary["engine"] == "native"
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "--fresh-profile" in saved["error"]


def test_background_flag_requires_native(tmp_path, monkeypatch):
    import steamgen.riot.runner as rr

    monkeypatch.setenv("RIOT_USER", "dummy-user")
    monkeypatch.setenv("RIOT_PASS", "dummy-pass-123")
    args = rr.parse_args(["--background", "--submit", "--out", str(tmp_path / "out")])
    code, summary = rr.run_session(args)
    assert code == EXIT_ERROR
    assert "--background requires --native" in summary["error"]


def test_parse_args_native_flag_opt_in():
    import steamgen.riot.runner as rr

    assert rr.parse_args([]).native is False
    assert rr.parse_args([]).background is False
    args = rr.parse_args(["--native", "--submit"])
    assert args.native is True
    assert args.submit is True
    assert args.background is False
    assert args.profile_dir is None
    bg = rr.parse_args(["--native", "--background", "--submit"])
    assert bg.native is True
    assert bg.background is True


def test_chrome_window_title_accepts_chrome_for_testing():
    import steamgen.riot.native_chrome as nc

    assert nc._is_chrome_window_title("Sign in - Google Chrome")
    assert nc._is_chrome_window_title("Google Chrome")
    assert nc._is_chrome_window_title("Sign in - Google Chrome for Testing")
    assert nc._is_chrome_window_title("Google Chrome for Testing")
    assert not nc._is_chrome_window_title("Notepad")
    assert not nc._is_chrome_window_title("Sign in - Not Chrome")


def test_native_click_submit_scrolls_button_above_consent_banner(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "p", tmp_path / "o")
    banner = (0, 546, 1024, 720)
    initial = (460, 594, 549, 682)
    scrolled = (460, 373, 549, 461)
    state = {"rect": initial, "scrolled": 0}
    clicks = []

    def controls(control_types=None):
        return [
            (50032, "cookie consent banner", banner, None),
            (nc.UIA_BUTTON, "sign in", state["rect"], None),
        ]

    def scroll(delta):
        state["scrolled"] += 1
        assert delta < 0
        state["rect"] = scrolled
        return True

    monkeypatch.setattr(chrome, "dismiss_consent_banner", lambda *, timeout=1.0: False)
    monkeypatch.setattr(chrome, "_uia_controls", controls)
    monkeypatch.setattr(
        chrome,
        "_wait_for_visible_control",
        lambda names, types=None, *, timeout=5.0, poll=0.12: (
            (None, initial) if types == (nc.UIA_BUTTON,) else None
        ),
    )
    monkeypatch.setattr(
        chrome,
        "_find_visible_control",
        lambda names, types=None: (None, state["rect"])
        if types == (nc.UIA_BUTTON,)
        else None,
    )
    monkeypatch.setattr(chrome, "scroll_page", scroll)
    monkeypatch.setattr(
        chrome,
        "_click_control_rect",
        lambda r, *, safe=False: clicks.append((r, safe)) or True,
    )
    monkeypatch.setattr(nc.time, "sleep", lambda _s: None)
    assert chrome.click_submit(timeout=1.0) is True
    assert state["scrolled"] == 1
    assert clicks == [(scrolled, True)]


def test_native_safe_click_point_returns_none_when_banner_covers_button(
    tmp_path, monkeypatch
):
    from steamgen.riot import native_chrome as nc

    chrome = nc.NativeChrome(1, 1, tmp_path / "p", tmp_path / "o")
    banner = (0, 546, 1024, 720)
    button = (460, 594, 549, 682)
    monkeypatch.setattr(
        chrome,
        "_uia_controls",
        lambda control_types=None: [
            (50032, "cookie consent banner", banner, None),
            (nc.UIA_BUTTON, "sign in", button, None),
        ],
    )
    assert chrome._find_safe_click_point(button) is None
