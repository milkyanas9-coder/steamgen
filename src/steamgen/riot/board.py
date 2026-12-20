"""Pure helpers for the hCaptcha boards Riot serves during sign-in.

Everything here is browser-free and network-free so the runner can be tested
without Playwright.  The functions operate on the plain dicts produced by
``runner.read_board()`` (the live DOM dump) or on the older ``dom.json`` shape
saved by ``scripts/live/riot_probe.py``.

Seven challenge families are supported:

* ``size_grid``  - prompt ``Click all items bigger/smaller than the reference
  object``, a 3x3 grid of ``.task`` tiles plus a header reference ``.image``.
* ``identify_grid`` - prompt ``Identify everything that you can see in the
  example image``, a 3x3 grid of ``.task`` tiles plus a header reference image.
* ``electricity`` - prompt ``Select the item that uses electricity to work``
  and variants, or household prompts (``Select the item or pet commonly found
  at home``), a single 500x470 CSS (1000x940 backing) canvas with kawaii
  sticker icons, often 2 pages.
* ``towers`` - prompt ``Click on the TWO shortest towers`` (or tallest), a
  single 500x470 CSS (1000x940 backing) canvas with block towers, often 2 pages.
* ``animal_scene`` - prompt ``Click the animal with paws``, a single 500x470 CSS
  (1000x940 backing) ``<canvas>`` area-select scene, often 2 pages.
* ``shape_drag`` - prompt ``Move the <object> into the empty slot matching its
  shape``, a single 1000x940 canvas with a movable object and four tray slots;
  solved with one drag from the object to the matching empty silhouette.
* ``odd_row`` - prompt ``Click the object that is different from its row``, a
  single 1000x940 canvas holding a 4x4 grid of 3D block objects, often 2 pages.
  The answer is one canvas point per row; page 1 has no Verify/Next button, so
  the board is expected to advance on its own after the clicks.

Anything else classifies as ``unsupported`` so the runner fails closed.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

FAMILY_SIZE_GRID = "size_grid"
FAMILY_IDENTIFY_GRID = "identify_grid"
FAMILY_ELECTRICITY = "electricity"
FAMILY_TOWERS = "towers"
FAMILY_ANIMAL = "animal_scene"
FAMILY_SHAPE_DRAG = "shape_drag"
FAMILY_ODD_ROW = "odd_row"
FAMILY_UNSUPPORTED = "unsupported"

SUPPORTED_FAMILIES = (
    FAMILY_SIZE_GRID,
    FAMILY_IDENTIFY_GRID,
    FAMILY_ELECTRICITY,
    FAMILY_TOWERS,
    FAMILY_ANIMAL,
    FAMILY_SHAPE_DRAG,
    FAMILY_ODD_ROW,
)

TASK_COUNT = 9
DEFAULT_CANVAS_SIZE = (1000.0, 940.0)

PAGE_RE = re.compile(r"page\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)
_SMALL_RE = re.compile(r"\b(smaller|smallest|small)\b", re.IGNORECASE)
_BIG_RE = re.compile(r"\b(bigger|larger|largest|large|big)\b", re.IGNORECASE)
_SHAPE_DRAG_RE = re.compile(
    r"\bmove\b.*\bempty slot\b.*\bshape\b", re.IGNORECASE | re.DOTALL
)
# "Click the object that is different from its row" (also "different in its
# row" / "... from each row"), but nothing wider than one short clause.
_ODD_ROW_RE = re.compile(r"\bdifferent\b[^.]{0,60}\brow\b", re.IGNORECASE)
# "Select the item that uses electricity to work" and the other electricity
# phrasing hCaptcha serves on the kawaii sticker-icon canvas boards.
_ELECTRICITY_RE = re.compile(
    r"\b(?:electricity|electric|electrical|battery)\b", re.IGNORECASE
)
# Household item/pet sticker prompts ("Select the item or pet commonly found
# at home", "Click the item or pet you'd usually see at home").  They use the
# same large sticker-icon canvas and the icons solver's home branch.
_HOME_ICONS_RE = re.compile(
    r"\b(?:item|pet|object)\b[^.]{0,100}\b(?:home|house|household|kitchen|"
    r"living\s+room|bedroom|bathroom)\b",
    re.IGNORECASE,
)
# "Identify everything that you can see in the example image" and close
# variants ("... in the reference image").  Needs a header reference image.
_IDENTIFY_RE = re.compile(
    r"\bidentify\b[^.]{0,120}\b(?:example|reference)\s+image\b", re.IGNORECASE
)
# "Click on the TWO shortest towers" / "... tallest tower": a tower stack
# height-ranking prompt on the same large canvas used by animal/electricity.
_TOWERS_RE = re.compile(r"\btowers?\b", re.IGNORECASE)
_TOWER_SIZE_RE = re.compile(
    r"\b(?:shortest|shorter|short|lowest|smallest|tallest|taller|tall|"
    r"longest|largest|highest)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.DOTALL)
_ARIA_INDEX_RE = re.compile(r"(\d+)")

# Keys that must never be persisted: raw pixels and data URIs bloat artifacts
# and the canvas data URI is already written as ``canvas.png``.
_MEDIA_KEYS = {"png", "data", "data_url", "bgr", "image", "canvas_png", "screenshot"}


# ---------------------------------------------------------------------------
# Prompt / page parsing
# ---------------------------------------------------------------------------


def prompt_direction(prompt: str) -> str:
    """``bigger`` / ``smaller`` for size-comparison prompts, else ``""``."""
    text = prompt or ""
    if _SMALL_RE.search(text):
        return "smaller"
    if _BIG_RE.search(text):
        return "bigger"
    return ""


def parse_page_indicator(
    prompt: str = "",
    buttons: Iterable[Any] = (),
    crumbs: int = 0,
) -> tuple[int, int]:
    """Return ``(page, pages)`` from ``page X of Y`` text, aria labels or dots."""
    texts: list[str] = [prompt or ""]
    for item in buttons or ():
        if isinstance(item, dict):
            texts.append(str(item.get("text") or ""))
            texts.append(str(item.get("aria") or ""))
            texts.append(str(item.get("title") or ""))
        else:
            texts.append(str(item))
    for text in texts:
        match = PAGE_RE.search(text or "")
        if match:
            page = int(match.group(1))
            pages = int(match.group(2))
            if pages >= 1:
                return max(1, min(page, pages)), pages
    if crumbs and int(crumbs) > 1:
        return 1, int(crumbs)
    return 1, 1


def canvas_page_fingerprint(board: dict) -> dict:
    """Compact identity of one rendered canvas page.

    Used to tell a genuine page advance from a re-render of the same board.
    Only metadata and a SHA-1 digest of the canvas data URI are kept, so the
    fingerprint can be logged without leaking pixel payloads.
    """
    board = board or {}
    canvas = board.get("canvas")
    canvas = canvas if isinstance(canvas, dict) else {}
    png = canvas.get("png") or ""
    digest = ""
    if isinstance(png, str) and png:
        digest = hashlib.sha1(png.encode("ascii", "ignore")).hexdigest()
    page, pages = parse_page_indicator(
        str(board.get("prompt") or ""),
        board.get("buttons") or [],
        board.get("crumbs") or 0,
    )
    return {
        "page": page,
        "pages": pages,
        "prompt": str(board.get("prompt") or ""),
        "canvas_digest": digest,
        "has_canvas": bool(canvas.get("png") or canvas.get("rect")),
    }


def board_advanced(previous: dict, current: dict) -> bool:
    """True when ``current`` is a new canvas page after ``previous``.

    A page counts as advanced when the canvas is present and either the
    ``page X of Y`` indicator moved forward, the prompt changed, or the canvas
    bitmap changed.  An unchanged board (or a board whose only difference is a
    newly appeared Verify button) returns ``False`` so the runner fails closed
    instead of clicking the same page twice.
    """
    prev = canvas_page_fingerprint(previous)
    curr = canvas_page_fingerprint(current)
    if not curr["has_canvas"]:
        return False
    if curr["page"] > prev["page"]:
        return True
    if curr["prompt"] != prev["prompt"]:
        return True
    if prev["canvas_digest"] and curr["canvas_digest"]:
        return curr["canvas_digest"] != prev["canvas_digest"]
    return False


# ---------------------------------------------------------------------------
# Family classification
# ---------------------------------------------------------------------------


def _canvas_is_large(canvas: Any) -> bool:
    if not isinstance(canvas, dict):
        return False
    rect = canvas.get("rect") or {}
    try:
        width = float(rect.get("w") or 0)
        height = float(rect.get("h") or 0)
    except (TypeError, ValueError):
        return False
    if width < 300 or height < 250:
        return False
    try:
        iw = float(canvas.get("iw") or 0)
        ih = float(canvas.get("ih") or 0)
    except (TypeError, ValueError):
        iw = ih = 0.0
    if iw and ih and (iw < 800 or ih < 700):
        return False
    return True


def classify_board(board: dict) -> dict:
    """Classify a board dump into a supported family or ``unsupported``.

    Returns ``{family, supported, reason, prompt, page, pages, direction}``.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "").strip()
    tasks = board.get("tasks") or []
    reference = board.get("reference") or ""
    canvas = board.get("canvas") or None
    page, pages = parse_page_indicator(
        prompt, board.get("buttons") or [], board.get("crumbs") or 0
    )
    base = {
        "prompt": prompt,
        "page": page,
        "pages": pages,
        "direction": "",
        "family": FAMILY_UNSUPPORTED,
        "supported": False,
        "reason": "",
    }

    if len(tasks) == TASK_COUNT and _is_media_url(reference):
        direction = prompt_direction(prompt)
        if direction:
            return {
                **base,
                "family": FAMILY_SIZE_GRID,
                "supported": True,
                "direction": direction,
                "reason": "9 challenge tiles with a header reference object",
            }
        if _IDENTIFY_RE.search(prompt):
            return {
                **base,
                "family": FAMILY_IDENTIFY_GRID,
                "supported": True,
                "reason": (
                    "9 challenge tiles with a header example image to identify objects from"
                ),
            }
        return {**base, "reason": "9-tile grid without a size-comparison prompt"}

    if _canvas_is_large(canvas):
        if _SHAPE_DRAG_RE.search(prompt):
            return {
                **base,
                "family": FAMILY_SHAPE_DRAG,
                "supported": True,
                "reason": "drag the movable object into the matching empty slot",
            }
        if _ODD_ROW_RE.search(prompt):
            return {
                **base,
                "family": FAMILY_ODD_ROW,
                "supported": True,
                "reason": "odd-one-out row grid: click the object that differs in each row",
            }
        if _ELECTRICITY_RE.search(prompt):
            return {
                **base,
                "family": FAMILY_ELECTRICITY,
                "supported": True,
                "reason": "single large canvas electricity sticker-icon scene",
            }
        if _HOME_ICONS_RE.search(prompt):
            return {
                **base,
                "family": FAMILY_ELECTRICITY,
                "supported": True,
                "reason": "single large canvas household item/pet sticker scene",
            }
        if _TOWERS_RE.search(prompt) and _TOWER_SIZE_RE.search(prompt):
            return {
                **base,
                "family": FAMILY_TOWERS,
                "supported": True,
                "reason": "single large canvas tower-height selection scene",
            }
        return {
            **base,
            "family": FAMILY_ANIMAL,
            "supported": True,
            "reason": "single large canvas area-select scene",
        }

    if len(tasks) == TASK_COUNT:
        return {**base, "reason": "9-tile grid without a header reference image"}
    if tasks:
        return {**base, "reason": f"unexpected tile count {len(tasks)}"}
    return {**base, "reason": "no 9-tile grid and no challenge canvas"}


# ---------------------------------------------------------------------------
# Grid image extraction
# ---------------------------------------------------------------------------


def css_url(value: Any) -> str:
    """Extract a usable URL from a CSS ``background``/``background-image`` value."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or text.lower() == "none":
        return ""
    match = _URL_RE.search(text)
    if match:
        url = match.group(2).strip()
    elif text.lower().startswith("url("):
        # Tolerate values truncated mid-URL (the recon probe slices CSS at 200
        # chars, so the closing quote/paren is often missing).
        url = text[text.index("(") + 1 :].strip()
        url = url.lstrip("\"'").strip()
        if url.endswith(("\"", "'")):
            url = url[:-1].rstrip()
        if any(ch.isspace() for ch in url):
            url = url.split()[0]
    elif text.startswith(("http://", "https://", "data:")):
        url = text
    else:
        return ""
    if url.startswith("data:") and "," not in url:
        return ""
    return url


def _is_media_url(value: Any) -> bool:
    return bool(css_url(value))


def _aria_index(item: dict) -> int:
    match = _ARIA_INDEX_RE.search(str(item.get("aria") or ""))
    return int(match.group(1)) if match else 10**6


def _rect_key(rect: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(rect, dict):
        return None
    try:
        return tuple(  # type: ignore[return-value]
            int(round(float(rect.get(key) or 0))) for key in ("x", "y", "w", "h")
        )
    except (TypeError, ValueError):
        return None


def _looks_like_task(item: dict) -> bool:
    classes = str(item.get("cls") or "").split()
    aria = str(item.get("aria") or "")
    return "task" in classes or aria.lower().startswith("challenge image")


def _find_media_index(media: list, rect: Any, used: set[int]) -> int | None:
    key = _rect_key(rect)
    if key is None:
        return None
    for index, item in enumerate(media):
        if index in used:
            continue
        if _rect_key(item.get("rect")) == key:
            return index
    return None


def extract_grid_urls(payload: dict) -> dict:
    """Collect the reference and 9 tile image URLs from a board dump.

    Accepts the runner board shape (``tasks``/``reference``) and the probe
    ``dom.json`` shape (``media`` + ``buttons`` with ``Challenge Image N``
    aria labels).  Works for ``.task .image`` backgrounds, backgrounds set on
    ``.task`` itself, and ``data:`` URIs.

    Returns ``{reference, tiles, complete, source}`` where ``tiles`` is a list
    of up to 9 URLs in DOM/aria order.
    """
    payload = payload or {}
    tasks = payload.get("tasks")

    if isinstance(tasks, list) and tasks:
        ordered = list(tasks)
        if any(_aria_index(item) < 10**6 for item in ordered):
            ordered.sort(key=_aria_index)
        tiles = []
        for item in ordered[:TASK_COUNT]:
            url = (
                css_url(item.get("bg"))
                or css_url(item.get("inner_bg"))
                or css_url(item.get("background"))
            )
            tiles.append(url)
        reference = css_url(payload.get("reference"))
        return {
            "reference": reference,
            "tiles": tiles,
            "complete": bool(reference)
            and len(tiles) == TASK_COUNT
            and all(bool(url) for url in tiles),
            "source": "tasks",
        }

    media = list(payload.get("media") or [])
    buttons = list(payload.get("buttons") or [])
    task_buttons = [item for item in buttons if _looks_like_task(item)]
    task_buttons.sort(key=_aria_index)

    used: set[int] = set()
    tiles = []
    for item in task_buttons[:TASK_COUNT]:
        index = _find_media_index(media, item.get("rect"), used)
        tiles.append(css_url(media[index].get("bg")) if index is not None else "")
        if index is not None:
            used.add(index)

    reference = ""
    for index, item in enumerate(media):
        if index in used:
            continue
        rect = item.get("rect") or {}
        try:
            width = float(rect.get("w") or 0)
            height = float(rect.get("h") or 0)
        except (TypeError, ValueError):
            continue
        if width < 40 or height < 40:
            continue
        url = css_url(item.get("bg")) or css_url(item.get("src"))
        if url:
            reference = url
            break

    return {
        "reference": reference,
        "tiles": tiles,
        "complete": bool(reference)
        and len(tiles) == TASK_COUNT
        and all(bool(url) for url in tiles),
        "source": "media",
    }


# ---------------------------------------------------------------------------
# Coordinate mapping
# ---------------------------------------------------------------------------


def canvas_point_to_page(
    canvas_rect: dict,
    iframe_box: dict,
    cx: float,
    cy: float,
    iw: float = DEFAULT_CANVAS_SIZE[0],
    ih: float = DEFAULT_CANVAS_SIZE[1],
) -> tuple[float, float]:
    """Map a canvas-backing point to page coordinates.

    ``canvas_rect`` is the canvas ``getBoundingClientRect()`` in iframe space,
    ``iframe_box`` the challenge iframe's page-space bounding box.  The canvas
    CSS box is scaled independently on each axis:

        page_x = iframe.x + rect.x + (cx / iw) * rect.w
        page_y = iframe.y + rect.y + (cy / ih) * rect.h
    """
    iw = float(iw or DEFAULT_CANVAS_SIZE[0])
    ih = float(ih or DEFAULT_CANVAS_SIZE[1])
    width = float(canvas_rect.get("w") or 0)
    height = float(canvas_rect.get("h") or 0)
    origin_x = float(iframe_box.get("x") or 0) + float(canvas_rect.get("x") or 0)
    origin_y = float(iframe_box.get("y") or 0) + float(canvas_rect.get("y") or 0)
    return (origin_x + (float(cx) / iw) * width, origin_y + (float(cy) / ih) * height)


def frame_rect_center(rect: dict, iframe_box: dict) -> tuple[float, float]:
    """Centre of a frame-local rect in page coordinates."""
    x = float(iframe_box.get("x") or 0) + float(rect.get("x") or 0)
    y = float(iframe_box.get("y") or 0) + float(rect.get("y") or 0)
    return (x + float(rect.get("w") or 0) / 2.0, y + float(rect.get("h") or 0) / 2.0)


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------


def _normalise_points(points: Any) -> list[list[float]]:
    out: list[list[float]] = []
    for point in points or ():
        try:
            x, y = point[0], point[1]
        except (TypeError, IndexError, KeyError):
            continue
        try:
            out.append([float(x), float(y)])
        except (TypeError, ValueError):
            continue
    return out


def build_plan(
    board: dict,
    classification: dict,
    analysis: dict | None,
    *,
    canvas_box: dict | None = None,
    submit: bool = False,
) -> dict:
    """Turn a board + solver analysis into an explicit, auditable click plan."""
    board = board or {}
    classification = classification or {}
    analysis = analysis or {}
    family = classification.get("family", FAMILY_UNSUPPORTED)
    plan: dict = {
        "family": family,
        "supported": bool(classification.get("supported")),
        "prompt": classification.get("prompt", ""),
        "direction": classification.get("direction", ""),
        "page": int(classification.get("page") or 1),
        "pages": int(classification.get("pages") or 1),
        "submit": bool(submit),
        "solver": "",
        "targets": [],
        "actions": [],
        "button": {},
        "notes": [],
    }

    if family in (FAMILY_SIZE_GRID, FAMILY_IDENTIFY_GRID):
        plan["solver"] = (
            "identify_grid" if family == FAMILY_IDENTIFY_GRID else "size_grid"
        )
        selected = []
        seen: set[int] = set()
        for raw in analysis.get("selected") or ():
            try:
                index = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= index < TASK_COUNT and index not in seen:
                seen.add(index)
                selected.append(index)
        tasks = list(board.get("tasks") or [])
        if any(_aria_index(item) < 10**6 for item in tasks):
            tasks.sort(key=_aria_index)
        iframe = (canvas_box or {}).get("iframe") or {}
        for index in selected:
            action: dict = {"kind": "tile", "index": index}
            if 0 <= index < len(tasks):
                task = tasks[index]
                action["aria"] = task.get("aria") or ""
                rect = task.get("rect") or {}
                if rect:
                    action["center_page"] = [
                        round(value, 1) for value in frame_rect_center(rect, iframe)
                    ]
            plan["actions"].append(action)
        plan["targets"] = selected
        plan["button"] = {
            "selector": ".button-submit",
            "expected": ["verify", "next", "submit"],
        }

    elif family in (FAMILY_ANIMAL, FAMILY_ELECTRICITY, FAMILY_TOWERS):
        plan["solver"] = (
            "animal_scene"
            if family == FAMILY_ANIMAL
            else "towers"
            if family == FAMILY_TOWERS
            else "icons"
        )
        points = _normalise_points(analysis.get("points"))
        plan["targets"] = points
        actions = []
        for cx, cy in points:
            action = {"kind": "canvas", "point": [round(cx, 1), round(cy, 1)]}
            if canvas_box and canvas_box.get("rect"):
                px, py = canvas_point_to_page(
                    canvas_box["rect"],
                    canvas_box.get("iframe") or {},
                    cx,
                    cy,
                    canvas_box.get("iw") or DEFAULT_CANVAS_SIZE[0],
                    canvas_box.get("ih") or DEFAULT_CANVAS_SIZE[1],
                )
                action["page"] = [round(px, 1), round(py, 1)]
            actions.append(action)
        plan["actions"] = actions
        plan["button"] = {
            "selector": ".button-submit",
            "expected": ["verify", "next", "submit"],
        }
        if plan["pages"] > 1:
            plan["notes"].append(
                f"board reports {plan['pages']} pages; only page "
                f"{plan['page']} is captured without --submit"
            )

    elif family == FAMILY_ODD_ROW:
        plan["solver"] = "odd_row"
        points = _normalise_points(analysis.get("points"))
        plan["targets"] = points
        actions = []
        for cx, cy in points:
            action = {"kind": "canvas", "point": [round(cx, 1), round(cy, 1)]}
            if canvas_box and canvas_box.get("rect"):
                px, py = canvas_point_to_page(
                    canvas_box["rect"],
                    canvas_box.get("iframe") or {},
                    cx,
                    cy,
                    canvas_box.get("iw") or DEFAULT_CANVAS_SIZE[0],
                    canvas_box.get("ih") or DEFAULT_CANVAS_SIZE[1],
                )
                action["page"] = [round(px, 1), round(py, 1)]
            actions.append(action)
        plan["actions"] = actions
        plan["button"] = {
            "selector": ".button-submit",
            "expected": ["verify", "next", "submit"],
        }
        plan["notes"].append(
            "odd_row: click the single odd object (one canvas click per page) "
            "from the solver point; page 1 has no Verify/Next button, so wait "
            "for the board to advance after the click and never click Skip"
        )
        if plan["pages"] > 1:
            plan["notes"].append(
                f"odd_row: board reports {plan['pages']} pages; only page "
                f"{plan['page']} is captured without --submit"
            )

    elif family == FAMILY_SHAPE_DRAG:
        plan["solver"] = "shape_drag"
        drag = analysis.get("drag") or {}
        raw_points = [drag.get("from"), drag.get("to")]
        points = _normalise_points(
            [p for p in raw_points if isinstance(p, (list, tuple)) and len(p) >= 2]
        )
        actions = []
        if len(points) == 2:
            start, end = points
            action = {
                "kind": "drag",
                "from": [round(start[0], 1), round(start[1], 1)],
                "to": [round(end[0], 1), round(end[1], 1)],
            }
            if canvas_box and canvas_box.get("rect"):
                px1, py1 = canvas_point_to_page(
                    canvas_box["rect"],
                    canvas_box.get("iframe") or {},
                    start[0],
                    start[1],
                    canvas_box.get("iw") or DEFAULT_CANVAS_SIZE[0],
                    canvas_box.get("ih") or DEFAULT_CANVAS_SIZE[1],
                )
                px2, py2 = canvas_point_to_page(
                    canvas_box["rect"],
                    canvas_box.get("iframe") or {},
                    end[0],
                    end[1],
                    canvas_box.get("iw") or DEFAULT_CANVAS_SIZE[0],
                    canvas_box.get("ih") or DEFAULT_CANVAS_SIZE[1],
                )
                action["page_from"] = [round(px1, 1), round(py1, 1)]
                action["page_to"] = [round(px2, 1), round(py2, 1)]
            actions.append(action)
            plan["drag"] = {
                "from": action["from"],
                "to": action["to"],
            }
            plan["targets"] = [action["to"]]
        plan["actions"] = actions
        plan["button"] = {
            "selector": ".button-submit",
            "expected": ["verify", "next", "submit"],
        }

    else:
        plan["notes"].append(classification.get("reason") or "unsupported family")

    return plan


# ---------------------------------------------------------------------------
# Artifact sanitising
# ---------------------------------------------------------------------------


def strip_media(board: dict) -> dict:
    """Copy of a board dump without raw pixel payloads."""
    clean = dict(board or {})
    canvas = clean.get("canvas")
    if isinstance(canvas, dict):
        clean["canvas"] = {
            key: value for key, value in canvas.items() if key not in _MEDIA_KEYS
        }
    return clean


def sanitize(value: Any, *, _depth: int = 0) -> Any:
    """Recursively drop pixel payloads so analysis JSON never holds media blobs."""
    if _depth > 8:
        return "<depth>"
    if isinstance(value, dict):
        return {
            key: sanitize(item, _depth=_depth + 1)
            for key, item in value.items()
            if key not in _MEDIA_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [sanitize(item, _depth=_depth + 1) for item in value]
    if isinstance(value, str) and value.startswith("data:") and len(value) > 128:
        return "<data-uri>"
    return value
