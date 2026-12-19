"""Dispatch hCaptcha area-select challenges to the right family solver.

Families observed on the demo keys (2026):

* icons    - photo scene with faint kawaii stickers; prompt names a category.
* lines    - "click on the TWO lines that are shorter"; points on strokes.
* overlap  - "click on all cells where two lines overlap"; points on cells.
* drag     - "drag the tile where it will line up three matching shapes".

The point families share a page flow: click points, press Next, repeat on the
second scene, press Verify and wait for the token.  Drag is a single canvas
with a pointer gesture.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import random
import time
from pathlib import Path
from typing import Awaitable, Callable

import cv2
import numpy as np

from steamgen.agent.hooks import CANVAS_BOX_JS, CANVAS_PNG_JS, DUMP_JS
from steamgen.agent.humanize import human_click, human_pause

PointSolver = Callable[..., list[tuple[float, float]]]


def call_point_solver(solver: PointSolver, image: np.ndarray, prompt: str):
    """Call a solver with the prompt when its signature accepts one."""
    try:
        params = inspect.signature(solver).parameters
        accepts_prompt = "prompt" in params or len(params) >= 2
    except (TypeError, ValueError):
        accepts_prompt = False
    if accepts_prompt:
        return solver(image, prompt)
    return solver(image)


def decode_canvas(data_url: str | None) -> np.ndarray | None:
    if not data_url or "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def classify_prompt(prompt: str) -> str:
    p = (prompt or "").lower()
    if "drag" in p or "line up" in p or "lineup" in p:
        return "drag"
    if "overlap" in p or "intersect" in p:
        return "overlap"
    if "line" in p and ("short" in p or "long" in p or "thicker" in p or "thick" in p):
        return "lines"
    if "provided number" in p or ("matching" in p and "number" in p):
        return "countgrid"
    if "counts shown" in p or "according to the counts" in p:
        return "countgrid"
    return "icons"


def page_point(box: dict, cx: float, cy: float) -> tuple[float, float]:
    iw = float(box.get("iw") or 1000)
    ih = float(box.get("ih") or 940)
    sx = float(box.get("w") or 500) / iw
    sy = float(box.get("h") or 470) / ih
    return box["x"] + cx * sx, box["y"] + cy * sy


async def canvas_page_box(frame) -> dict | None:
    """Canvas rect in PAGE coordinates.

    getBoundingClientRect() inside a frame is frame-local, while Playwright
    mouse events use page coordinates. Add the iframe element's offset.
    """
    rect = await frame.evaluate(CANVAS_BOX_JS)
    if not rect:
        return None
    try:
        el = await frame.frame_element()
        outer = await el.bounding_box()
        if outer:
            rect = {**rect, "x": rect["x"] + outer["x"], "y": rect["y"] + outer["y"]}
    except Exception:
        pass
    return rect


def _canvas_has_content(img: np.ndarray | None) -> bool:
    """True when the canvas is more than the black placeholder hCaptcha shows."""
    if img is None or img.size == 0:
        return False
    return float(img.mean()) > 2.0 and float(img.std()) > 2.5


async def canvas_snapshot(
    frame, path: Path | None = None, wait_timeout: float = 12.0
) -> tuple[np.ndarray | None, dict | None]:
    """Grab the challenge canvas, waiting for its image to finish drawing.

    hCaptcha creates the canvas before the task images load, so a snapshot
    taken as soon as the challenge frame appears is entirely black.  Poll the
    pixels until something is drawn (or the timeout expires) so solvers never
    score a placeholder.
    """
    deadline = time.time() + wait_timeout
    img: np.ndarray | None = None
    while True:
        try:
            data = await frame.evaluate(CANVAS_PNG_JS)
        except Exception:
            data = None
        img = decode_canvas(data)
        if _canvas_has_content(img) or time.time() >= deadline:
            break
        try:
            await frame.page.wait_for_timeout(250)
        except Exception:
            await asyncio.sleep(0.25)
    if img is not None and path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
    box = await canvas_page_box(frame)
    return img, box


async def click_points(page, box: dict, points: list[tuple[float, float]]) -> list[list[float]]:
    # Solvers emit points in confidence order; people do not.  Randomise the
    # visit order so the click sequence does not encode the model's ranking.
    order = list(points)
    random.shuffle(order)
    clicked: list[list[float]] = []
    for cx, cy in order:
        x, y = page_point(box, cx, cy)
        await human_click(page, x, y)
        clicked.append([round(x, 1), round(y, 1)])
        await human_pause(page, 0.45, 0.95)
    return clicked


async def challenge_buttons(frame) -> list[dict]:
    """Visible button labels/classes inside a challenge frame."""
    try:
        return await frame.evaluate(
            """() => {
                const out = [];
                const nodes = document.querySelectorAll(
                    'button, [role="button"], input[type="submit"], .button-submit'
                );
                const seen = new Set();
                for (const b of nodes) {
                    if (seen.has(b)) continue;
                    seen.add(b);
                    const r = b.getBoundingClientRect();
                    const s = getComputedStyle(b);
                    if (r.width <= 1 || r.height <= 1) continue;
                    if (s.visibility === 'hidden' || s.display === 'none') continue;
                    out.push({
                        text: (b.innerText || b.textContent || b.value || '').trim().slice(0, 60),
                        cls: String(b.className || '').slice(0, 120),
                        aria: b.getAttribute('aria-label') || '',
                        disabled: !!b.disabled,
                    });
                }
                return out;
            }"""
        )
    except Exception:
        return []


async def submit_challenge(page, frame) -> str | None:
    """Click the true submit button, never hCaptcha's Skip link.

    The challenge footer often exposes both a real Next/Verify button and a
    secondary Skip button.  Selector order alone is not enough because Skip
    can carry the same ``button-submit`` class, so choose by label first.
    """
    preferred = ("next", "verify", "submit", "continue", "check", "done")
    blocked = ("skip", "cancel", "back", "close", "refresh")
    buttons = await challenge_buttons(frame)
    ordered: list[int] = []
    for want in preferred:
        for i, info in enumerate(buttons):
            text = (info.get("text") or "").strip().lower()
            if text == want or text.startswith(want + " "):
                if i not in ordered:
                    ordered.append(i)
    for i, info in enumerate(buttons):
        text = (info.get("text") or "").strip().lower()
        cls = info.get("cls") or ""
        if "button-submit" in cls and not any(word in text for word in blocked):
            if i not in ordered:
                ordered.append(i)
    for i in ordered:
        info = buttons[i]
        if info.get("disabled"):
            continue
        try:
            btn = frame.locator(
                'button, [role="button"], input[type="submit"], .button-submit'
            ).nth(i)
            bbox = await btn.bounding_box()
            if not bbox:
                continue
            await human_click(
                page,
                bbox["x"] + bbox["width"] / 2,
                bbox["y"] + bbox["height"] / 2,
            )
            return (info.get("text") or "").strip() or "submit"
        except Exception:
            continue
    return None


async def _challenge_alive(session) -> bool:
    return await session.challenge_frame() is not None


async def run_point_family(
    page,
    session,
    solver: PointSolver,
    out_dir: Path,
    prompt: str = "",
    max_pages: int = 2,
) -> dict:
    """Generic click-points / Next / Verify flow for lines, overlap and icons."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[dict] = []
    for page_idx in range(max_pages):
        frame = await session.challenge_frame()
        if frame is None:
            break
        img, box = await canvas_snapshot(frame, out_dir / f"page{page_idx}.png")
        if img is None or not box:
            break
        try:
            points = call_point_solver(solver, img, prompt)
        except Exception as exc:  # keep the attempt running so we can see the failure
            pages.append({"page": page_idx, "error": repr(exc)})
            break
        # Reading time: humans do not click the instant the canvas paints.
        await human_pause(page, 1.0, 2.3)
        clicked = await click_points(page, box, points)
        await page.wait_for_timeout(350)
        # Some tasks (count-grid) only render Next/Verify once the answer is
        # complete, so poll briefly instead of giving up on the first scan.
        buttons: list[dict] = []
        button = None
        deadline = time.time() + 3.5
        while time.time() < deadline:
            buttons = await challenge_buttons(frame)
            button = await submit_challenge(page, frame)
            if button or session.pass_event.is_set():
                break
            await page.wait_for_timeout(350)
        pages.append(
            {
                "page": page_idx,
                "points": points,
                "clicked": clicked,
                "button": button,
                "buttons": buttons,
            }
        )
        if button and button.strip().lower().startswith("next"):
            await page.wait_for_timeout(1100)
            continue
        ok = await session.wait_for_pass(timeout=6)
        return {"success": ok, "pages": pages, "family": "point"}
    ok = await session.wait_for_pass(timeout=2)
    return {"success": ok, "pages": pages, "family": "point"}


async def run_drag(page, session, out_dir: Path) -> dict:
    from steamgen.solvers.drag import solve_drag

    out_dir.mkdir(parents=True, exist_ok=True)
    frame = await session.challenge_frame()
    if frame is None:
        return {"success": False, "error": "no challenge frame", "family": "drag"}
    dump = await frame.evaluate(DUMP_JS)
    img, box = await canvas_snapshot(frame, out_dir / "drag.png")
    if img is None or not box:
        return {"success": False, "error": "no canvas", "family": "drag"}
    action = solve_drag(img, draws=(dump or {}).get("draws"))
    if not action or action.get("from") is None or action.get("to") is None:
        return {
            "success": False,
            "family": "drag",
            "error": "no drag move found",
            "board": (action or {}).get("board"),
            "spare_token": (action or {}).get("spare_token"),
        }
    fx, fy = page_point(box, *action["from"])
    tx, ty = page_point(box, *action["to"])

    # Primary: true pointer drag along the solver path.
    await page.mouse.move(fx, fy, steps=8)
    await page.mouse.down()
    await page.wait_for_timeout(120)
    path = action.get("path") or [action["from"], action["to"]]
    for cx, cy in path[1:]:
        px, py = page_point(box, cx, cy)
        await page.mouse.move(px, py, steps=18)
        await page.wait_for_timeout(30)
    await page.mouse.move(tx, ty, steps=6)
    await page.wait_for_timeout(150)
    await page.mouse.up()
    await page.wait_for_timeout(1600)

    ok = await session.wait_for_pass(timeout=4)
    result = {"success": ok, "family": "drag", "action": action, "mode": "drag"}
    if ok:
        return result

    # Fallback: click tile then click target cell (some implementations use
    # click-to-select), and the Move-pill handle variant.
    for mode, seq in (
        ("click", action.get("click_sequence")),
        ("handle", action.get("handle_sequence")),
    ):
        if not seq:
            continue
        frame = await session.challenge_frame()
        if frame is None:
            result["success"] = await session.wait_for_pass(timeout=1)
            return result
        img, box = await canvas_snapshot(frame)
        if img is None or not box:
            break
        for cx, cy in seq:
            px, py = page_point(box, cx, cy)
            await page.mouse.move(px, py, steps=5)
            await page.mouse.click(px, py, delay=90)
            await page.wait_for_timeout(500)
        # Some rounds show a Verify button after the move.
        frame = await session.challenge_frame()
        if frame is not None:
            button = await submit_challenge(page, frame)
            result.setdefault("buttons", []).append(button)
        ok = await session.wait_for_pass(timeout=4)
        result.update({"success": ok, "mode": mode})
        if ok:
            return result
    return result


async def read_prompt(session) -> tuple[str, dict]:
    prompt = ""
    setup: dict = {}
    frame = await session.challenge_frame()
    if frame is not None:
        try:
            dump = await frame.evaluate(DUMP_JS)
            setups = (dump or {}).get("setups") or []
            if setups:
                setup = json.loads(setups[0].get("data") or "{}")
                q = setup.get("requester_question") or {}
                if isinstance(q, dict):
                    prompt = str(q.get("en") or next(iter(q.values()), "") or "")
                else:
                    prompt = str(q)
        except Exception:
            pass
    if not prompt:
        try:
            prompt = await session.dom_prompt()
        except Exception:
            prompt = ""
    return prompt, setup


async def dispatch_challenge(page, session, out_dir: Path) -> dict:
    """Detect the challenge family from the prompt and solve it."""
    prompt, setup = await read_prompt(session)
    family = classify_prompt(prompt)
    base = {
        "prompt": prompt,
        "family": family,
        "config": (setup.get("request_config") or {}) if setup else {},
    }
    if family == "countgrid":
        try:
            from steamgen.solvers.countgrid import solve_count_grid
        except Exception as exc:
            return {**base, "success": False, "error": f"countgrid solver unavailable: {exc!r}"}
        return {
            **base,
            **await run_point_family(
                page, session, solve_count_grid, out_dir / "countgrid", prompt=prompt
            ),
        }
    if family == "icons":
        try:
            from steamgen.solvers.icons import solve_icons
        except Exception as exc:
            return {**base, "success": False, "error": f"icons solver unavailable: {exc!r}"}
        return {
            **base,
            **await run_point_family(
                page, session, solve_icons, out_dir / "icons", prompt=prompt
            ),
        }
    if family == "lines":
        from steamgen.solvers.lines import solve_short_lines

        return {
            **base,
            **await run_point_family(
                page, session, solve_short_lines, out_dir / "lines", prompt=prompt
            ),
        }
    if family == "overlap":
        from steamgen.solvers.overlap_grid import solve_overlap_grid

        return {
            **base,
            **await run_point_family(
                page, session, solve_overlap_grid, out_dir / "overlap", prompt=prompt
            ),
        }
    if family == "drag":
        return {**base, **await run_drag(page, session, out_dir / "drag")}
    return {**base, "success": False, "error": f"unknown family for prompt {prompt!r}"}
