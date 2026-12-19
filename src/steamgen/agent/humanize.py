"""Human-like pointer and typing helpers for live hCaptcha runs.

hCaptcha Enterprise scores interaction telemetry, not just the answer.  A
correct solve built from instant teleports and uniform timings can still earn
a token that the site's server rejects.  These helpers produce curved paths
with per-step delays, hover-before-click, and non-uniform typing cadence.
"""

from __future__ import annotations

import asyncio
import math
import random

from playwright.async_api import Page

_cursor: dict[int, tuple[float, float]] = {}


def _ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


async def human_pause(page: Page, lo: float = 0.15, hi: float = 0.45) -> None:
    await page.wait_for_timeout(random.uniform(lo, hi) * 1000.0)


async def human_move(
    page: Page, x: float, y: float, *, speed: float = 1.0
) -> None:
    """Glide the pointer to (x, y) along a slightly curved, timed path."""
    key = id(page)
    start = _cursor.get(key)
    if start is None:
        viewport = page.viewport_size or {"width": 1280, "height": 900}
        start = (
            viewport["width"] * random.uniform(0.35, 0.65),
            viewport["height"] * random.uniform(0.35, 0.60),
        )
    sx, sy = start
    dx, dy = x - sx, y - sy
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        await page.mouse.move(x, y)
        _cursor[key] = (x, y)
        return

    nx, ny = -dy / dist, dx / dist
    bend = random.uniform(-0.16, 0.16) * dist
    c1 = (sx + dx * 0.33 + nx * bend, sy + dy * 0.33 + ny * bend)
    c2 = (sx + dx * 0.66 - nx * bend, sy + dy * 0.66 - ny * bend)
    steps = int(max(12, min(46, dist / random.uniform(7.0, 12.0))))
    for i in range(1, steps + 1):
        t = _ease(i / steps)
        mt = 1.0 - t
        px = (
            mt**3 * sx
            + 3 * mt * mt * t * c1[0]
            + 3 * mt * t * t * c2[0]
            + t**3 * x
        )
        py = (
            mt**3 * sy
            + 3 * mt * mt * t * c1[1]
            + 3 * mt * t * t * c2[1]
            + t**3 * y
        )
        await page.mouse.move(
            px + random.uniform(-0.7, 0.7), py + random.uniform(-0.7, 0.7)
        )
        _cursor[key] = (px, py)
        await asyncio.sleep(random.uniform(0.006, 0.018) * speed)
    await page.mouse.move(x, y)
    _cursor[key] = (x, y)


async def human_click(
    page: Page,
    x: float,
    y: float,
    *,
    hover: tuple[float, float] = (0.08, 0.26),
    press: tuple[float, float] = (0.06, 0.16),
    settle: tuple[float, float] = (0.08, 0.22),
) -> None:
    await human_move(page, x, y)
    await page.wait_for_timeout(random.uniform(*hover) * 1000.0)
    await page.mouse.down()
    await page.wait_for_timeout(random.uniform(*press) * 1000.0)
    await page.mouse.up()
    await page.wait_for_timeout(random.uniform(*settle) * 1000.0)


async def human_click_locator(page: Page, locator) -> bool:
    try:
        box = await locator.bounding_box()
    except Exception:
        return False
    if not box:
        return False
    x = box["x"] + box["width"] * random.uniform(0.36, 0.64)
    y = box["y"] + box["height"] * random.uniform(0.36, 0.64)
    await human_click(page, x, y)
    return True


async def human_type(page: Page, locator, text: str, *, wpm: float = 260.0) -> None:
    """Click a field and type with a human-ish but brisk cadence."""
    await human_click_locator(page, locator)
    await human_pause(page, 0.12, 0.30)
    base = 60.0 / max(wpm, 60.0)
    for ch in text:
        await locator.press_sequentially(ch, delay=0)
        delay = random.uniform(base * 0.55, base * 1.7)
        if ch in "._-@":
            delay += random.uniform(0.03, 0.09)
        if random.random() < 0.03:
            delay += random.uniform(0.15, 0.4)
        await page.wait_for_timeout(delay * 1000.0)
