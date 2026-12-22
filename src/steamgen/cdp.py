"""Minimal synchronous Chrome DevTools Protocol client.

Steam's client runs hCaptcha in out-of-process iframes, so the normal page
JavaScript cannot see the challenge DOM.  The client exposes a CDP endpoint
(``http://127.0.0.1:8080`` by default); we attach to individual targets over a
WebSocket and drive them with ``Runtime.evaluate`` / ``Input.dispatch*``.

No window activation and no OS-level input are used: only CDP events, so the
agent can work while the game/window stays backgrounded.

Example
-------
>>> from steamgen.cdp import connect, find_target
>>> target = find_target("#frame=challenge")
>>> cdp = connect(target)
>>> cdp.eval("document.title")
"""

from __future__ import annotations

import json
import math
import random
import time
from typing import Any

import requests
from websockets.sync.client import connect as _ws_connect

DEBUG_BASE = "http://127.0.0.1:8080"

__all__ = [
    "CDP",
    "DEBUG_BASE",
    "connect",
    "drag_path",
    "find_target",
    "target_list",
    "version_info",
]


def _ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def drag_path(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    steps: int | None = None,
    curve: float = 0.16,
    jitter: float = 0.7,
    rng: random.Random | None = None,
) -> list[tuple[float, float]]:
    """Return a curved, jittered point path from ``start`` to ``end``.

    The final point is exact.  The first point lies on the curve close to
    ``start`` (the press point is sent separately, so no point needs to repeat
    it).  Intermediate points follow a cubic Bezier whose control points are
    offset perpendicular to the straight line.  ``curve`` is the bend as a
    fraction of the distance; ``jitter`` is in CSS pixels.
    """
    rng = rng or random.Random()
    sx, sy = start
    ex, ey = end
    dx, dy = ex - sx, ey - sy
    dist = math.hypot(dx, dy)
    if steps is None:
        steps = int(max(12, min(46, dist / rng.uniform(7.0, 12.0))))
    steps = max(2, int(steps))
    if dist < 1.0:
        return [(sx, sy), (ex, ey)]

    nx, ny = -dy / dist, dx / dist
    bend = rng.uniform(-curve, curve) * dist
    c1 = (sx + dx * 0.33 + nx * bend, sy + dy * 0.33 + ny * bend)
    c2 = (sx + dx * 0.66 - nx * bend, sy + dy * 0.66 - ny * bend)

    path: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = _ease(i / steps)
        mt = 1.0 - t
        px = (
            mt**3 * sx
            + 3 * mt * mt * t * c1[0]
            + 3 * mt * t * t * c2[0]
            + t**3 * ex
        )
        py = (
            mt**3 * sy
            + 3 * mt * mt * t * c1[1]
            + 3 * mt * t * t * c2[1]
            + t**3 * ey
        )
        if i < steps:
            px += rng.uniform(-jitter, jitter)
            py += rng.uniform(-jitter, jitter)
        path.append((round(px, 2), round(py, 2)))
    path[-1] = (round(ex, 2), round(ey, 2))
    return path


class CDP:
    """One WebSocket connection to a single CDP target."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        # Disable client-side keepalive pings: the sync client only services
        # them while recv() is running, so an idle CDP connection (e.g. while
        # waiting on another browser) would self-close with "keepalive ping
        # timeout".  CDP itself does not require pings.
        self.ws = _ws_connect(
            ws_url,
            open_timeout=timeout,
            close_timeout=5,
            max_size=64 * 1024 * 1024,
            ping_interval=None,
            ping_timeout=None,
        )
        self.next_id = 1
        self.events: list[dict[str, Any]] = []

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass

    # ``with CDP(url) as cdp:`` support ------------------------------------
    def __enter__(self) -> "CDP":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 20.0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        msg_id = self.next_id
        self.next_id += 1
        payload: dict[str, Any] = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        if session_id:
            payload["sessionId"] = session_id
        self.ws.send(json.dumps(payload))
        deadline = time.time() + timeout
        while time.time() < deadline:
            raw = self.ws.recv(timeout=max(0.1, deadline - time.time()))
            data = json.loads(raw)
            if data.get("id") == msg_id:
                if "error" in data:
                    raise RuntimeError(f"CDP {method} failed: {data['error']}")
                return data.get("result", {})
            if "method" in data:
                self.events.append(data)
        raise TimeoutError(f"CDP {method} timed out")

    def eval(
        self,
        expression: str,
        await_promise: bool = False,
        return_by_value: bool = True,
    ) -> Any:
        result = self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": await_promise,
                "returnByValue": return_by_value,
                "userGesture": False,
            },
        )
        return result.get("result", {}).get("value")

    def screenshot(self, **clip: float) -> bytes:
        """Capture the target (optionally clipped) as PNG bytes."""
        import base64

        params: dict[str, Any] = {"format": "png"}
        if clip:
            params["clip"] = {**clip, "scale": clip.get("scale", 1)}
        shot = self.send("Page.captureScreenshot", params, timeout=15.0)
        return base64.b64decode(shot["data"])

    # -- pointer input -----------------------------------------------------
    def drag(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        steps: int | None = None,
        curve: float = 0.16,
        jitter: float = 0.7,
        hover: float = 0.10,
        press: float = 0.07,
        step_delay: tuple[float, float] = (0.006, 0.016),
        session_id: str | None = None,
        rng: random.Random | None = None,
    ) -> list[tuple[float, float]]:
        """Drag with trusted CDP mouse input and return the path taken.

        Emits ``mouseMoved`` to the start, ``mousePressed`` with
        ``buttons=1``, an interpolated ``mouseMoved`` path, then
        ``mouseReleased`` at the end.  Coordinates are viewport CSS pixels of
        the attached target; add the challenge iframe offset first.

        The sequence mirrors what a real pointer does on hCaptcha's drag
        boards.  NopeCHA's extension adds an extra press/release at the start
        (click-to-pick mode); pass ``press=0`` and send a click first if that
        fallback is ever needed.
        """
        rng = rng or random.Random()
        path = drag_path(
            start, end, steps=steps, curve=curve, jitter=jitter, rng=rng
        )
        sx, sy = start
        ex, ey = end

        def move(x: float, y: float, buttons: int) -> None:
            self.send(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": x,
                    "y": y,
                    "button": "left" if buttons else "none",
                    "buttons": buttons,
                },
                session_id=session_id,
            )

        move(round(sx, 2), round(sy, 2), 0)
        if hover > 0:
            time.sleep(hover)

        self.send(
            "Input.dispatchMouseEvent",
            {
                "type": "mousePressed",
                "x": round(sx, 2),
                "y": round(sy, 2),
                "button": "left",
                "buttons": 1,
                "clickCount": 1,
            },
            session_id=session_id,
        )
        if press > 0:
            time.sleep(press)

        lo, hi = step_delay
        for x, y in path:
            move(x, y, 1)
            if hi > 0:
                time.sleep(rng.uniform(lo, hi))

        self.send(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseReleased",
                "x": round(ex, 2),
                "y": round(ey, 2),
                "button": "left",
                "buttons": 0,
                "clickCount": 1,
            },
            session_id=session_id,
        )
        return path


def version_info(base: str = DEBUG_BASE) -> dict[str, Any]:
    resp = requests.get(f"{base}/json/version", timeout=10)
    resp.raise_for_status()
    return resp.json()


def target_list(base: str = DEBUG_BASE) -> list[dict[str, Any]]:
    resp = requests.get(f"{base}/json/list", timeout=10)
    resp.raise_for_status()
    return resp.json()


def find_target(
    *needles: str, kind: str | None = None, base: str = DEBUG_BASE
) -> dict[str, Any] | None:
    """Return the first target whose URL contains every needle."""
    for target in target_list(base):
        url = target.get("url", "") or ""
        if kind and target.get("type") != kind:
            continue
        if all(needle in url for needle in needles):
            return target
    return None


def connect(target: dict[str, Any] | str, timeout: float = 15.0) -> CDP:
    """Connect to a target dict (from :func:`find_target`) or a WS URL string."""
    url = target if isinstance(target, str) else target["webSocketDebuggerUrl"]
    return CDP(url, timeout=timeout)


if __name__ == "__main__":  # tiny CLI: python -m steamgen.cdp
    import sys

    targets = target_list()
    if not targets:
        print("no targets")
        sys.exit(2)
    for t in targets:
        print(f"{t.get('type'):9} {t.get('id')}  {(t.get('url') or '')[:110]}")
