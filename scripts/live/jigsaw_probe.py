"""Step-by-step probe of the live hCaptcha jigsaw drag interaction.

The batch watcher can only tell us "the board did not advance".  This script
walks the gesture in slow motion and captures the canvas after every step, so
the real interaction model is visible:

* does pressing on a tray piece lift it;
* does the piece follow the cursor while ``buttons=1``;
* does the mouse wheel rotate it;
* what does the canvas show after the release over the gap.

It ends by returning the piece to the tray, so a run does not consume the
challenge, and its final glide/release only *places* the piece — the answer is
submitted by the challenge's own **Verify** button, which this probe never
presses.  The batch watcher (`jigsaw_watch.py`) is the tool that presses it.

Usage
-----
    python scripts/live/jigsaw_probe.py --log artifacts/.../probe.log
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "live") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "live"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import jigsaw_watch as W  # noqa: E402
from steamgen.cdp import CDP  # noqa: E402
from steamgen.solvers.puzzle_drag import solve_jigsaw  # noqa: E402

PROBE = W.WATCH / "probe"


class Probe:
    def __init__(self, bs: CDP, sid: str) -> None:
        self.bs = bs
        self.sid = sid
        self.step = 0

    # -- input ---------------------------------------------------------
    def send(self, typ: str, x: float, y: float, buttons: int = 0) -> None:
        event: dict = {
            "type": typ,
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "button": "left" if buttons or typ != "mouseMoved" else "none",
            "buttons": buttons,
        }
        if typ in ("mousePressed", "mouseReleased"):
            event["clickCount"] = 1
        self.bs.send("Input.dispatchMouseEvent", event)

    def wheel(self, x: float, y: float, dy: int) -> None:
        self.bs.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseWheel", "x": round(x, 2), "y": round(y, 2),
             "deltaX": 0, "deltaY": dy},
        )

    # -- observation ---------------------------------------------------
    def text(self) -> str:
        try:
            info = W.evalv(self.bs, W.UI_JS, self.sid) or {}
        except Exception:
            return ""
        return (info.get("text") or "").strip().replace("\n", " | ")[:160]

    def shot(self, name: str) -> np.ndarray | None:
        self.step += 1
        out = PROBE / name
        img = W.challenge_canvas(self.bs, self.sid, out, W.CANVAS_JS)
        label = f"{self.step:02d} {name}"
        if img is None:
            W.log(f"{label}: capture failed; text={self.text()!r}")
            return None
        W.log(f"{label}: {img.shape[1]}x{img.shape[0]} std={img.std():.1f} "
              f"text={self.text()!r}")
        return img


def get_board(bs: CDP, tries: int = 10) -> tuple[dict, str] | None:
    """Reroll until a jigsaw board is live; return its plan details + sid."""
    for attempt in range(1, tries + 1):
        res = W.run_attempt(bs, allow_drag=False)
        plan = res.get("plan")
        if plan:
            W.log(f"board ready on try {attempt}")
            cache: dict[str, str] = {}
            sid, info, _ = W.challenge_info(bs, cache)
            if sid:
                return plan, sid
            return plan, ""
        W.log(f"try {attempt}: {res.get('prompt')!r} "
              + (f"({res.get('error')})" if res.get("error") else ""))
        time.sleep(2.5)
    return None


def region_diff(a: np.ndarray | None, b: np.ndarray | None,
                box: tuple[int, int, int, int] | None = None) -> tuple[float, float]:
    """(difference in the tray strip, difference in ``box``) between frames."""
    if a is None or b is None or a.shape != b.shape:
        return (-1.0, -1.0)
    tray = int(a.shape[1] * 0.3)
    d_tray = float(np.abs(a[:, :tray].astype(np.int16)
                         - b[:, :tray].astype(np.int16)).mean())
    if box is None:
        return (d_tray, float("nan"))
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(a.shape[1], x + w), min(a.shape[0], y + h)
    d_box = float(np.abs(a[y0:y1, x0:x1].astype(np.int16)
                         - b[y0:y1, x0:x1].astype(np.int16)).mean())
    return (d_tray, d_box)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, help="append stdout/stderr here")
    ap.add_argument("--piece", type=int, default=None)
    args = ap.parse_args(argv)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        fh = args.log.open("a", buffering=1, encoding="utf8")
        sys.stdout = fh
        sys.stderr = fh
        print(f"--- probe start {time.strftime('%Y-%m-%d %H:%M:%S')} ---")

    ws = W.page_ws()
    if not ws:
        W.log("no Create Your Account page")
        return 2
    W.ensure_shown_noactivate()
    bs = CDP(ws)
    try:
        bs.send("Runtime.enable")
        for method, params in (
            ("Page.enable", {}),
            ("Page.setWebLifecycleState", {"state": "active"}),
            ("Emulation.setFocusEmulationEnabled", {"enabled": True}),
        ):
            try:
                bs.send(method, params)
            except Exception:
                pass

        got = get_board(bs)
        if not got:
            W.log("no jigsaw board")
            return 3
        details, sid = got
        img = cv2.imread(str(W.WATCH / "boards" / "board.png"))
        plan = solve_jigsaw(img) if img is not None else None
        if plan is None:
            W.log("saved board does not solve")
            return 4
        idx = args.piece if args.piece is not None else plan.best_index
        idx = max(0, min(idx, len(plan.pieces) - 1))
        piece = plan.pieces[idx]
        page = details["canvas_page"]
        kx = img.shape[1] / page["w"]
        ky = img.shape[0] / page["h"]
        px = lambda cx: page["x"] + cx / kx  # noqa: E731
        py = lambda cy: page["y"] + cy / ky  # noqa: E731
        sx, sy = px(piece.center[0]), py(piece.center[1])
        gx, gy = px(plan.gap_center[0]), py(plan.gap_center[1])
        W.log(f"piece {idx} at ({sx:.1f},{sy:.1f}) gap at ({gx:.1f},{gy:.1f}) "
              f"rot={piece.rotation}")

        probe = Probe(bs, sid)
        base = probe.shot("s00_base")

        # --- phase A: pick, move, rotate, and put it back ---------------
        probe.send("mouseMoved", sx, sy, 0)
        time.sleep(0.15)
        a1 = probe.shot("s01_hover")

        probe.send("mousePressed", sx, sy, 1)
        time.sleep(0.30)
        a2 = probe.shot("s02_pressed")

        probe.send("mouseMoved", sx + 30, sy, 1)
        time.sleep(0.12)
        probe.send("mouseMoved", sx + 55, sy - 10, 1)
        time.sleep(0.25)
        a3 = probe.shot("s03_moved_55")

        for dy in (-120, -120, -120):
            probe.wheel(sx + 55, sy - 10, dy)
            time.sleep(0.12)
        time.sleep(0.25)
        a4 = probe.shot("s04_wheel_neg")

        for dy in (120, 120, 120, 120, 120, 120):
            probe.wheel(sx + 55, sy - 10, dy)
            time.sleep(0.10)
        time.sleep(0.30)
        a5 = probe.shot("s05_wheel_pos")

        # Back over the tray, then release: no answer, the piece should return.
        probe.send("mouseMoved", sx, sy, 1)
        time.sleep(0.15)
        probe.send("mouseReleased", sx, sy, 0)
        time.sleep(0.45)
        a6 = probe.shot("s06_returned")

        W.log("diffs vs base: "
              f"hover={region_diff(base, a1)} "
              f"pressed={region_diff(base, a2)} "
              f"moved={region_diff(base, a3)} "
              f"wheel-={region_diff(base, a4)} "
              f"wheel+={region_diff(base, a5)} "
              f"returned={region_diff(base, a6)}")

        # --- phase B: the answer attempt ---------------------------------
        probe.send("mouseMoved", sx, sy, 0)
        time.sleep(0.12)
        probe.send("mousePressed", sx, sy, 1)
        time.sleep(0.10)
        n = 18
        for i in range(1, n + 1):
            t = i / n
            x = sx + (gx - sx) * t + 14 * np.sin(np.pi * t)
            y = sy + (gy - sy) * t - 8 * np.sin(np.pi * t)
            probe.send("mouseMoved", x, y, 1)
            time.sleep(0.012)
        time.sleep(0.20)
        probe.shot("s07_at_gap")
        probe.send("mouseReleased", gx, gy, 0)
        time.sleep(0.45)
        probe.shot("s08_released")
        time.sleep(0.9)
        probe.shot("s09_after")
        probe.send("mouseMoved", gx + 26, gy + 16, 0)

        tok = ""
        deadline = time.time() + 6
        while time.time() < deadline:
            tok, _ = W.token(bs)
            if len(tok) > 100:
                break
            time.sleep(0.4)
        W.log(f"final text={probe.text()!r} token_len={len(tok)}")
        (PROBE / "probe_result.json").write_text(
            json.dumps({
                "piece": idx, "rotation": piece.rotation,
                "scores": [round(p.score, 2) for p in plan.pieces],
                "from": [round(sx, 1), round(sy, 1)],
                "gap": [round(gx, 1), round(gy, 1)],
                "token": len(tok) > 100,
                "text": probe.text(),
            }, indent=2, ensure_ascii=False),
            encoding="utf8",
        )
        return 0
    finally:
        bs.close()


if __name__ == "__main__":
    raise SystemExit(main())
