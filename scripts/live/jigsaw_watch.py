"""Reroll the Steam join widget until a hexagon jigsaw board appears.

Drives the Steam client's "Create Your Account" page through its **page**
DevTools socket (``/json/list``).  That path keeps ``Runtime.evaluate`` and
``Input.dispatchMouseEvent`` available while the window stays hidden, and the
run never shows, raises, or activates the window.

Each attempt reloads the join page, fills the form, clicks the hCaptcha
checkbox, and waits for a real prompt.  hCaptcha's "Please try again" banner
is treated as a transient state while the widget retries itself.  Only the
jigsaw family is solved; with ``--allow-drag`` the chosen piece is dragged into
the hole and the challenge's **Verify** button is pressed (the board never
auto-submits), then the resulting token is reported.  The Steam join form is
never submitted.

Usage
-----
    python scripts/live/jigsaw_watch.py                 # capture-only
    python scripts/live/jigsaw_watch.py --allow-drag     # solve one piece
    python scripts/live/jigsaw_watch.py --open           # create the popup first
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402

from steamgen.cdp import CDP  # noqa: E402
from steamgen.solvers.puzzle_drag import solve_jigsaw  # noqa: E402
from steamgen.steam.join_flow import (  # noqa: E402
    EMAIL,
    OUT,
    UI_JS,
    _board_changed,
    challenge_button,
    log,
    status,
)

BROWSER = "http://127.0.0.1:8080"
JOIN_URL = "https://store.steampowered.com/join/"
HINTS = ("puzzle piece", "into the gap", "drag the matching", "drag the piece")
WATCH = OUT / "jigsaw_watch"


def _win32():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    return ctypes, wintypes, user32, kernel32


def _title(user32, hwnd: int) -> str:
    import ctypes

    buf = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, buf, 256)
    return buf.value


def _foreground(user32) -> tuple[int, str]:
    h = user32.GetForegroundWindow()
    return int(h or 0), _title(user32, int(h or 0))


def restore_foreground(hwnd: int) -> bool:
    """Give focus back to the window the user had before we opened the popup.

    Creating a window target makes Steam's CEF take the foreground.  Plain
    ``SetForegroundWindow`` is refused and ``SwitchToThisWindow`` is ignored;
    the recipe that works is restoring the window, attaching our input queue to
    both the current and the target queue, then calling ``SetForegroundWindow``.
    """
    if not hwnd:
        return False
    _ctypes, wintypes, user32, kernel32 = _win32()
    tid = kernel32.GetCurrentThreadId()
    cur = int(user32.GetForegroundWindow() or 0)
    peers = {
        user32.GetWindowThreadProcessId(wintypes.HWND(cur), None) if cur else 0,
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), None),
    }
    for peer in peers:
        if peer and peer != tid:
            user32.AttachThreadInput(tid, peer, True)
    user32.ShowWindow(wintypes.HWND(hwnd), 9)  # SW_RESTORE
    user32.SetWindowPos(
        wintypes.HWND(hwnd), 0, 0, 0, 0, 0, 0x0001 | 0x0002
    )  # HWND_TOP, NOSIZE|NOMOVE
    ok = bool(user32.SetForegroundWindow(wintypes.HWND(hwnd)))
    for peer in peers:
        if peer and peer != tid:
            user32.AttachThreadInput(tid, peer, False)
    return ok


def open_join_page() -> bool:
    """Create the join popup through the browser socket, then release focus.

    The browser target (``/json/version``) has no ``Runtime`` domain, so only
    ``Target.createTarget`` is used there.  The user's foreground window is
    captured first and restored afterwards.
    """
    _ctypes, _wintypes, user32, _kernel32 = _win32()
    before, _title_before = _foreground(user32)
    try:
        ver = requests.get(f"{BROWSER}/json/version", timeout=8).json()
        browser = CDP(ver["webSocketDebuggerUrl"])
        try:
            browser.send(
                "Target.createTarget", {"newWindow": True, "url": JOIN_URL}
            )
        finally:
            browser.close()
    except Exception as exc:  # noqa: BLE001
        log(f"could not open join page: {exc!r}")
        return False
    for _ in range(40):
        time.sleep(0.5)
        if page_ws():
            break
    time.sleep(0.8)
    ok = restore_foreground(before)
    _fg_h, fg_title = _foreground(user32)
    log(f"join popup opened; focus restored={ok} foreground={fg_title!r}")
    ensure_shown_noactivate()
    return bool(page_ws())


def ensure_shown_noactivate() -> None:
    """Restore the Steam popup without focus and push it behind everything.

    A *minimized* Chromium window stalls ``Input.dispatchMouseEvent`` for
    seconds per event (measured 5 s vs 4 ms), which makes a drag outlast the
    challenge.  ``SW_SHOWNOACTIVATE`` + ``HWND_BOTTOM`` keeps the window off
    the user's screen and out of the foreground while input flows normally.
    """
    _ctypes, wintypes, user32, _kernel32 = _win32()

    found: list[int] = []
    proc = _ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(h: int, _: int) -> bool:
        if _title(user32, h).startswith("Create Your Account"):
            found.append(h)
        return True

    user32.EnumWindows(proc(cb), 0)
    if not found:
        log("no Create Your Account window to restore")
        return
    before = _foreground(user32)
    for h in found:
        user32.ShowWindow(h, 4)  # SW_SHOWNOACTIVATE
        user32.SetWindowPos(h, 1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0200)
    after = _foreground(user32)
    log(f"window restored non-activated; foreground {after[1]!r} (was {before[1]!r})")


def record(state: dict) -> None:
    WATCH.mkdir(parents=True, exist_ok=True)
    with (WATCH / "attempts.jsonl").open("a", encoding="utf8") as fh:
        fh.write(json.dumps(state, ensure_ascii=False) + "\n")


def page_ws(url_prefix: str = "https://store.steampowered.com/join/") -> str | None:
    try:
        items = requests.get(f"{BROWSER}/json/list", timeout=8).json()
    except Exception:
        return None
    for t in items:
        if t.get("type") == "page" and (t.get("url") or "").startswith(
            url_prefix.rstrip("/")
        ):
            return t.get("webSocketDebuggerUrl")
    return None


def evalv(bs: CDP, expr: str, session_id: str | None = None):
    res = bs.send(
        "Runtime.evaluate",
        {"expression": expr, "returnByValue": True, "awaitPromise": False},
        session_id=session_id,
        timeout=10.0,
    )
    return res.get("result", {}).get("value")


def click(bs: CDP, x: float, y: float) -> None:
    for typ in ("mouseMoved", "mousePressed", "mouseReleased"):
        bs.send(
            "Input.dispatchMouseEvent",
            {"type": typ, "x": x, "y": y, "button": "left", "clickCount": 1},
        )
        time.sleep(0.04)


UI_WORDS = {
    "skip", "en", "verify", "next", "refresh", "back", "continue", "submit",
    "close", "menu", "reload",
}


def drag_piece(
    bs: CDP,
    start: tuple[float, float],
    end: tuple[float, float],
    steps: int = 16,
) -> None:
    """Press on the piece, glide it, release over the target.

    On this board the press-and-hold gesture is what lifts the piece (a clean
    click that releases on the piece does not move it), so the drop is a normal
    drag.  The settle pause before the release lets the ghost finish following
    the cursor.
    """
    from steamgen.cdp import drag_path

    path = drag_path(start, end, steps=steps, curve=0.10, jitter=0.5)

    def send(typ: str, x: float, y: float, buttons: int) -> None:
        bs.send(
            "Input.dispatchMouseEvent",
            {
                "type": typ, "x": round(x, 2), "y": round(y, 2),
                "button": "left" if buttons or typ != "mouseMoved" else "none",
                "buttons": buttons,
                **({"clickCount": 1} if typ != "mouseMoved" else {}),
            },
        )

    send("mouseMoved", *start, 0)
    time.sleep(0.08)
    send("mousePressed", *start, 1)
    time.sleep(0.07)
    for x, y in path:
        send("mouseMoved", x, y, 1)
        time.sleep(0.010)
    time.sleep(0.16)
    send("mouseReleased", *end, 0)
    time.sleep(0.12)
    send("mouseMoved", end[0] + 20, end[1] + 14, 0)


def real_prompt(text: str) -> str:
    """First meaningful sentence of the challenge DOM.

    Skips the retry banner and footer button labels; a real prompt is a full
    sentence, so short UI words and anything mentioning accessibility are
    ignored until the board finishes rendering.
    """
    for line in (text or "").splitlines():
        s = line.strip()
        low = s.lower()
        if not s or low in UI_WORDS:
            continue
        if low.startswith("please try again") or "accessibility" in low:
            continue
        if len(s) < 12:
            continue
        return s
    return ""


def reload_and_fill(bs: CDP) -> None:
    bs.send("Page.reload", {"ignoreCache": False})
    deadline = time.time() + 45
    state = None
    while time.time() < deadline:
        time.sleep(0.6)
        try:
            state = evalv(
                bs,
                "({ready:document.readyState,v:document.visibilityState,"
                "has:!!document.querySelector('#email'),"
                "gid:(document.querySelector('#captchagid')||{}).value,"
                "text:(document.body&&document.body.innerText||'').slice(0,90)})",
            )
        except Exception:
            state = None
        if state and state.get("ready") == "complete" and state.get("has"):
            break
    log("loaded " + json.dumps(state, ensure_ascii=False))

    fill = f"""(() => {{
      const set=(s,v)=>{{const e=document.querySelector(s); if(!e) return false;
        e.focus(); e.value=v;
        e.dispatchEvent(new Event('input',{{bubbles:true}}));
        e.dispatchEvent(new Event('change',{{bubbles:true}}));
        return true;}};
      const a=set('#email','{EMAIL}');
      const b=set('#reenter_email','{EMAIL}');
      const c=document.querySelector('#i_agree_check');
      if(c){{c.checked=true; c.dispatchEvent(new Event('change',{{bubbles:true}}));}}
      const s=document.querySelector('#country');
      if(s){{s.value='MA'; s.dispatchEvent(new Event('change',{{bubbles:true}}));}}
      return {{email:a,reemail:b,age:!!c,country:s?s.value:null}};
    }})()"""
    log("fill " + json.dumps(evalv(bs, fill)))


def iframe_rects(bs: CDP) -> list[dict]:
    expr = r"""(() => {
      return [...document.querySelectorAll('iframe')].map(e => {
        const b = e.getBoundingClientRect();
        return {src:(e.src||'').slice(0,80), x:b.x, y:b.y, w:b.width, h:b.height};
      }).filter(r => r.w > 20 && r.h > 20);
    })()"""
    try:
        return evalv(bs, expr) or []
    except Exception:
        return []


def checkbox_box(bs: CDP) -> dict | None:
    for _ in range(24):
        time.sleep(0.5)
        for r in iframe_rects(bs):
            if 280 <= r["w"] <= 330 and 60 <= r["h"] <= 95 and r["y"] >= 0:
                return r
    return None


def token(bs: CDP) -> tuple[str, str]:
    state = evalv(
        bs,
        r"""(() => {
          const e=document.querySelector('textarea[name="h-captcha-response"]');
          let r='';
          try { if (window.hcaptcha) r = hcaptcha.getResponse() || ''; } catch(_) {}
          const g=document.querySelector('#captchagid');
          return {t:e?e.value:'', r, gid:g?g.value:''};
        })()""",
    ) or {}
    tok = max((state.get("t") or "", state.get("r") or ""), key=len)
    return tok, (state.get("gid") or "")


def challenge_targets(bs: CDP) -> list[dict]:
    try:
        infos = bs.send("Target.getTargets")["targetInfos"]
    except Exception:
        return []
    return [
        t for t in infos if t.get("type") == "iframe"
        and "#frame=challenge" in (t.get("url") or "")
    ]


def attach(bs: CDP, target_id: str) -> str | None:
    try:
        sid = bs.send(
            "Target.attachToTarget", {"targetId": target_id, "flatten": True}
        )["sessionId"]
        bs.send("Runtime.enable", session_id=sid)
        return sid
    except Exception:
        return None


def challenge_info(bs: CDP, cache: dict[str, str]) -> tuple[str | None, dict | None, dict | None]:
    """Inspect the newest challenge iframe; reuses attached sessions."""
    target = None
    for t in reversed(challenge_targets(bs)):
        tid = t["targetId"]
        sid = cache.get(tid) or attach(bs, tid)
        if not sid:
            continue
        cache[tid] = sid
        try:
            info = evalv(bs, UI_JS, sid)
        except Exception:
            cache.pop(tid, None)
            continue
        if info:
            target = t
            return sid, info, t
    return None, None, None


# Largest canvas, so the bitmap always matches the canvas rect used for drag
# coordinates (the challenge can stack a background canvas under the board).
CANVAS_JS = (
    "(()=>{const cs=[...document.querySelectorAll('canvas')];"
    "if(!cs.length) return '';"
    "cs.sort((a,b)=>b.clientWidth*b.clientHeight-a.clientWidth*a.clientHeight);"
    "return cs[0].toDataURL('image/png');})()"
)


CANVAS_FIRST_JS = (
    "(()=>{const c=document.querySelector('canvas');"
    "return c?c.toDataURL('image/png'):'';})()"
)


def challenge_canvas(
    bs: CDP, sid: str, out_dir: Path, js: str = CANVAS_JS
) -> np.ndarray | None:
    try:
        data = evalv(bs, js, sid)
    except Exception:
        return None
    if not isinstance(data, str) or not data.startswith("data:image/png;base64,"):
        return None
    raw = base64.b64decode(data.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "board.png"), img)
    return img


def run_attempt(bs: CDP, allow_drag: bool, force_piece: int | None = None) -> dict:
    out_dir = WATCH / "boards"
    reload_and_fill(bs)
    box = checkbox_box(bs)
    if not box:
        return {"prompt": "no_checkbox"}
    log(f"checkbox at ({box['x']:.0f},{box['y']:.0f}) {box['w']:.0f}x{box['h']:.0f}")
    click(bs, box["x"] + 31, box["y"] + 38)

    cache: dict[str, str] = {}
    info = None
    sid = None
    first = ""
    transient = 0
    for _ in range(30):
        time.sleep(0.65)
        tok, gid = token(bs)
        if len(tok) > 100:
            return {"prompt": "auto_pass", "token": tok, "gid": gid}
        sid, info, _ = challenge_info(bs, cache)
        if info:
            first = real_prompt(info.get("text") or "")
            if first:
                break
            transient += 1
            if transient == 3:
                log("challenge in retry state; waiting for it to recover")
    if not info:
        return {"prompt": "no_challenge"}
    if not first:
        return {"prompt": "try_again", "transient": transient}

    state = {"prompt": first}
    if not any(h in first.lower() for h in HINTS):
        return state

    # The prompt text renders before the canvas is painted; a single capture
    # yields a blank (uniform) 1000x940 bitmap.  Wait for real content and also
    # try the first canvas in case the biggest one is a background layer.
    img = None
    plan = None
    for _ in range(16):
        for js in (CANVAS_JS, CANVAS_FIRST_JS):
            cand = challenge_canvas(bs, sid, out_dir, js)
            if cand is None:
                continue
            img = cand
            if float(cand.std()) < 6.0:
                continue
            plan = solve_jigsaw(cand)
            if plan is not None:
                break
        if plan is not None:
            break
        time.sleep(0.45)
    if plan is None:
        if img is None:
            return {**state, "error": "no_canvas"}
        return {
            **state, "error": "not_jigsaw",
            "canvas_std": round(float(img.std()), 2),
        }
    forced = force_piece is not None and 0 <= force_piece < len(plan.pieces)
    if forced:
        plan.best_index = int(force_piece)
        plan.confidence = 1.0
    details = {
        "prompt": first,
        "canvas": [img.shape[1], img.shape[0]],
        "best_index": plan.best_index,
        "confidence": round(plan.confidence, 3),
        "ok": plan.ok,
        "forced": forced,
        "gap_center": [round(v, 1) for v in plan.gap_center],
        "gap_box": list(plan.gap_box),
        "pieces": [
            {"box": list(p.box), "score": round(p.score, 2),
             "median": round(p.median, 2), "rotation": p.rotation}
            for p in plan.pieces
        ],
    }
    if not plan.ok:
        return {**state, "plan": details}
    details["start"] = [round(v, 1) for v in plan.start]

    rect = None
    for r in iframe_rects(bs):
        if r["w"] >= 480 and r["h"] >= 480:
            rect = r
            break
    if rect is None:
        return {**state, "error": "challenge_rect_missing", "plan": details}
    details["challenge_rect"] = {k: round(rect[k], 1) for k in ("x", "y", "w", "h")}

    # The canvas does not fill the challenge iframe (500x470 CSS inside a
    # 520x570 frame), so the drag point is iframe + canvas rect + canvas px
    # divided by the per-axis backing-store scale.
    cv = None
    for c in info.get("canvases") or []:
        r = c.get("r") or {}
        if r.get("w", 0) < 420 or r.get("h", 0) < 380:
            continue
        if cv is None or r["w"] * r["h"] > (
            cv["r"]["w"] * cv["r"]["h"]
        ):
            cv = c
    if cv is None:
        return {**state, "error": "canvas_rect_missing", "plan": details}
    cr = cv["r"]
    page = {
        "x": rect["x"] + cr["x"],
        "y": rect["y"] + cr["y"],
        "w": cr["w"],
        "h": cr["h"],
    }
    kx = img.shape[1] / max(1.0, page["w"])
    ky = img.shape[0] / max(1.0, page["h"])
    sx = page["x"] + plan.start[0] / kx
    sy = page["y"] + plan.start[1] / ky
    ex = page["x"] + plan.gap_center[0] / kx
    ey = page["y"] + plan.gap_center[1] / ky
    details["canvas_page"] = {k: round(page[k], 1) for k in ("x", "y", "w", "h")}
    details["drag"] = {
        "from": [round(sx, 1), round(sy, 1)],
        "to": [round(ex, 1), round(ey, 1)],
        "scale": [round(kx, 3), round(ky, 3)],
    }
    log("jigsaw plan " + json.dumps(details, ensure_ascii=False)[:500])
    if not allow_drag:
        return {**state, "plan": details, "dragged": False}

    # The board does not auto-submit.  The footer button is the placement
    # signal: it reads "Skip" while no piece is down, switches to "Verify"
    # once the drop registers, and must be pressed to submit the answer.
    drags: list[dict] = []
    tok = gid = ""

    def wait_token(sec: float) -> str:
        nonlocal gid
        t0 = time.time()
        got = ""
        while time.time() - t0 < sec:
            got, gid = token(bs)
            if len(got) > 100:
                return got
            time.sleep(0.3)
        return got

    order = [plan.best_index] + [
        i for i in range(len(plan.pieces)) if i != plan.best_index
    ]
    for idx in order:
        pc = plan.pieces[idx]
        dx = page["x"] + pc.center[0] / kx
        dy = page["y"] + pc.center[1] / ky
        drag_piece(bs, (dx, dy), (ex, ey))
        log(f"dragged piece {idx} {[round(dx,1), round(dy,1)]} -> "
            f"{[round(ex,1), round(ey,1)]}")
        time.sleep(0.35)
        btn = challenge_button(bs, sid)
        label = (btn or {}).get("label", "")
        drags.append({"piece": idx, "button": label})
        if label.lower() != "verify":
            # Nothing registered: try the other tray piece.
            time.sleep(0.25)
            continue
        bx = rect["x"] + btn["x"]
        by = rect["y"] + btn["y"]
        click(bs, bx, by)
        log(f"clicked Verify at ({bx:.1f},{by:.1f})")
        tok = wait_token(2.5)
        break
    details["drags"] = drags
    time.sleep(1.0)
    after_path = out_dir / "after" / "board.png"
    if after_path.exists():
        try:
            after_path.unlink()
        except OSError:
            pass
    after = challenge_canvas(bs, sid, out_dir / "after")
    # After a successful solve the challenge frame closes, so there is no
    # board to compare; the token is the real success signal.
    advanced = _board_changed(img, after) if after is not None else None
    tray_diff = glob_diff = None
    if img is not None and after is not None and img.shape == after.shape:
        tray = int(after.shape[1] * 0.3)
        tray_diff = float(
            np.abs(
                after[:, :tray].astype(np.int16) - img[:, :tray].astype(np.int16)
            ).mean()
        )
        glob_diff = float(
            np.abs(after.astype(np.int16) - img.astype(np.int16)).mean()
        )
    if len(tok) <= 100:
        deadline = time.time() + 8
        while time.time() < deadline:
            tok, gid = token(bs)
            if len(tok) > 100:
                break
            time.sleep(0.5)
    post_text = ""
    try:
        post = evalv(bs, UI_JS, sid) or {}
        post_text = (post.get("text") or "").strip()
    except Exception:
        post_text = ""
    log("post-drag text: " + repr(post_text.splitlines()[:2]))
    return {
        **state, "plan": details, "dragged": True, "advanced": advanced,
        "tray_diff": None if tray_diff is None else round(tray_diff, 1),
        "glob_diff": None if glob_diff is None else round(glob_diff, 1),
        "post_text": post_text[:200],
        "solved": len(tok) > 100,
        "token": tok if len(tok) > 100 else "", "gid": gid,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", type=int, default=20)
    ap.add_argument("--allow-drag", action="store_true")
    ap.add_argument(
        "--piece", type=int, default=None,
        help="force this tray piece index instead of the solver's choice",
    )
    ap.add_argument("--log", type=Path, help="append stdout/stderr to this file")
    ap.add_argument(
        "--open", action="store_true",
        help="create the join popup if no page exists, then hand focus back",
    )
    args = ap.parse_args(argv)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        fh = args.log.open("a", buffering=1, encoding="utf8")
        sys.stdout = fh
        sys.stderr = fh
        print(f"--- watcher start {time.strftime('%Y-%m-%d %H:%M:%S')} ---")
    WATCH.mkdir(parents=True, exist_ok=True)

    ws = page_ws()
    if not ws and args.open:
        if not open_join_page():
            log("could not open the join page")
            return 2
        ws = page_ws()
    if not ws:
        log("no Create Your Account page; pass --open to create it")
        return 2
    ensure_shown_noactivate()
    bs = CDP(ws)
    try:
        bs.send("Runtime.enable")
        # Steam's CEF keeps the popup "hidden" natively; these CDP-only
        # emulations make the page visible and focused without touching the OS
        # window or the user's foreground app.
        for method, params in (
            ("Page.enable", {}),
            ("Page.setWebLifecycleState", {"state": "active"}),
            ("Emulation.setFocusEmulationEnabled", {"enabled": True}),
        ):
            try:
                bs.send(method, params)
            except Exception:
                pass
        for attempt in range(1, max(1, args.attempts) + 1):
            status(phase="jigsaw_watch", attempt=attempt)
            try:
                result = run_attempt(bs, args.allow_drag, args.piece)
            except Exception as exc:  # noqa: BLE001
                result = {"prompt": "error", "error": repr(exc)[:200]}
            result["attempt"] = attempt
            result["ts"] = time.strftime("%H:%M:%S")
            log(f"attempt {attempt}: {result.get('prompt')!r}"
                + (f" ({result['error']})" if result.get("error") else ""))
            record(result)
            if result.get("prompt") == "auto_pass":
                (WATCH / "result.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
                )
                log(f"auto token len={len(result.get('token') or '')} (not submitting)")
                return 0
            # A blank canvas is a repaint race, not an unsupported board: keep
            # rerolling unless the captured frame really was painted.
            painted = float(result.get("canvas_std") or 0.0) >= 6.0
            plan = result.get("plan") or {}
            # With a drag enabled, an inconclusive plan is not worth an answer
            # attempt: a coin-flip piece only burns the board, and rerolling is
            # cheaper.  Capture-only runs still report it.
            terminal = (
                bool(result.get("token"))
                or (
                    result.get("plan") is not None
                    and (plan.get("ok") or not args.allow_drag)
                )
                or (
                    result.get("error") == "not_jigsaw"
                    and painted
                    and not args.allow_drag
                )
            )
            if terminal:
                (WATCH / "result.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
                )
                if result.get("token"):
                    log(f"jigsaw token len={len(result['token'])} (not submitting)")
                log("jigsaw result saved")
                return 0 if not result.get("error") else 1
            # Space out reloads: retry states mean hCaptcha is throttling.
            delay = random.uniform(1.5, 3.0)
            if result.get("prompt") == "try_again":
                delay = random.uniform(5.0, 9.0)
            time.sleep(delay)
        log(f"no jigsaw in {args.attempts} attempts")
        return 3
    finally:
        bs.close()


if __name__ == "__main__":
    raise SystemExit(main())
