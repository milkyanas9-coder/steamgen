"""Live Steam-client hCaptcha flow (CDP only, no window activation).

Handles three families:

* electricity point boards (520x570 widget, 1-2 pages),
* "instruments that have strings" 3x3 grids, and
* hexagonal jigsaw drag boards ("Drag the matching puzzle piece...").

Modes
-----
--self-test   classify the 9 saved instrument tiles and print the selection.
(default)     reload the Steam join page, open exactly one challenge, solve it,
              and save a fresh token to last_token.json.  It does NOT submit.
--allow-drag  let the jigsaw family actually move its piece (default: capture
              the board, report the plan, and stop).
--submit      additionally submit the join form once when a fresh token exists.

No window activation and no OS input: CDP Input events plus a no-activate
ShowWindow/SetWindowPos only.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import re
import sys
import time
from contextvars import ContextVar
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
import requests

from steamgen.cdp import CDP
from steamgen.mail.duck import DuckAliasError
from steamgen.paths import ROOT
from steamgen.solvers.puzzle_drag import solve_jigsaw
from steamgen.steam import http_signup

OUT = ROOT / "artifacts" / "runs" / "steam_client_probe"
BROWSER = "http://127.0.0.1:8080"
# A challenge canvas that never paints (hCaptcha shows a blank board, often
# with a transient "Please try again." while the egress IP is slow/refused).
# The caller treats this as an IP-related refusal and rotates the proxy.
EXIT_CHALLENGE_EGRESS = 12
EMAIL = "samanzasamanzo@gmail.com"
STATUS = OUT / "auto_status.json"
LOG = OUT / "auto_solver.log"
TOKEN_FILE = OUT / "last_token.json"

# Parallel batch runs share this module inside one process.  Each account gets
# its own probe/output directory through this context variable so status,
# token, screenshots and submit_verdict.json never collide.  Direct runs leave
# it unset and keep using the historical ``steam_client_probe`` path.
_RUN_OUT: ContextVar[Path | None] = ContextVar("steamgen_join_run_out", default=None)
# The hybrid HTTP submit stores its requests.Session here so the same Steam
# cookies can be reused for verification/completesignup after jf.main returns.
# ContextVar keeps parallel batch worker threads isolated.
_HTTP_SESSION: ContextVar[requests.Session | None] = ContextVar(
    "steamgen_join_http_session", default=None
)


def set_run_out(path: str | Path | None):
    """Set the current thread/context probe output dir; returns a reset token."""
    return _RUN_OUT.set(Path(path) if path is not None else None)


def reset_run_out(token) -> None:
    _RUN_OUT.reset(token)


def current_out() -> Path:
    active = _RUN_OUT.get()
    return active if active is not None else OUT


def current_http_session() -> requests.Session | None:
    """Steam HTTP session created by the most recent hybrid join submit."""
    return _HTTP_SESSION.get()


def _run_file(default: Path) -> Path:
    active = _RUN_OUT.get()
    return active / default.name if active is not None else default


from steamgen.solvers.strings import ClipStrings


def log(msg: str) -> None:
    out = current_out()
    out.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_path = _run_file(LOG)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf8") as fh:
        fh.write(line + "\n")


def status(**kw) -> None:
    out = current_out()
    out.mkdir(parents=True, exist_ok=True)
    status_path = _run_file(STATUS)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        prev = (
            json.loads(status_path.read_text(encoding="utf8"))
            if status_path.exists()
            else {}
        )
    except Exception:  # noqa: BLE001
        prev = {}
    prev.update(kw)
    prev["ts"] = time.time()
    status_path.write_text(json.dumps(prev, indent=2), encoding="utf8")


def ev(bs: CDP, sid: str, expr: str):
    res = bs.send(
        "Runtime.evaluate",
        {"expression": expr, "returnByValue": True, "awaitPromise": True},
        session_id=sid,
    )
    if "exceptionDetails" in res:
        log(f"JS EXC {json.dumps(res['exceptionDetails'])[:400]}")
    return res.get("result", {}).get("value")


def ensure_window_visible() -> bool:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    found: list[int] = []

    def cb(hwnd, _lparam):  # type: ignore[no-untyped-def]
        buf = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, buf, 512)
        if buf.value.startswith("Create Your Account - Chromium"):
            found.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(proc(cb), 0)
    if not found:
        # The Steam client's CEF popup falls back to the title "Steam" after a
        # navigation away from /join (class SDL_app, owned by steamwebhelper).
        def cb2(hwnd, _lparam):  # type: ignore[no-untyped-def]
            buf = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, buf, 512)
            cls = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls, 256)
            if (
                buf.value.startswith("Steam")
                and cls.value.startswith("SDL_app")
                and user32.IsWindowVisible(hwnd)
            ):
                found.append(int(hwnd))
                return False
            return True

        user32.EnumWindows(proc(cb2), 0)
    if not found:
        log("signup window not found")
        return False
    hwnd = found[0]
    user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE
    user32.SetWindowPos(
        hwnd, 1, 20, 20, 1300, 1050, 0x0010 | 0x0040
    )  # HWND_BOTTOM, NOACTIVATE|SHOWWINDOW
    return True


def attach_join(bs: CDP) -> str:
    top = None
    for t in bs.send("Target.getTargets")["targetInfos"]:
        if (t.get("url") or "").startswith("https://store.steampowered.com/join"):
            top = t
            break
    if not top:
        raise RuntimeError("join target missing")
    sid = bs.send(
        "Target.attachToTarget", {"targetId": top["targetId"], "flatten": True}
    )["sessionId"]
    bs.send("Page.enable", session_id=sid)
    bs.send("Runtime.enable", session_id=sid)
    bs.send("Emulation.setFocusEmulationEnabled", {"enabled": True}, session_id=sid)
    try:
        bs.send("Page.setWebLifecycleState", {"state": "active"}, session_id=sid)
    except Exception:  # noqa: BLE001
        pass
    return sid


def frames(bs: CDP, sid: str):
    return ev(
        bs,
        sid,
        "[...document.querySelectorAll('iframe')].map(f=>{"
        "const b=f.getBoundingClientRect();return {x:Math.round(b.x),"
        "y:Math.round(b.y),w:Math.round(b.width),h:Math.round(b.height)};})",
    ) or []


def token_len(bs: CDP, sid: str) -> int:
    return int(
        ev(
            bs,
            sid,
            "(()=>{const e=document.querySelector('textarea[name=\"h-captcha-response\"]');"
            "return e?e.value.length:0;})()",
        )
        or 0
    )


def read_token(bs: CDP, sid: str) -> tuple[str, str]:
    state = ev(
        bs,
        sid,
        r"""(() => {
          const e=document.querySelector('textarea[name="h-captcha-response"]');
          let r='';
          try { if (window.hcaptcha) r = hcaptcha.getResponse() || ''; } catch(_) {}
          const g=document.querySelector('#captchagid');
          return {t:e?e.value:'', r, gid:g?g.value:''};
        })()""",
    ) or {}
    token = max((state.get("t") or "", state.get("r") or ""), key=len)
    return token, (state.get("gid") or "")


def save_token(
    token: str, gid: str, prompt: str, selected: list[int],
    extra: dict | None = None,
) -> None:
    payload = {
        "token": token,
        "gid": gid,
        "prompt": prompt,
        "selected": selected,
        "ts": time.time(),
    }
    if extra:
        payload.update(extra)
    token_path = _run_file(TOKEN_FILE)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(json.dumps(payload, indent=2), encoding="utf8")
    log(f"TOKEN_READY len={len(token)} gid={gid}")


def fill_js(email: str) -> str:
    """JS that fills the join form; the address is embedded as a JSON string."""
    lit = json.dumps(email)
    return f"""(() => {{
      const set=(s,v)=>{{const e=document.querySelector(s); if(!e) return false;
        e.focus(); e.value=v;
        e.dispatchEvent(new Event('input',{{bubbles:true}}));
        e.dispatchEvent(new Event('change',{{bubbles:true}}));
        return true;}};
      const a=set('#email',{lit});
      const b=set('#reenter_email',{lit});
      const c=document.querySelector('#i_agree_check');
      if(c){{c.checked=true; c.dispatchEvent(new Event('change',{{bubbles:true}}));}}
      const s=document.querySelector('#country');
      if(s){{s.value='MA'; s.dispatchEvent(new Event('change',{{bubbles:true}}));}}
      return {{email:a,reemail:b,age:!!c,country:s?s.value:null}};
    }})()"""


def resolve_email(
    explicit: str | None = None, *, duck: bool = False, no_duck: bool = False
) -> tuple[str, bool]:
    """Pick the address used for this signup.

    Precedence: ``--email`` -> ``--no-duck`` (fixed) -> a fresh DuckDuckGo
    alias (``--duck`` or any ``DDG_EMAIL_TOKEN``) -> the built-in address.
    """
    if explicit:
        return explicit.strip(), False
    if no_duck:
        return EMAIL, False
    from steamgen.mail.duck import create_alias, record_alias, token_from_env

    if duck or token_from_env():
        email = create_alias()
        record_alias(email, note="steam signup")
        return email, True
    return EMAIL, False


def reload_and_fill(bs: CDP, sid: str, email: str | None = None) -> dict:
    bs.send("Page.reload", {"ignoreCache": False}, session_id=sid)
    deadline = time.time() + 45
    state = None
    while time.time() < deadline:
        time.sleep(0.6)
        state = ev(
            bs,
            sid,
            "({ready:document.readyState,w:innerWidth,h:innerHeight,"
            "v:document.visibilityState,"
            "email:!!document.querySelector('#email'),"
            "init:((document.querySelector('#init_id')||{}).value||''),"
            "gid:(document.querySelector('#captchagid')||{}).value,"
            "text:(document.body&&document.body.innerText||'').slice(0,90)})",
        )
        if (
            state
            and state.get("ready") in ("interactive", "complete")
            and state.get("email")
            and state.get("init")
        ):
            break
    log(f"loaded {json.dumps(state)}")

    log("fill " + json.dumps(ev(bs, sid, fill_js(email or EMAIL))))

    box = None
    for _ in range(24):
        time.sleep(0.5)
        fs = frames(bs, sid)
        box = next(
            (
                f
                for f in fs
                if 280 <= f["w"] <= 330 and 60 <= f["h"] <= 95 and f["y"] >= 0
            ),
            None,
        )
        if box and token_len(bs, sid) <= 50:
            break
    log(f"iframe box {json.dumps(box)} gid=" + str(
        ev(bs, sid, "(document.querySelector('#captchagid')||{}).value")
    ))
    if not box:
        raise RuntimeError("checkbox iframe missing after reload")
    return box


def click(bs: CDP, sid: str, x: int, y: int) -> None:
    for typ in ("mouseMoved", "mousePressed", "mouseReleased"):
        bs.send(
            "Input.dispatchMouseEvent",
            {"type": typ, "x": x, "y": y, "button": "left", "clickCount": 1},
            session_id=sid,
        )
        time.sleep(0.04)


BUTTON_JS = r"""(() => {
  const t=[...document.querySelectorAll('div.text,span.text')]
    .map(e=>({t:(e.textContent||'').trim(),r:e.getBoundingClientRect()}))
    .filter(o=>o.t&&o.r.width>0&&o.r.height>0);
  const b=t.find(o=>/^(verify|skip)$/i.test(o.t));
  return b?{label:b.t,x:b.r.x+b.r.width/2,y:b.r.y+b.r.height/2,
            w:b.r.width,h:b.r.height}:null;
})()"""


def challenge_button(bs: CDP, sid: str) -> dict | None:
    """Read the challenge footer button ("Skip" or "Verify").

    hCaptcha's jigsaw board does not auto-submit: the footer button reads
    "Skip" while no piece is placed and switches to "Verify" once a drop
    registers, and only that click submits the answer.  The button is DOM, not
    canvas, so it can be read through the challenge iframe session.
    """
    try:
        return ev(bs, sid, BUTTON_JS) or None
    except Exception:
        return None


def challenge_box(bs: CDP, sid: str):
    fs = frames(bs, sid)
    return next(
        (f for f in fs if f["w"] >= 300 and f["h"] >= 300 and f["y"] >= 0), None
    ), fs


UI_JS = r"""(() => {
  const R=e=>{const b=e.getBoundingClientRect();
    return {x:b.x,y:b.y,w:b.width,h:b.height};};
  const q=s=>[...document.querySelectorAll(s)];
  const seen=new Set();
  const buttons=[];
  for (const e of q('button,[role=button],input[type=submit],.button-submit')) {
    if (seen.has(e)) continue;
    seen.add(e);
    const r=R(e);
    if (r.w<=2 || r.h<=2) continue;
    const label=[(e.innerText||'').trim(),(e.textContent||'').trim(),
      e.getAttribute('aria-label')||'',e.value||''].filter(Boolean).join(' ').trim();
    buttons.push({label:label.slice(0,70),aria:e.getAttribute('aria-label')||'',
      r,disabled:!!e.disabled||e.getAttribute('aria-disabled')==='true'});
  }
  return {
    w:innerWidth,h:innerHeight,vis:document.visibilityState,
    text:(document.body.innerText||'').slice(0,600),
    canvases:q('canvas').map(c=>{const r=R(c);return {r,w:c.width,h:c.height};}),
    buttons
  };
})()"""


def attach_challenge2(bs: CDP, box: dict):
    """Attach the live challenge target and return its DOM state (grid or point)."""
    best = None
    for t in bs.send("Target.getTargets")["targetInfos"]:
        if "#frame=challenge" not in (t.get("url") or ""):
            continue
        try:
            csid = bs.send(
                "Target.attachToTarget", {"targetId": t["targetId"], "flatten": True}
            )["sessionId"]
            bs.send("Runtime.enable", session_id=csid)
            info = ev(bs, csid, UI_JS)
            if not info:
                continue
            if (
                abs(info.get("w", 0) - box["w"]) <= 25
                and abs(info.get("h", 0) - box["h"]) <= 25
            ) or canvas_rect(info):
                best = (csid, info, t["targetId"])
                break
            log(
                f"challenge info mismatch w={info.get('w')} h={info.get('h')} "
                f"box={box['w']}x{box['h']}"
            )
        except Exception as exc:  # noqa: BLE001
            log(f"challenge target err {t['targetId']}: {exc!r}")
    return best


def shot_box(bs: CDP, sid: str, box: dict, path: Path) -> np.ndarray | None:
    shot = bs.send(
        "Page.captureScreenshot",
        {
            "format": "png",
            "clip": {
                "x": float(box["x"]),
                "y": float(box["y"]),
                "width": float(box["w"]),
                "height": float(box["h"]),
                "scale": 1,
            },
        },
        session_id=sid,
        timeout=15.0,
    )
    raw = base64.b64decode(shot["data"])
    path.write_bytes(raw)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


JIGSAW_HINTS = (
    "puzzle piece",
    "into the gap",
    "drag the piece",
    "drag the matching",
    "complete the picture",
    "correct piece",
    "dragging the correct",
)


def looks_like_jigsaw(text: str) -> bool:
    low = (text or "").lower()
    return any(h in low for h in JIGSAW_HINTS)


COUNT_HINTS = ("appear in the legend", "images in the legend", "according to the counts")


def looks_like_count_grid(text: str) -> bool:
    low = (text or "").lower()
    return any(h in low for h in COUNT_HINTS)


def looks_like_odd(text: str) -> bool:
    """True for "different from its row/column" object grids."""
    from steamgen.solvers.odd_row import prompt_axis

    return prompt_axis(text or "") is not None


def looks_like_letter_drag(text: str) -> bool:
    """True for "Drag the letter to the place where it fits" boards."""
    from steamgen.solvers.letter_drag import looks_like_letter_drag as _looks

    return _looks(text or "")


def looks_like_shape_outline(text: str) -> bool:
    """True for "Drag each shape to its matching outline" boards."""
    from steamgen.solvers.shape_outline import is_shape_outline_prompt

    return is_shape_outline_prompt(text or "")


def canvas_is_blank(img: np.ndarray | None) -> bool:
    """True for a missing or uniform canvas (e.g. all-black while loading)."""
    if img is None or not getattr(img, "size", 0):
        return True
    return float(img.std()) < 1.0


def supported_prompt(text: str) -> bool:
    """True when the 520x570 widget prompt has a wired solver."""
    low = (text or "").lower()
    return (
        "electric" in low
        or looks_like_jigsaw(low)
        or looks_like_count_grid(low)
        or looks_like_odd(low)
        or looks_like_letter_drag(low)
        or looks_like_shape_outline(low)
    )


def classify_family(text: str, info: dict | None = None) -> str:
    """Best-effort family label from the prompt (and canvas presence).

    Used by the capture harness and the live log; the actual dispatch still
    keys off the prompt text so an unknown family is never mis-solved.
    """
    low = (text or "").lower()
    has_canvas = bool(canvas_rect(info or {}))
    if looks_like_jigsaw(low):
        return "jigsaw" if has_canvas else "picture-drag"
    if "electric" in low:
        return "point-electric"
    if "instrument" in low and "string" in low:
        return "instrument-strings"
    if looks_like_count_grid(low) or "legend" in low or "how many" in low or "count" in low:
        return "count-grid"
    if looks_like_odd(low):
        return "odd-column" if "column" in low else "odd-row"
    if looks_like_letter_drag(low):
        return "letter-drag"
    if looks_like_shape_outline(low):
        return "shape-outline"
    if "overlap" in low:
        return "overlap"
    if "line up three" in low or "matching shapes" in low:
        return "match3"
    if "shorter" in low or "longer" in low or " line" in low:
        return "lines"
    return "unknown"


def canvas_rect(info: dict) -> dict | None:
    """Largest canvas inside the challenge iframe, in iframe-local CSS px."""
    best = None
    for c in info.get("canvases") or []:
        r = c.get("r") or {}
        if r.get("w", 0) < 420 or r.get("h", 0) < 380:
            continue
        box = {k: int(round(r[k])) for k in ("x", "y", "w", "h")}
        if best is None or box["w"] * box["h"] > best["w"] * best["h"]:
            best = box
    return best


def _board_changed(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None or a.shape != b.shape:
        return a is not None and b is not None
    tray = b[:, : int(b.shape[1] * 0.3)].astype(np.int16)
    base = a[:, : int(a.shape[1] * 0.3)].astype(np.int16)
    return float(np.abs(tray - base).mean()) > 4.0


CANVAS_PNG_JS = (
    "(()=>{const c=document.querySelector('canvas');"
    "return c?c.toDataURL('image/png'):'';})()"
)


def capture_canvas(
    bs: CDP,
    sid: str,
    csid: str,
    page: dict,
    path: Path,
) -> np.ndarray | None:
    """Board bitmap from the canvas itself, falling back to a clipped shot.

    ``toDataURL`` returns the full backing store (2x on Steam) and works while
    the window is backgrounded; ``Page.captureScreenshot`` can stall for
    composited frames when the CEF window is hidden.
    """
    try:
        data = ev(bs, csid, CANVAS_PNG_JS)
        if isinstance(data, str) and data.startswith("data:image/png;base64,"):
            raw = base64.b64decode(data.split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is not None and img.size:
                path.write_bytes(raw)
                return img
    except Exception as exc:  # noqa: BLE001
        log(f"canvas capture failed: {exc!r}")
    try:
        return shot_box(bs, sid, page, path)
    except Exception as exc:  # noqa: BLE001
        log(f"screenshot capture failed: {exc!r}")
        return None


def run_jigsaw_challenge(
    bs: CDP,
    sid: str,
    box: dict,
    *,
    allow_drag: bool = False,
    force_piece: int | None = None,
) -> dict:
    """Solve "Drag the matching puzzle piece into the gap to fix the image".

    Capture-only by default: the board is screenshotted, the hexagon hole and
    the candidate pieces are located, and the chosen start/drop points are
    reported.  With ``allow_drag`` a single trusted CDP drag moves the piece.
    """
    out_dir = current_out() / "jigsaw"
    out_dir.mkdir(parents=True, exist_ok=True)

    matched = None
    for _ in range(12):
        matched = attach_challenge2(bs, box)
        if matched and canvas_rect(matched[1]):
            break
        matched = None
        time.sleep(0.3)
    if not matched:
        return {"ok": False, "reason": "no_target"}
    csid, info, tid = matched

    rect = canvas_rect(info)
    if rect is None:
        return {"ok": False, "reason": "no_canvas"}
    page = {
        "x": box["x"] + rect["x"],
        "y": box["y"] + rect["y"],
        "w": rect["w"],
        "h": rect["h"],
    }

    img = None
    plan = None
    for attempt in range(4):
        img = capture_canvas(bs, sid, csid, page, out_dir / "board.png")
        plan = solve_jigsaw(img) if img is not None else None
        if (
            plan is not None
            and force_piece is not None
            and 0 <= force_piece < len(plan.pieces)
        ):
            plan.best_index = int(force_piece)
            plan.confidence = 1.0
        if plan is not None and plan.ok:
            break
        time.sleep(0.6)
    if plan is None:
        return {"ok": False, "reason": "not_jigsaw", "canvas": page}
    if img is None:
        return {"ok": False, "reason": "no_capture", "canvas": page}

    scale = img.shape[1] / max(1, rect["w"])
    forced = bool(
        force_piece is not None and 0 <= force_piece < len(plan.pieces)
    )
    details = {
        "prompt": (info.get("text") or "").split("\n")[0],
        "canvas": page,
        "image_scale": round(scale, 3),
        "gap_center": [round(v, 1) for v in plan.gap_center],
        "gap_box": list(plan.gap_box),
        "best_index": plan.best_index,
        "confidence": round(plan.confidence, 3),
        "forced": forced,
        "pieces": [
            {
                "center": [round(p.center[0], 1), round(p.center[1], 1)],
                "box": list(p.box),
                "score": round(p.score, 2),
                "median": round(p.median, 2),
                "rotation": p.rotation,
            }
            for p in plan.pieces
        ],
    }
    (out_dir / "plan.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf8"
    )
    if not plan.ok and not allow_drag:
        return {"ok": False, "reason": "inconclusive", "plan": details}

    if force_piece is not None and 0 <= force_piece < len(plan.pieces):
        order = [int(force_piece)]
    elif plan.ok:
        order = [plan.best_index]
    else:
        # Inconclusive seam score: the drop itself is ground truth, so try the
        # tray pieces best-first until the footer flips from Skip to Verify.
        order = sorted(
            range(len(plan.pieces)), key=lambda i: plan.pieces[i].score
        )
    details["order"] = order

    end = (
        rect["x"] + plan.gap_center[0] / scale,
        rect["y"] + plan.gap_center[1] / scale,
    )
    details["end"] = [round(v, 1) for v in end]
    log(f"jigsaw plan: {json.dumps(details, ensure_ascii=False)[:400]}")

    if not allow_drag:
        start = (
            rect["x"] + plan.pieces[order[0]].center[0] / scale,
            rect["y"] + plan.pieces[order[0]].center[1] / scale,
        )
        details["start"] = [round(v, 1) for v in start]
        return {
            "ok": True, "dragged": False, "advanced": False,
            "token": "", "gid": "", "plan": details,
        }

    # The board never auto-submits.  The drop only places the piece; the footer
    # button flips from Skip to Verify and must be pressed to submit.
    token = ""
    gid = ""
    placed = False
    advanced = False
    drags: list[dict] = []
    for idx in order:
        pc = plan.pieces[idx]
        start = (
            rect["x"] + pc.center[0] / scale,
            rect["y"] + pc.center[1] / scale,
        )
        details["start"] = [round(v, 1) for v in start]
        path = bs.drag(
            (box["x"] + start[0], box["y"] + start[1]),
            (box["x"] + end[0], box["y"] + end[1]),
            session_id=sid,
        )
        log(
            f"jigsaw dragged {details['start']} -> {details['end']} "
            f"({len(path)} pts)"
        )
        details["drag_points"] = len(path)
        time.sleep(0.35)
        btn = challenge_button(bs, csid)
        label = (btn or {}).get("label", "")
        drags.append({"piece": idx, "footer": label})
        if label.lower() != "verify":
            log(f"jigsaw piece {idx} not registered (footer={label!r})")
            time.sleep(0.2)
            continue
        placed = True
        advanced = True
        click(bs, sid, box["x"] + btn["x"], box["y"] + btn["y"])
        log(f"jigsaw verify at ({box['x'] + btn['x']:.1f},"
            f"{box['y'] + btn['y']:.1f})")
        token, gid = wait_token(bs, sid, 6.0)
        break

    details["drags"] = drags
    details["footer"] = drags[-1]["footer"] if drags else ""
    details["placed"] = placed
    if len(token) > 100:
        details["token_len"] = len(token)
    return {
        "ok": bool(len(token) > 100),
        "dragged": True,
        "advanced": advanced,
        "placed": placed,
        "token": token,
        "gid": gid,
        "plan": details,
    }


# Steam's joinsteam.js maps these itself; 84 is EResult k_EResultRateLimitExceeded.
STEAM_JOIN_RESULTS = {
    1: "success",
    13: "invalid email address",
    17: "disposable email / provider not allowed on Steam",
    84: "Steam returned error 84 (EResult enum: k_EResultRateLimitExceeded; live response is a generic try-again error; scope/cooldown unproven)",
    105: "Steam refused the submit: VPN/proxy or datacenter IP blocked (literal details: Please disconnect from VPNs or proxies and try again.)",
}


def steam_result_hint(code: object) -> str:
    """Human-readable meaning for a ``join/ajaxverifyemail`` success code."""
    if code is None:
        return "no success field in response"
    try:
        return STEAM_JOIN_RESULTS.get(int(code), "unrecognised Steam result")  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "unrecognised Steam result"


def submit_or_save(
    bs: CDP,
    sid: str,
    *,
    token: str,
    gid: str,
    token_ts: float,
    prompts: str,
    notes: dict,
    submit: bool,
    email: str = "",
    http_submit: bool = False,
) -> int:
    """Persist a fresh token, then optionally submit it (single attempt)."""
    out = current_out()
    age = time.time() - token_ts
    save_token(token, gid, prompts, [], {**notes, "age_s": round(age, 2),
                                        "email": email})
    if not submit:
        log(f"dry run: token ready age={age:.1f}s (not submitting)")
        return 0

    cur_token, cur_gid = read_token(bs, sid)
    if age > 90 or cur_token != token or not gid or cur_gid != gid:
        log(
            f"not submitting: age={age:.1f}s token_match={cur_token == token} "
            f"gid={gid!r}->{cur_gid!r}"
        )
        status(phase="stale_token", age_s=round(age, 2))
        return 8
    if http_submit:
        sub = submit_join_http(bs, sid, token=token, gid=gid, email=email)
    else:
        sub = submit_join(bs, sid)
    (out / "submit_result.json").write_text(
        json.dumps(sub, indent=2, ensure_ascii=False), encoding="utf8"
    )
    log("submit response: " + json.dumps(sub)[:1200])
    try:
        body = json.loads(sub.get("body") or "{}")
    except Exception:  # noqa: BLE001
        body = {}
    success = body.get("success")
    hint = steam_result_hint(success)
    status(phase="submitted", success=success, submit_status=sub.get("status"))
    (out / "submit_verdict.json").write_text(
        json.dumps(
            {"success": success, "hint": hint, "email": email,
             "sessionid": body.get("sessionid"), "details": body.get("details")},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )
    if success == 1:
        log(f"submit accepted: {hint}")
    else:
        log(f"submit not accepted: success={success} ({hint})")
    if email.endswith("@duck.com"):
        try:
            from steamgen.mail.duck import update_alias

            update_alias(
                email,
                sessionid=body.get("sessionid"),
                success=success,
                submit_status=sub.get("status"),
            )
        except Exception as exc:  # noqa: BLE001
            log(f"alias ledger update failed: {exc!r}")
    if success != 1:
        return 10
    return 0


def point_buttons(info: dict) -> tuple[str, dict] | None:
    """Pick the enabled footer action: Verify first, then Next."""
    h = float(info.get("h", 570))
    visible = []
    for b in info.get("buttons", []):
        if b.get("disabled"):
            continue
        r = b["r"]
        if r["y"] < h * 0.78:
            continue
        label = (b.get("label") or "").lower()
        if "skip" in label:
            continue
        if "verify" in label:
            visible.append(("verify", b))
        elif "next" in label:
            visible.append(("next", b))
    for kind in ("verify", "next"):
        for k, b in visible:
            if k == kind:
                return k, b
    return None


def board_hash(frame: np.ndarray) -> float:
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
    return float(small.astype(np.float32).mean())


def board_diff(a: np.ndarray, b: np.ndarray) -> float:
    ga = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)
    gb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)
    return float(np.abs(ga - gb).mean())


def solve_point_page(
    bs: CDP, sid: str, box: dict, tag: str, *, classify: ClipStrings | None = None
) -> dict:
    """Capture, solve and click one point page.  Returns picks + screenshot."""
    out = current_out()
    frame = shot_box(bs, sid, box, out / f"point_{tag}.png")
    if frame is None:
        return {"stage": "no_shot"}
    # Prompt comes from the iframe DOM, not OCR.
    prompt = ""
    matched = attach_challenge2(bs, box)
    if matched:
        _, info, _ = matched
        prompt = ((info.get("text") or "").split("\n") or [""])[0].strip()
    if not prompt:
        return {"stage": "no_prompt"}

    from steamgen.solvers.point import analyze_point_board

    t0 = time.time()
    res = analyze_point_board(
        frame,
        prompt,
        (20, 145, 480, 320) if box["w"] >= 500 else None,
        debug_path=out / f"point_{tag}_vis.png",
    )
    picks = res.get("picks", [])
    log(
        f"point {tag} solved in {time.time() - t0:.1f}s prompt={prompt!r} "
        f"picks=" + json.dumps(
            [
                {
                    "kind": p["proto_kind"],
                    "proto": round(p["proto_sim"], 3),
                    "mass": round(p["mass"], 3),
                    "frame": p["frame_point"],
                }
                for p in picks
            ]
        )
    )
    if not picks:
        return {"stage": "no_picks", "prompt": prompt, "frame": frame}

    for pick in picks:
        fx, fy = pick["frame_point"]
        click(bs, sid, int(round(box["x"] + fx)), int(round(box["y"] + fy)))
        time.sleep(0.28)
    time.sleep(0.45)
    return {
        "stage": "clicked",
        "prompt": prompt,
        "picks": picks,
        "frame": frame,
        "every": res.get("every"),
    }


def wait_token(bs: CDP, sid: str, timeout: float) -> tuple[str, str]:
    deadline = time.time() + timeout
    token, gid = "", ""
    while time.time() < deadline:
        token, gid = read_token(bs, sid)
        if len(token) > 100:
            return token, gid
        time.sleep(0.4)
    return token, gid


def submit_join(bs: CDP, sid: str) -> dict:
    """Click #createAccountButton once and capture ajaxverifyemail's body."""
    info = ev(
        bs,
        sid,
        r"""(() => {
          const e=document.querySelector('#createAccountButton');
          if(!e) return null;
          const b=e.getBoundingClientRect();
          return {x:b.x,y:b.y,w:b.width,h:b.height,
            disabled:!!e.disabled, text:(e.innerText||'').trim()};
        })()""",
    )
    if not info:
        return {"error": "createAccountButton missing"}
    bs.send("Network.enable", {}, session_id=sid)
    click(
        bs, sid,
        int(round(info["x"] + info["w"] / 2)),
        int(round(info["y"] + info["h"] / 2)),
    )
    log(f"clicked createAccountButton {json.dumps(info)}")

    deadline = time.time() + 35
    request_id = None
    body = None
    status = None
    while time.time() < deadline:
        for e in list(bs.events):
            method = e.get("method")
            params = e.get("params") or {}
            if method == "Network.responseReceived":
                url = (params.get("response") or {}).get("url") or ""
                if "/join/ajaxverifyemail" in url:
                    request_id = params.get("requestId")
                    status = (params.get("response") or {}).get("status")
        if request_id:
            try:
                got = bs.send(
                    "Network.getResponseBody", {"requestId": request_id},
                    session_id=sid, timeout=5.0,
                )
                if got and "body" in got:
                    body = got["body"]
                    break
            except Exception:  # noqa: BLE001
                pass
        # pump the websocket so buffered events are drained
        try:
            ev(bs, sid, "1")
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.25)
    return {
        "click": info,
        "status": status,
        "body": body,
        "request_id": request_id,
    }



def submit_join_http(bs: CDP, sid: str, *, token: str, gid: str, email: str) -> dict:
    """Submit the join form with requests using browser cookies + solved token.

    The browser is still the source of the hCaptcha token and Steam cookies;
    only the final POST is moved to plain HTTP so the same session can be
    reused for e-mail verification and account creation without browser
    navigation/click round-trips.
    """
    fields = ev(
        bs,
        sid,
        r"""(() => {
          const v = id => ((document.getElementById(id) || {}).value || '');
          return {email: v('email'), init_id: v('init_id'),
                  captchagid: v('captchagid'), lt: v('lt'), guest: v('guest'),
                  sessionid: (typeof g_sessionID !== 'undefined' ? g_sessionID : '')};
        })()""",
    ) or {}
    ua = ev(bs, sid, "navigator.userAgent || ''") or ""
    langs = ev(bs, sid, "navigator.languages || [navigator.language || 'en-US']") or []
    if isinstance(langs, str):
        langs = [langs]
    try:
        raw_cookies = (bs.send("Storage.getCookies", {}) or {}).get("cookies") or []
    except Exception:  # noqa: BLE001 - fall back to page-scoped cookie read
        raw_cookies = (
            bs.send(
                "Network.getCookies",
                {"urls": [http_signup.JOIN_URL]},
                session_id=sid,
            )
            or {}
        ).get("cookies") or []
    session = http_signup.session_from_browser_cookies(
        raw_cookies, user_agent=ua, languages=list(langs)
    )
    _HTTP_SESSION.set(session)
    sub = http_signup.submit_ajaxverifyemail(
        session,
        email=email or str(fields.get("email") or ""),
        token=token,
        gid=gid or str(fields.get("captchagid") or ""),
        init_id=str(fields.get("init_id") or ""),
        guest=fields.get("guest") or 0,
    )
    sub["fields"] = {
        k: fields.get(k) for k in ("init_id", "guest", "lt", "sessionid")
    }
    sub["cookies"] = len(session.cookies)
    log(f"http submit via requests: cookies={len(session.cookies)} gid={gid!r}")
    return sub


DUMP_CHALLENGE_JS = r"""(() => {
  const R=e=>{const b=e.getBoundingClientRect();
    return {x:Math.round(b.x),y:Math.round(b.y),
            w:Math.round(b.width),h:Math.round(b.height)};};
  const D=e=>({tag:e.tagName.toLowerCase(),aria:e.getAttribute('aria-label'),
    role:e.getAttribute('role'),cls:String(e.className||'').slice(0,120),r:R(e)});
  const url=u=>String(u||'').slice(0,400);
  const imgs=[...document.images].map(e=>({...D(e),
    src:url(e.currentSrc||e.src),nw:e.naturalWidth,nh:e.naturalHeight}));
  const bgs=[...document.querySelectorAll('*')].map(e=>{
    const g=getComputedStyle(e).backgroundImage;
    if(!g||g==='none'||!g.includes('url(')) return null;
    return {...D(e),bg:url(g)};
  }).filter(Boolean);
  const canvases=[...document.querySelectorAll('canvas')].map(e=>({...D(e),
    cw:e.width,ch:e.height}));
  return {url:location.href,vw:innerWidth,vh:innerHeight,
    text:(document.body.innerText||'').slice(0,600),
    imgs,bgs,canvases,
    html:(document.body?document.body.outerHTML:'').slice(0,6000)};
})()"""


def dump_challenge_visuals(bs: CDP, sid: str, box: dict, out_dir: Path) -> bool:
    """Save a read-only DOM dump and crops of large images/canvases.

    Used when a challenge family is unsupported (notably picture-piece drag):
    the dump gives us the real element structure and the crops give us the
    board and piece bitmaps without installing any page hooks or patches.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dumped: list[dict] = []
    for t in bs.send("Target.getTargets")["targetInfos"]:
        if "#frame=challenge" not in (t.get("url") or ""):
            continue
        try:
            csid = bs.send(
                "Target.attachToTarget", {"targetId": t["targetId"], "flatten": True}
            )["sessionId"]
            info = ev(bs, csid, DUMP_CHALLENGE_JS)
        except Exception as exc:  # noqa: BLE001
            log(f"challenge dump attach err {t['targetId']}: {exc!r}")
            continue
        if not info:
            continue
        try:
            data_url = ev(bs, csid, CANVAS_PNG_JS)
            if isinstance(data_url, str) and data_url.startswith("data:image/png;base64,"):
                (out_dir / "canvas_data.png").write_bytes(
                    base64.b64decode(data_url.split(",", 1)[1])
                )
        except Exception as exc:  # noqa: BLE001
            log(f"challenge canvas data capture failed: {exc!r}")
        try:
            shot = bs.send(
                "Page.captureScreenshot",
                {"format": "png",
                 "clip": {"x": float(box["x"]), "y": float(box["y"]),
                          "width": float(box["w"]), "height": float(box["h"]),
                          "scale": 1}},
                session_id=sid,
                timeout=10.0,
            )
            (out_dir / "frame_shot.png").write_bytes(base64.b64decode(shot["data"]))
        except Exception as exc:  # noqa: BLE001
            log(f"challenge frame shot failed: {exc!r}")
        items: list[tuple[str, int, dict]] = []
        for key in ("imgs", "bgs", "canvases"):
            for i, el in enumerate(info.get(key) or []):
                r = el.get("r") or {}
                if int(r.get("w", 0)) * int(r.get("h", 0)) >= 900:
                    items.append((key[:-1], i, el))
        saved = []
        for kind, i, el in items[:8]:
            r = el["r"]
            x = box["x"] + r["x"]
            y = box["y"] + r["y"]
            w = max(1, min(r["w"], box["x"] + box["w"] - x))
            h = max(1, min(r["h"], box["y"] + box["h"] - y))
            if x < 0 or y < 0 or w < 2 or h < 2:
                continue
            try:
                shot = bs.send(
                    "Page.captureScreenshot",
                    {"format": "png",
                     "clip": {"x": x, "y": y, "width": w, "height": h, "scale": 1}},
                    session_id=sid,
                    timeout=10.0,
                )
                path = out_dir / f"{kind}_{i:02d}.png"
                path.write_bytes(base64.b64decode(shot["data"]))
                saved.append({"kind": kind, "index": i, "path": path.name,
                              "rect": r, "meta": {k: v for k, v in el.items() if k != "r"}})
            except Exception as exc:  # noqa: BLE001
                log(f"challenge crop failed {kind}_{i}: {exc!r}")
        frames_dumped.append(
            {"target": t["targetId"], "target_url": t.get("url"),
             "dom": info, "saved": saved}
        )
    if frames_dumped:
        (out_dir / "dom.json").write_text(
            json.dumps(frames_dumped, indent=2, ensure_ascii=False), encoding="utf8"
        )
        log(f"challenge dump -> {out_dir} ({len(frames_dumped)} frame(s))")
    return bool(frames_dumped)


def attach_challenge(bs: CDP, box: dict):
    best = None
    for t in bs.send("Target.getTargets")["targetInfos"]:
        if "#frame=challenge" not in (t.get("url") or ""):
            continue
        try:
            csid = bs.send(
                "Target.attachToTarget", {"targetId": t["targetId"], "flatten": True}
            )["sessionId"]
            bs.send("Runtime.enable", session_id=csid)
            info = ev(
                bs,
                csid,
                r"""(() => {
                  const R=e=>{const b=e.getBoundingClientRect();
                    return {x:Math.round(b.x),y:Math.round(b.y),
                    w:Math.round(b.width),h:Math.round(b.height)};};
                  const tiles=[...document.querySelectorAll('[aria-label^="Challenge Image"]')];
                  return {w:innerWidth,h:innerHeight,vis:document.visibilityState,
                    text:(document.body.innerText||'').slice(0,220),
                    tiles:tiles.map(e=>({aria:e.getAttribute('aria-label'),r:R(e)})),
                    verify:([...document.querySelectorAll('button,[role=button]')]
                      .map(e=>({t:(e.innerText||'').trim(),a:e.getAttribute('aria-label'),r:R(e)}))
                      .find(b=>b.a==='Verify Answers' || b.t==='Verify')||null)
                  };
                })()""",
            )
            if (
                info
                and len(info.get("tiles", [])) >= 4
                and abs(info["w"] - box["w"]) <= 20
                and abs(info["h"] - box["h"]) <= 20
            ):
                best = (csid, info, t["targetId"])
                break
        except Exception as exc:  # noqa: BLE001
            log(f"challenge target err {t['targetId']}: {exc!r}")
    return best


def capture_tiles(bs: CDP, sid: str, box: dict, tiles: list[dict]):
    crops = []
    for tile in tiles:
        r = tile["r"]
        x = box["x"] + r["x"]
        y = box["y"] + r["y"]
        shot = bs.send(
            "Page.captureScreenshot",
            {
                "format": "png",
                "clip": {
                    "x": x,
                    "y": y,
                    "width": r["w"],
                    "height": r["h"],
                    "scale": 1,
                },
            },
            session_id=sid,
            timeout=10.0,
        )
        arr = cv2.imdecode(
            np.frombuffer(base64.b64decode(shot["data"]), np.uint8),
            cv2.IMREAD_COLOR,
        )
        crops.append(arr)
    return crops


def save_montage(images: list[np.ndarray], path: Path) -> None:
    if not images or any(im is None for im in images):
        return
    cellw = max(im.shape[1] for im in images) + 8
    cellh = max(im.shape[0] for im in images) + 30
    cols = 3
    rows = (len(images) + cols - 1) // cols
    mont = np.full((rows * cellh, cols * cellw, 3), 245, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        y0 = r * cellh + 24
        x0 = c * cellw + 4
        mont[y0 : y0 + im.shape[0], x0 : x0 + im.shape[1]] = im
        cv2.putText(
            mont, str(k + 1), (x0, r * cellh + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2,
        )
    cv2.imwrite(str(path), mont)


def strip_diff(a: np.ndarray, b: np.ndarray, rect: tuple[int, int, int, int] = (20, 145, 480, 320)) -> float:
    if a is None or b is None or a.shape[:2] != b.shape[:2]:
        return 99.0
    x, y, w, h = rect
    ga = cv2.resize(cv2.cvtColor(a[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY), (64, 48))
    gb = cv2.resize(cv2.cvtColor(b[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY), (64, 48))
    return float(np.abs(ga.astype(np.float32) - gb.astype(np.float32)).mean())


def warm_point_solver() -> None:
    from steamgen.solvers.point import analyze_point_board

    out = current_out()
    board = cv2.imread(str(out / "live_520.png"))
    if board is None:
        legacy = ROOT / "artifacts" / "runs" / "steam_client_probe" / "live_520.png"
        board = cv2.imread(str(legacy))
    if board is None:
        log("point warmup board missing")
        return
    t0 = time.time()
    analyze_point_board(
        board,
        "Select the item that uses electricity to work",
        (20, 145, 480, 320),
    )
    log(f"point solver warm in {time.time() - t0:.1f}s")


def run_count_challenge(bs: CDP, sid: str, box: dict, max_pages: int = 2) -> dict:
    """Solve legend/count-grid pages painted on the challenge canvas.

    The board is ``legend strip + photo grid`` and the solver returns absolute
    canvas click points for every tile that carries a legend icon.  Each page's
    answer is submitted with the footer button (Verify on the last page, Next
    while more pages remain).
    """
    from steamgen.solvers.countgrid import solve_count_grid

    out_dir = current_out() / "countgrid"
    out_dir.mkdir(parents=True, exist_ok=True)

    token = ""
    gid = ""
    prompts: list[str] = []
    pages = 0
    while pages < max_pages:
        matched = attach_challenge2(bs, box)
        if not matched:
            return {"ok": False, "reason": "no_target", "pages": pages}
        csid, info, _tid = matched
        rect = canvas_rect(info)
        if rect is None:
            return {"ok": False, "reason": "no_canvas", "pages": pages}
        prompt = ((info.get("text") or "").split("\n") or [""])[0].strip()
        page = {
            "x": box["x"] + rect["x"],
            "y": box["y"] + rect["y"],
            "w": rect["w"],
            "h": rect["h"],
        }
        img = capture_canvas(
            bs, sid, csid, page, out_dir / f"p{pages + 1}.png"
        )
        if img is None:
            return {"ok": False, "reason": "no_capture", "pages": pages}
        points = solve_count_grid(img)
        if not points:
            return {"ok": False, "reason": "no_points", "pages": pages}
        pages += 1
        prompts.append(prompt)
        scale = img.shape[1] / max(1, rect["w"])
        log(
            f"count page {pages}: prompt={prompt!r} "
            f"points={[(round(x, 1), round(y, 1)) for x, y in points]}"
        )
        for cx, cy in points:
            click(
                bs, sid,
                box["x"] + rect["x"] + cx / scale,
                box["y"] + rect["y"] + cy / scale,
            )
            time.sleep(0.05)

        # The footer appears/changes only after the clicks land.
        btn = None
        deadline = time.time() + 3.5
        while time.time() < deadline:
            matched = attach_challenge2(bs, box)
            if matched:
                btn = challenge_button(bs, matched[0])
                if btn:
                    break
            time.sleep(0.25)
        label = ((btn or {}).get("label") or "").lower()
        token, gid = read_token(bs, sid)
        if len(token) > 100:
            break
        if not btn:
            log("count footer missing after clicks")
            break
        click(bs, sid, box["x"] + btn["x"], box["y"] + btn["y"])
        if label == "verify":
            token, gid = wait_token(bs, sid, 6.0)
            break
        time.sleep(0.6)

    ok = len(token) > 100
    return {
        "ok": ok,
        "reason": "" if ok else "no_token",
        "token": token,
        "gid": gid,
        "pages": pages,
        "prompts": prompts,
        "token_ts": time.time(),
    }


def _footer_action(bs: CDP, csid: str, info: dict) -> tuple[str, dict] | None:
    """Return ("verify"|"next", {"x", "y"}) for the current footer button."""
    act = point_buttons(info)
    if act:
        kind, btn = act
        r = btn.get("r") or {}
        return kind, {
            "x": float(r.get("x", 0)) + float(r.get("w", 0)) / 2.0,
            "y": float(r.get("y", 0)) + float(r.get("h", 0)) / 2.0,
        }
    btn = challenge_button(bs, csid)
    if btn:
        label = str(btn.get("label") or "").strip().lower()
        if label in ("verify", "next"):
            return label, {"x": float(btn["x"]), "y": float(btn["y"])}
    return None


def run_odd_row_challenge(
    bs: CDP, sid: str, box: dict, max_pages: int = 3
) -> dict:
    """Solve "Click the object that is different from its row/column" boards.

    The board is a perspective 4x4 grid painted on the challenge canvas; the
    solver returns one canvas click point.  Some boards advance automatically
    after the click, while others expose a Verify/Next footer button.
    """
    from steamgen.solvers.odd_row import analyze_odd_row

    out_dir = current_out() / "odd_row"
    out_dir.mkdir(parents=True, exist_ok=True)
    token = ""
    gid = ""
    prompts: list[str] = []
    pages = 0
    while pages < max_pages:
        matched = attach_challenge2(bs, box)
        if not matched:
            return {"ok": False, "reason": "no_target", "pages": pages}
        csid, info, _tid = matched
        rect = canvas_rect(info)
        if rect is None:
            return {"ok": False, "reason": "no_canvas", "pages": pages}
        prompt = ((info.get("text") or "").split("\n") or [""])[0].strip()
        if not looks_like_odd(prompt):
            return {
                "ok": False, "reason": "unsupported_prompt",
                "pages": pages, "prompt": prompt,
            }
        page = {
            "x": box["x"] + rect["x"],
            "y": box["y"] + rect["y"],
            "w": rect["w"],
            "h": rect["h"],
        }
        img = None
        result: dict = {"ok": False, "reason": "no_capture", "points": []}
        points: list = []
        for _attempt in range(20):
            img = capture_canvas(
                bs, sid, csid, page, out_dir / f"p{pages + 1}.png"
            )
            if img is None or canvas_is_blank(img):
                time.sleep(0.4)
                continue
            result = analyze_odd_row(
                img, prompt, debug_path=out_dir / f"p{pages + 1}_vis.png"
            )
            points = result.get("points") or []
            if points:
                break
            # A spinner / "Please try again." reload page is non-blank but is
            # not a board; wait briefly for the real grid to paint.
            time.sleep(0.4)
        if img is None:
            return {"ok": False, "reason": "no_capture", "pages": pages}
        if canvas_is_blank(img):
            return {"ok": False, "reason": "challenge_blank", "pages": pages}
        detail = result.get("detail") or {}
        log(
            f"odd page {pages + 1}: prompt={prompt!r} "
            f"selected={detail.get('selected')} points={points} "
            f"reason={result.get('reason')!r}"
        )
        if not points:
            return {
                "ok": False, "reason": "no_points", "pages": pages,
                "detail": result.get("reason"),
            }
        pages += 1
        prompts.append(prompt)
        scale = img.shape[1] / max(1, rect["w"])
        for px, py in points:
            click(
                bs, sid,
                box["x"] + rect["x"] + float(px) / scale,
                box["y"] + rect["y"] + float(py) / scale,
            )
            time.sleep(0.25)

        action = None
        deadline = time.time() + 4.0
        while time.time() < deadline:
            token, gid = read_token(bs, sid)
            if len(token) > 100:
                break
            matched = attach_challenge2(bs, box)
            if matched:
                csid, info, _tid = matched
                action = _footer_action(bs, csid, info)
                if action:
                    break
            time.sleep(0.25)
        if len(token) > 100:
            break
        if not action:
            # Many odd boards advance on their own without a footer button.
            changed = False
            for _ in range(15):
                time.sleep(0.4)
                token, gid = read_token(bs, sid)
                if len(token) > 100:
                    break
                matched = attach_challenge2(bs, box)
                if matched:
                    csid, info, _tid = matched
                    action = _footer_action(bs, csid, info)
                    if action:
                        break
                    txt2 = ((info.get("text") or "").split("\n") or [""])[0].strip()
                    if txt2 and txt2 != prompt:
                        changed = True
                        break
            if len(token) > 100:
                break
            if changed:
                continue
            if not action:
                status(phase="odd_no_action", page=pages)
                return {
                    "ok": False, "reason": "no_action", "pages": pages,
                    "prompts": prompts,
                }
        kind, btn_xy = action
        click(bs, sid, box["x"] + btn_xy["x"], box["y"] + btn_xy["y"])
        log(f"odd page {pages}: clicked {kind}")
        if kind == "next":
            time.sleep(0.8)
            continue
        token, gid = wait_token(bs, sid, 10.0)
        if len(token) > 100:
            break
        matched = attach_challenge2(bs, box)
        if matched:
            txt2 = ((matched[1].get("text") or "").split("\n") or [""])[0].strip()
            if txt2 and txt2 != prompt:
                time.sleep(0.4)
                continue
        token, gid = wait_token(bs, sid, 10.0)
        if len(token) > 100:
            break
        return {
            "ok": False, "reason": "no_token", "pages": pages,
            "prompts": prompts,
        }

    if len(token) <= 100:
        token, gid = read_token(bs, sid)
    ok = len(token) > 100
    return {
        "ok": ok,
        "reason": "" if ok else "no_token",
        "token": token,
        "gid": gid,
        "pages": pages,
        "prompts": prompts,
        "token_ts": time.time(),
    }


def run_letter_drag_challenge(
    bs: CDP, sid: str, box: dict, *, max_pages: int = 2
) -> dict:
    """Solve "Drag the letter to the place where it fits" boards.

    The canvas carries a solid letter under a "+ Move" pill and several faint
    hatched target letters; the solver matches the piece shape to its target.
    Some variants mark the two points with blue/red crosshairs or use a
    dark-blue board with a white letter/slot.  The answer registers when the
    footer flips from Skip to Verify/Next, then Verify yields the token.
    """
    from steamgen.solvers.letter_drag import analyze_letter_drag

    out_dir = current_out() / "letter_drag"
    out_dir.mkdir(parents=True, exist_ok=True)
    token = ""
    gid = ""
    prompts: list[str] = []
    pages = 0
    while pages < max_pages:
        matched = attach_challenge2(bs, box)
        if not matched:
            return {"ok": False, "reason": "no_target", "pages": pages}
        csid, info, _tid = matched
        rect = canvas_rect(info)
        if rect is None:
            return {"ok": False, "reason": "no_canvas", "pages": pages}
        prompt = ((info.get("text") or "").split("\n") or [""])[0].strip()
        if not looks_like_letter_drag(prompt):
            return {
                "ok": False, "reason": "unsupported_prompt",
                "pages": pages, "prompt": prompt,
            }
        page = {
            "x": box["x"] + rect["x"],
            "y": box["y"] + rect["y"],
            "w": rect["w"],
            "h": rect["h"],
        }
        img = None
        result: dict = {"ok": False, "reason": "no_capture"}
        for attempt in range(8):
            img = capture_canvas(
                bs, sid, csid, page, out_dir / f"p{pages + 1}.png"
            )
            if img is not None:
                result = analyze_letter_drag(
                    img, debug_path=out_dir / f"p{pages + 1}_vis.png"
                )
                if result.get("ok"):
                    break
            time.sleep(0.35)
        if not result.get("ok") and canvas_is_blank(img):
            result = {"ok": False, "reason": "challenge_blank"}
        (out_dir / f"p{pages + 1}_plan.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
        )
        log(
            f"letter page {pages + 1}: prompt={prompt!r} "
            f"ok={result.get('ok')} variant={result.get('variant')} "
            f"start={result.get('start')} end={result.get('end')} "
            f"conf={result.get('confidence')} reason={result.get('reason')!r}"
        )
        if not result.get("ok") or img is None:
            return {
                "ok": False,
                "reason": result.get("reason") or "not_letter",
                "pages": pages,
                "prompt": prompt,
                "detail": result,
            }

        scale = img.shape[1] / max(1, rect["w"])
        sx = box["x"] + rect["x"] + float(result["start"][0]) / scale
        sy = box["y"] + rect["y"] + float(result["start"][1]) / scale
        ex = box["x"] + rect["x"] + float(result["end"][0]) / scale
        ey = box["y"] + rect["y"] + float(result["end"][1]) / scale
        path = bs.drag((sx, sy), (ex, ey), session_id=sid)
        pages += 1
        prompts.append(prompt)
        log(
            f"letter page {pages}: dragged ({sx:.1f},{sy:.1f}) -> "
            f"({ex:.1f},{ey:.1f}) ({len(path)} pts)"
        )

        # Wait for the answer to register (Skip -> Verify/Next) or for the
        # challenge to auto-submit and hand back a token.
        action = None
        prompt_changed = False
        deadline = time.time() + 6.0
        while time.time() < deadline:
            token, gid = read_token(bs, sid)
            if len(token) > 100:
                break
            matched = attach_challenge2(bs, box)
            if matched:
                csid, info, _tid = matched
                action = _footer_action(bs, csid, info)
                if action:
                    break
                txt2 = ((info.get("text") or "").split("\n") or [""])[0].strip()
                if txt2 and txt2 != prompt:
                    prompt_changed = True
                    break
            time.sleep(0.25)
        if len(token) > 100:
            break
        if prompt_changed:
            time.sleep(0.4)
            continue
        if not action:
            status(phase="letter_no_action", page=pages)
            return {
                "ok": False, "reason": "no_action", "pages": pages,
                "prompts": prompts,
            }
        kind, btn_xy = action
        click(bs, sid, box["x"] + btn_xy["x"], box["y"] + btn_xy["y"])
        log(f"letter page {pages}: clicked {kind}")
        token, gid = wait_token(bs, sid, 10.0)
        if len(token) > 100:
            break
        matched = attach_challenge2(bs, box)
        if matched:
            txt2 = ((matched[1].get("text") or "").split("\n") or [""])[0].strip()
            if txt2 and txt2 != prompt:
                time.sleep(0.4)
                continue
        if kind == "next":
            time.sleep(0.5)
            continue
        return {
            "ok": False, "reason": "no_token", "pages": pages,
            "prompts": prompts,
        }

    if len(token) <= 100:
        token, gid = read_token(bs, sid)
    ok = len(token) > 100
    return {
        "ok": ok,
        "reason": "" if ok else "no_token",
        "token": token,
        "gid": gid,
        "pages": pages,
        "prompts": prompts,
        "token_ts": time.time(),
    }


def run_shape_outline_challenge(
    bs: CDP, sid: str, box: dict, *, max_pages: int = 2
) -> dict:
    """Solve "Drag each shape to its matching outline" boards.

    The canvas has a colourful board with white outline polyiamonds on the
    left and filled striped shapes in a tray on the right.  Each tray shape is
    dragged onto the outline with the same silhouette; the footer then flips
    from Skip to Verify (or the challenge advances/submits by itself).
    """
    from steamgen.solvers.shape_outline import analyze_shape_outline

    out_dir = current_out() / "shape_outline"
    out_dir.mkdir(parents=True, exist_ok=True)
    token = ""
    gid = ""
    prompts: list[str] = []
    pages = 0
    while pages < max_pages:
        matched = attach_challenge2(bs, box)
        if not matched:
            return {"ok": False, "reason": "no_target", "pages": pages}
        csid, info, _tid = matched
        rect = canvas_rect(info)
        if rect is None:
            return {"ok": False, "reason": "no_canvas", "pages": pages}
        prompt = ((info.get("text") or "").split("\n") or [""])[0].strip()
        if not looks_like_shape_outline(prompt):
            # hCaptcha may serve another family on the next round (or after a
            # rejected answer).  Hand the live board to that family's solver.
            delegated = None
            if looks_like_odd(prompt):
                delegated = run_odd_row_challenge(bs, sid, box)
            elif looks_like_count_grid(prompt):
                delegated = run_count_challenge(bs, sid, box)
            elif looks_like_letter_drag(prompt):
                delegated = run_letter_drag_challenge(bs, sid, box)
            if delegated is not None:
                merged = dict(delegated)
                merged["pages"] = pages + int(delegated.get("pages") or 0)
                merged["prompts"] = (
                    prompts
                    + ([prompt] if prompt else [])
                    + list(delegated.get("prompts") or [])
                )
                return merged
            return {
                "ok": False, "reason": "unsupported_prompt",
                "pages": pages, "prompt": prompt,
            }
        page = {
            "x": box["x"] + rect["x"],
            "y": box["y"] + rect["y"],
            "w": rect["w"],
            "h": rect["h"],
        }
        img = None
        result: dict = {"ok": False, "reason": "no_capture"}
        for _attempt in range(20):
            img = capture_canvas(
                bs, sid, csid, page, out_dir / f"p{pages + 1}.png"
            )
            if img is not None and not canvas_is_blank(img):
                result = analyze_shape_outline(
                    img, prompt, debug_path=out_dir / f"p{pages + 1}_vis.png"
                )
                if result.get("ok"):
                    break
            time.sleep(0.4)
        if not result.get("ok") and canvas_is_blank(img):
            result = {"ok": False, "reason": "challenge_blank"}
        (out_dir / f"p{pages + 1}_plan.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
        )
        log(
            f"shape-outline page {pages + 1}: prompt={prompt!r} "
            f"ok={result.get('ok')} moves={json.dumps(result.get('moves'))} "
            f"reason={result.get('reason')!r}"
        )
        if not result.get("ok") or img is None:
            return {
                "ok": False,
                "reason": result.get("reason") or "shape_outline_failed",
                "pages": pages,
                "prompt": prompt,
                "detail": result,
            }

        scale = img.shape[1] / max(1, rect["w"])
        for move in result.get("moves") or []:
            sx = box["x"] + rect["x"] + float(move["start"][0]) / scale
            sy = box["y"] + rect["y"] + float(move["start"][1]) / scale
            ex = box["x"] + rect["x"] + float(move["end"][0]) / scale
            ey = box["y"] + rect["y"] + float(move["end"][1]) / scale
            path = bs.drag((sx, sy), (ex, ey), session_id=sid)
            log(
                f"shape-outline page {pages + 1}: dragged "
                f"({sx:.1f},{sy:.1f}) -> ({ex:.1f},{ey:.1f}) "
                f"({len(path)} pts)"
            )
            time.sleep(0.35)
        pages += 1
        prompts.append(prompt)

        action = None
        prompt_changed = False
        deadline = time.time() + 8.0
        while time.time() < deadline:
            token, gid = read_token(bs, sid)
            if len(token) > 100:
                break
            matched = attach_challenge2(bs, box)
            if matched:
                csid, info, _tid = matched
                action = _footer_action(bs, csid, info)
                if action:
                    break
                txt2 = ((info.get("text") or "").split("\n") or [""])[0].strip()
                if txt2 and txt2 != prompt:
                    prompt_changed = True
                    break
            time.sleep(0.25)
        if len(token) > 100:
            break
        if prompt_changed:
            time.sleep(0.4)
            continue
        if not action:
            status(phase="shape_outline_no_action", page=pages)
            return {
                "ok": False, "reason": "no_action", "pages": pages,
                "prompts": prompts,
            }
        kind, btn_xy = action
        click(bs, sid, box["x"] + btn_xy["x"], box["y"] + btn_xy["y"])
        log(f"shape-outline page {pages}: clicked {kind}")
        token, gid = wait_token(bs, sid, 10.0)
        if len(token) > 100:
            break
        matched = attach_challenge2(bs, box)
        if matched:
            txt2 = ((matched[1].get("text") or "").split("\n") or [""])[0].strip()
            if txt2 and txt2 != prompt:
                time.sleep(0.4)
                continue
        if kind == "next":
            time.sleep(0.5)
            continue
        return {
            "ok": False, "reason": "no_token", "pages": pages,
            "prompts": prompts,
        }

    if len(token) <= 100:
        token, gid = read_token(bs, sid)
    ok = len(token) > 100
    return {
        "ok": ok,
        "reason": "" if ok else "no_token",
        "token": token,
        "gid": gid,
        "pages": pages,
        "prompts": prompts,
        "token_ts": time.time(),
    }


def run_point_challenge(bs: CDP, sid: str, box: dict, max_pages: int = 3) -> dict:
    """Solve point pages, clicking Verify (or Next) after each, until a token."""
    token, gid = "", ""
    frame = None
    prompts: list[str] = []
    pages = 0
    while pages < max_pages:
        pages += 1
        solved = solve_point_page(bs, sid, box, f"p{pages}")
        stage = solved.get("stage")
        if stage != "clicked":
            status(phase=f"point_{stage}", page=pages)
            return {"ok": False, "reason": stage, "pages": pages}
        frame = solved["frame"]
        prompts.append(solved["prompt"])

        # Clicks enable the footer action a moment later.
        action = None
        deadline = time.time() + 4.0
        while time.time() < deadline:
            matched = attach_challenge2(bs, box)
            if not matched:
                break
            _, info, _ = matched
            act = point_buttons(info)
            if act:
                action = act
                break
            time.sleep(0.25)
        token, gid = read_token(bs, sid)
        if len(token) > 100:
            break
        if not action:
            status(phase="point_no_action", page=pages)
            return {"ok": False, "reason": "no_action", "pages": pages}
        kind, btn = action
        click(
            bs, sid,
            int(round(box["x"] + btn["r"]["x"] + btn["r"]["w"] / 2)),
            int(round(box["y"] + btn["r"]["y"] + btn["r"]["h"] / 2)),
        )
        log(f"point page {pages}: clicked {kind} {btn.get('label')!r}")
        if kind == "next":
            time.sleep(1.0)
            continue

        # Verify: the next page or the token arrives shortly.
        moved = False
        started = time.time()
        while time.time() - started < 20:
            token, gid = read_token(bs, sid)
            if len(token) > 100:
                break
            if time.time() - started < 1.2:
                time.sleep(0.4)
                continue
            try:
                new = shot_box(bs, sid, box, current_out() / f"point_p{pages}_after.png")
            except Exception:  # noqa: BLE001
                new = None
            if new is not None and float(new.std()) > 8 and strip_diff(frame, new) > 8:
                matched = attach_challenge2(bs, box)
                if matched:
                    txt = (matched[1].get("text") or "").lower()
                    if "electric" in txt:
                        moved = True
                        break
            time.sleep(0.5)
        if len(token) > 100:
            break
        if not moved:
            status(phase="point_no_token", page=pages)
            return {"ok": False, "reason": "no_token", "pages": pages}
        nb, _ = challenge_box(bs, sid)
        if nb:
            box = nb
        time.sleep(0.3)

    token, gid = read_token(bs, sid)
    return {
        "ok": len(token) > 100,
        "token": token,
        "gid": gid,
        "pages": pages,
        "prompts": prompts,
        "token_ts": time.time(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cdp-url",
        default=None,
        help="browser CDP endpoint (default 127.0.0.1:8080 Steam CEF; "
        "point this at an isolated browser, e.g. a hidden-desktop profile)",
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--submit", action="store_true", help="submit the join form after solving")
    ap.add_argument(
        "--http-submit",
        action="store_true",
        help="with --submit, POST ajaxverifyemail via requests using the "
             "browser's cookies and solved token (hybrid mode)",
    )
    ap.add_argument(
        "--allow-drag",
        action="store_true",
        help="actually drag the jigsaw piece (default: solve and report only)",
    )
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument(
        "--jigsaw-force", type=int, default=None,
        help="force this 0-based tray piece on an ambiguous jigsaw board",
    )
    ap.add_argument(
        "--email", default=None,
        help="fixed signup address (skips DuckDuckGo alias generation)",
    )
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--duck", action="store_true",
        help="force a fresh @duck.com alias for this run",
    )
    grp.add_argument(
        "--no-duck", action="store_true",
        help="use the built-in EMAIL even when DDG_EMAIL_TOKEN is set",
    )
    args = ap.parse_args(argv)
    browser = (args.cdp_url or BROWSER).rstrip("/")

    classifier = ClipStrings()
    log(f"CLIP ready on {classifier.device}")

    if args.self_test:
        ims = [
            cv2.imread(str(current_out() / "instr_tiles" / f"tile_{i:02d}.png"))
            for i in range(1, 10)
        ]
        probs = classifier.probabilities(ims)
        masses = classifier.masses(probs)
        scores = classifier.scores(probs)
        chosen = classifier.select(scores)
        for i in range(9):
            log(f"tile {i + 1}: {classifier.describe(probs, i)}")
        log(
            "masses=" + ", ".join(f"{m:.3f}" for m in masses)
            + " | scores=" + ", ".join(f"{s:.3f}" for s in scores)
        )
        log(f"SELF-TEST selected: {[i + 1 for i in chosen]}")
        return 0

    if args.email and args.duck:
        log("--email and --duck are mutually exclusive")
        return 2
    try:
        email, duck_alias = resolve_email(
            args.email, duck=args.duck, no_duck=args.no_duck
        )
    except DuckAliasError as exc:
        log(f"email alias failed: {exc}")
        status(phase="email_alias_failed", error=str(exc))
        return 10
    log(
        "signup email: " + email
        + (" (fresh duck alias)" if duck_alias else "")
    )
    status(email=email, duck_alias=duck_alias)

    if browser == "http://127.0.0.1:8080":
        if not ensure_window_visible():
            return 2
    time.sleep(0.4)
    warm_point_solver()

    version = requests.get(f"{browser}/json/version", timeout=10).json()
    bs = CDP(version["webSocketDebuggerUrl"])
    try:
        sid = attach_join(bs)
        box = reload_and_fill(bs, sid, email)
        tok, gid = read_token(bs, sid)
        if len(tok) > 100:
            status(phase="token", gid=gid, token_len=len(tok))
            return submit_or_save(
                bs, sid, token=tok, gid=gid, token_ts=time.time(),
                prompts="auto-after-load", notes={"auto_pass": True},
                submit=args.submit, email=email, http_submit=args.http_submit,
            )
        status(phase="checkbox")
        click(bs, sid, box["x"] + 31, box["y"] + 38)
        log(f"clicked checkbox at ({box['x'] + 31},{box['y'] + 38})")

        challenge = None
        extra_clicks = 0
        next_reclick = time.time() + 7.0
        for i in range(48):
            time.sleep(0.5)
            if token_len(bs, sid) > 100:
                tok, gid = read_token(bs, sid)
                status(phase="token", gid=gid, token_len=len(tok))
                return submit_or_save(
                    bs, sid, token=tok, gid=gid, token_ts=time.time(),
                    prompts="auto-pass", notes={"auto_pass": True},
                    submit=args.submit, email=email, http_submit=args.http_submit,
                )
            challenge, fs = challenge_box(bs, sid)
            if challenge:
                log(f"challenge after {(i + 1) * 0.5:.1f}s: {json.dumps(challenge)}")
                break
            # Occasionally the first checkbox click lands before hCaptcha's
            # challenge iframe is ready and nothing opens (the iframe sits at
            # y=-9999).  Re-click the visible checkbox a couple of times
            # before declaring "no challenge".
            if (
                extra_clicks < 2
                and time.time() >= next_reclick
                and any(
                    280 <= f["w"] <= 330 and 60 <= f["h"] <= 95 and f["y"] >= 0
                    for f in fs
                )
            ):
                click(bs, sid, box["x"] + 31, box["y"] + 38)
                extra_clicks += 1
                next_reclick = time.time() + 7.0
                log(f"re-clicked checkbox after {(i + 1) * 0.5:.1f}s without challenge")
        if not challenge:
            log("no challenge appeared; frames=" + json.dumps(frames(bs, sid)))
            status(phase="no_challenge")
            return 3

        matched_info = attach_challenge2(bs, challenge)
        if matched_info:
            fam_text = matched_info[1].get("text") or ""
            log(
                "family: " + classify_family(fam_text, matched_info[1])
                + f" prompt={(fam_text.splitlines() or [''])[0][:90]!r}"
            )

        # ---- point boards (520x570, no tile buttons) --------------------
        if challenge["w"] >= 470:
            prompt_text = ""
            observed_prompt = ""
            started_wait = time.time()
            deadline = started_wait + 20
            while time.time() < deadline:
                matched = attach_challenge2(bs, challenge)
                if matched:
                    txt = matched[1].get("text") or ""
                    first = (txt.split("\n") or [""])[0].strip()
                    if first:
                        observed_prompt = first
                    if supported_prompt(first):
                        prompt_text = first
                        break
                    # A non-empty unsupported prompt will not change family
                    # while the same board is open; fail fast so the caller can
                    # retry instead of burning the full 20s wait.
                    if first and time.time() - started_wait >= 1.0:
                        break
                time.sleep(0.4)
            if not prompt_text:
                # The challenge iframe sometimes finishes rendering just after
                # the loop ends; one last read avoids a false "unsupported".
                matched = attach_challenge2(bs, challenge)
                if matched:
                    txt = matched[1].get("text") or ""
                    first = (txt.split("\n") or [""])[0].strip()
                    if first:
                        observed_prompt = first
                    if supported_prompt(first):
                        prompt_text = first

            # ---- hexagon jigsaw drag (capture-only unless --allow-drag) --
            if prompt_text and looks_like_jigsaw(prompt_text):
                log(f"jigsaw challenge: {prompt_text!r} box={json.dumps(challenge)}")
                result = run_jigsaw_challenge(
                    bs, sid, challenge,
                    allow_drag=args.allow_drag,
                    force_piece=args.jigsaw_force,
                )
                status(
                    phase=(
                        "jigsaw_solved" if result.get("token")
                        else "jigsaw_dry" if result.get("dragged") is False
                        else "jigsaw_placed" if result.get("placed")
                        else "jigsaw_" + str(result.get("reason", "failed"))
                    ),
                    gid=result.get("gid"),
                    plan=result.get("plan"),
                )
                if not result["ok"]:
                    log(f"jigsaw failed: {result.get('reason')}")
                    try:
                        dump_challenge_visuals(
                            bs, sid, challenge, current_out() / "unsupported_debug"
                        )
                    except Exception as exc:  # noqa: BLE001
                        log(f"challenge dump failed: {exc!r}")
                    return 9
                if not result.get("token"):
                    log(
                        "jigsaw done: "
                        + ("piece moved" if result.get("advanced") else "not dragged")
                        + " (no token)"
                    )
                    return 0
                log(f"jigsaw solved: token len={len(result['token'])}")
                return submit_or_save(
                    bs, sid,
                    token=result["token"], gid=result["gid"],
                    token_ts=time.time(), prompts=prompt_text,
                    notes={"jigsaw": True, "plan": result.get("plan")},
                    submit=args.submit, email=email, http_submit=args.http_submit,
                )

            if prompt_text and looks_like_odd(prompt_text):
                log(f"odd challenge: {prompt_text!r} box={json.dumps(challenge)}")
                result = run_odd_row_challenge(bs, sid, challenge, args.pages)
                status(
                    phase="token" if result["ok"] else f"odd_{result.get('reason')}",
                    gid=result.get("gid"),
                    token_len=len(result.get("token") or ""),
                    pages=result.get("pages"),
                )
                if not result["ok"]:
                    log(f"odd solve failed: {result.get('reason')}")
                    try:
                        dump_challenge_visuals(
                            bs, sid, challenge, current_out() / "unsupported_debug"
                        )
                    except Exception as exc:  # noqa: BLE001
                        log(f"challenge dump failed: {exc!r}")
                    if result.get("reason") in ("challenge_error", "challenge_blank"):
                        return EXIT_CHALLENGE_EGRESS
                    return 7
                log(f"odd solved: token len={len(result['token'])}")
                return submit_or_save(
                    bs, sid,
                    token=result["token"], gid=result["gid"],
                    token_ts=result["token_ts"],
                    prompts=" | ".join(result["prompts"]) or prompt_text,
                    notes={"odd_row": True, "pages": result["pages"]},
                    submit=args.submit, email=email, http_submit=args.http_submit,
                )

            if prompt_text and looks_like_letter_drag(prompt_text):
                log(f"letter challenge: {prompt_text!r} box={json.dumps(challenge)}")
                result = run_letter_drag_challenge(bs, sid, challenge)
                status(
                    phase="token" if result["ok"] else f"letter_{result.get('reason')}",
                    gid=result.get("gid"),
                    token_len=len(result.get("token") or ""),
                    pages=result.get("pages"),
                )
                if not result["ok"]:
                    log(f"letter solve failed: {result.get('reason')} detail={result.get('detail')}")
                    try:
                        slug = re.sub(
                            r"[^a-z0-9]+", "_", prompt_text.lower()
                        ).strip("_")[:40] or "letter"
                        debug_dir = current_out() / "unsupported_debug" / f"{int(time.time())}_letter_{slug}"
                        dump_challenge_visuals(bs, sid, challenge, debug_dir)
                    except Exception as exc:  # noqa: BLE001
                        log(f"challenge dump failed: {exc!r}")
                    if result.get("reason") in ("challenge_error", "challenge_blank"):
                        return EXIT_CHALLENGE_EGRESS
                    return 7
                log(f"letter solved: token len={len(result['token'])}")
                return submit_or_save(
                    bs, sid,
                    token=result["token"], gid=result["gid"],
                    token_ts=result["token_ts"],
                    prompts=" | ".join(result["prompts"]) or prompt_text,
                    notes={"letter_drag": True, "pages": result["pages"]},
                    submit=args.submit, email=email, http_submit=args.http_submit,
                )

            if prompt_text and looks_like_shape_outline(prompt_text):
                log(f"shape-outline challenge: {prompt_text!r} box={json.dumps(challenge)}")
                result = run_shape_outline_challenge(bs, sid, challenge)
                status(
                    phase="token" if result["ok"] else f"shape_outline_{result.get('reason')}",
                    gid=result.get("gid"),
                    token_len=len(result.get("token") or ""),
                    pages=result.get("pages"),
                )
                if not result["ok"]:
                    log(
                        "shape-outline solve failed: "
                        f"{result.get('reason')} detail={result.get('detail')}"
                    )
                    try:
                        slug = re.sub(
                            r"[^a-z0-9]+", "_", prompt_text.lower()
                        ).strip("_")[:40] or "shape_outline"
                        debug_dir = (
                            current_out()
                            / "unsupported_debug"
                            / f"{int(time.time())}_shape_{slug}"
                        )
                        dump_challenge_visuals(bs, sid, challenge, debug_dir)
                    except Exception as exc:  # noqa: BLE001
                        log(f"challenge dump failed: {exc!r}")
                    if result.get("reason") in ("challenge_error", "challenge_blank"):
                        return EXIT_CHALLENGE_EGRESS
                    return 7
                log(f"shape-outline solved: token len={len(result['token'])}")
                return submit_or_save(
                    bs, sid,
                    token=result["token"], gid=result["gid"],
                    token_ts=result["token_ts"],
                    prompts=" | ".join(result["prompts"]) or prompt_text,
                    notes={"shape_outline": True, "pages": result["pages"]},
                    submit=args.submit, email=email, http_submit=args.http_submit,
                )

            if prompt_text and looks_like_count_grid(prompt_text):
                log(f"count challenge: {prompt_text!r} box={json.dumps(challenge)}")
                result = run_count_challenge(bs, sid, challenge, args.pages)
                status(
                    phase="token" if result["ok"] else f"count_{result.get('reason')}",
                    gid=result.get("gid"),
                    token_len=len(result.get("token") or ""),
                    pages=result.get("pages"),
                )
                if not result["ok"]:
                    log(f"count solve failed: {result.get('reason')}")
                    try:
                        dump_challenge_visuals(
                            bs, sid, challenge, current_out() / "unsupported_debug"
                        )
                    except Exception as exc:  # noqa: BLE001
                        log(f"challenge dump failed: {exc!r}")
                    if result.get("reason") in ("challenge_error", "challenge_blank"):
                        return EXIT_CHALLENGE_EGRESS
                    return 7
                log(f"count solved: token len={len(result['token'])}")
                return submit_or_save(
                    bs, sid,
                    token=result["token"], gid=result["gid"],
                    token_ts=result["token_ts"],
                    prompts=" | ".join(result["prompts"]) or prompt_text,
                    notes={"count_grid": True, "pages": result["pages"]},
                    submit=args.submit, email=email, http_submit=args.http_submit,
                )

            if not prompt_text:
                unsupported = observed_prompt or prompt_text
                slug = re.sub(r"[^a-z0-9]+", "_", unsupported.lower()).strip("_")[:48] or "no_prompt"
                debug_dir = current_out() / "unsupported_debug" / f"{int(time.time())}_{slug}"
                shot_box(bs, sid, challenge, current_out() / "point_no_prompt.png")
                try:
                    dump_challenge_visuals(bs, sid, challenge, debug_dir)
                except Exception as exc:  # noqa: BLE001
                    log(f"challenge dump failed: {exc!r}")
                status(phase="point_unsupported", prompt=unsupported)
                log(f"point prompt not recognized: {unsupported!r}")
                return 5

            log(f"point challenge: {prompt_text!r} box={json.dumps(challenge)}")
            result = run_point_challenge(bs, sid, challenge, args.pages)
            status(
                phase="token" if result["ok"] else f"point_{result.get('reason')}",
                gid=result.get("gid"), token_len=len(result.get("token") or ""),
                pages=result.get("pages"),
            )
            if not result["ok"]:
                log(f"point solve failed: {result.get('reason')}")
                return 7

            token = result["token"]
            gid = result["gid"]
            return submit_or_save(
                bs, sid,
                token=token, gid=gid, token_ts=result["token_ts"],
                prompts=" | ".join(result["prompts"]),
                notes={"point": True, "pages": result["pages"]},
                submit=args.submit, email=email, http_submit=args.http_submit,
            )

        # ---- 3x3 grid boards (instruments) -----------------------------
        # wait for tile images to populate
        matched = None
        for _ in range(10):
            time.sleep(0.35)
            matched = attach_challenge(bs, challenge)
            if matched:
                break
        if not matched:
            log("no matching challenge target")
            try:
                dump_challenge_visuals(bs, sid, challenge, current_out() / "unsupported_debug")
            except Exception as exc:  # noqa: BLE001
                log(f"challenge dump failed: {exc!r}")
            status(phase="no_target")
            return 4
        csid, info, tid = matched
        prompt = (info.get("text") or "").replace("\n", " | ")
        log(f"prompt: {prompt[:180]} | tiles={len(info['tiles'])}")

        prompt_l = prompt.lower()
        if "instrument" not in prompt_l or "string" not in prompt_l:
            status(phase="unsupported", prompt=prompt)
            try:
                dump_challenge_visuals(bs, sid, challenge, current_out() / "unsupported_debug")
            except Exception as exc:  # noqa: BLE001
                log(f"challenge dump failed: {exc!r}")
            try:
                shot = bs.send(
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "clip": {
                            "x": challenge["x"],
                            "y": challenge["y"],
                            "width": challenge["w"],
                            "height": challenge["h"],
                            "scale": 1,
                        },
                    },
                    session_id=sid,
                )
                (current_out() / "unsupported_challenge.png").write_bytes(
                    base64.b64decode(shot["data"])
                )
            except Exception as exc:  # noqa: BLE001
                log(f"unsupported screenshot failed: {exc!r}")
            return 5

        # capture (retry once if a tile is uniform/white)
        crops = []
        for attempt in range(3):
            crops = capture_tiles(bs, sid, challenge, info["tiles"])
            blank = [
                k for k, im in enumerate(crops)
                if im is not None and float(im.std()) < 6.0
            ]
            log(f"capture attempt {attempt + 1}: blank={blank}")
            if not blank:
                break
            time.sleep(0.7)

        save_montage(crops, current_out() / "solver_tiles.png")
        probs = classifier.probabilities(crops)
        masses = classifier.masses(probs)
        scores = classifier.scores(probs)
        chosen = classifier.select(scores)
        for i in range(len(crops)):
            log(f"tile {i + 1}: {classifier.describe(probs, i)}")
        status(
            phase="classified",
            prompt=prompt,
            masses=[float(m) for m in masses],
            scores=[float(s) for s in scores],
            selected=[i + 1 for i in chosen],
        )

        for idx in chosen:
            tile = info["tiles"][idx]
            r = tile["r"]
            click(
                bs, sid,
                challenge["x"] + r["x"] + r["w"] // 2,
                challenge["y"] + r["y"] + r["h"] // 2,
            )
            log(f"clicked tile {idx + 1}")
            time.sleep(0.22)

        # confirm the bottom-right button is Verify, not Skip
        verify = ev(
            bs,
            csid,
            r"""(() => {
              const R=e=>{const b=e.getBoundingClientRect();
                return {x:Math.round(b.x),y:Math.round(b.y),
                w:Math.round(b.width),h:Math.round(b.height)};};
              const bs=[...document.querySelectorAll('button,[role=button]')];
              const v=bs.find(e=>e.getAttribute('aria-label')==='Verify Answers'
                || (e.innerText||'').trim()==='Verify');
              const s=bs.find(e=>(e.innerText||'').includes('Skip'));
              return {verify:v?R(v):null, skip:s?true:false,
                text:(document.body.innerText||'').slice(0,120)};
            })()""",
        )
        log("post-select " + json.dumps(verify, ensure_ascii=True)[:400])
        if not verify or not verify.get("verify"):
            log("Verify button not available (challenge likely timed out)")
            status(phase="verify_missing")
            return 6
        vr = verify["verify"]
        click(bs, sid, challenge["x"] + vr["x"] + vr["w"] // 2,
              challenge["y"] + vr["y"] + vr["h"] // 2)
        log("clicked Verify")

        deadline = time.time() + 30
        token = ""
        gid = ""
        while time.time() < deadline:
            time.sleep(0.5)
            token, gid = read_token(bs, sid)
            if len(token) > 100:
                break
        status(phase="token" if len(token) > 100 else "no_token", gid=gid,
               token_len=len(token))
        if len(token) > 100:
            save_token(
                token, gid, prompt, [i + 1 for i in chosen],
                {
                    "masses": [float(m) for m in masses],
                    "scores": [float(s) for s in scores],
                },
            )
            return 0
        log(f"no token after Verify (len={len(token)})")
        return 7
    finally:
        bs.close()


if __name__ == "__main__":
    sys.exit(main())
