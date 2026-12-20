"""Riot Games sign-in + hCaptcha runner (system Chrome).

Two engines are available:

``--native`` (recommended for real logins, Windows)
    Launches plain system Chrome on a dedicated persistent profile (no
    Playwright/CDP, no automation flags) at ``https://www.riotgames.com/en``,
    clicks the site's Sign In button, and fills/submits Riot's sign-in form
    with Windows input.  The invisible hCaptcha passes without a challenge
    (CDP-controlled browsers trigger a visible challenge and Riot answers
    ``auth_failure`` even for valid credentials).  Riot's main-site web SSO
    flow returns logged in without an emailed-code prompt (unlike the
    ``account.riotgames.com`` flow).  With ``--background`` Chrome runs on an
    isolated hidden Windows desktop instead of taking foreground focus.  If
    Riot ever does show the emailed-code ``Verification Required`` screen, the
    runner stops there; foreground mode leaves that window open for the
    operator, while background mode closes it without typing a code.  Never
    submits more than once.

``playwright`` (default, hCaptcha board research)
    Opens Riot's web SSO sign-in page (``prod-xsso-riotgames``) with a fresh
    PKCE pair/state per run, fills the credentials supplied through
    ``RIOT_USER`` / ``RIOT_PASS``, submits once and waits for hCaptcha's visible
    challenge iframe (or handles an invisible pass straight from the login
    response).  The challenge is then classified and analysed.  Without
    ``--submit`` nothing is clicked on the board: the runner records the exact
    plan it *would* execute.

Supported boards
----------------
``size_grid``    prompt ``Click all items bigger/smaller than the reference
                 object``; 3x3 ``.task`` tiles + header reference ``.image``.
``identify_grid`` prompt ``Identify everything that you can see in the example
                 image``; 3x3 ``.task`` tiles + header example image.
``electricity``  prompt ``Select the item that uses electricity to work`` or
                 household prompts (``Select the item or pet commonly found
                 at home``); one 500x470 CSS (1000x940 backing) canvas, often
                 two pages.
``towers``       prompt ``Click on the TWO shortest towers`` (or tallest); one
                 500x470 CSS (1000x940 backing) canvas, often two pages.
``animal_scene`` prompt ``Click the animal with paws``; one 500x470 CSS
                 (1000x940 backing) canvas, often two pages.
``shape_drag``   prompt ``Move the <object> into the empty slot matching its
                 shape``; one 1000x940 canvas, one drag then Verify.
``odd_row``      prompt ``Click the object that is different from its row``;
                 one 1000x940 canvas with a 4x4 grid, usually two pages.  Page 1
                 has no Verify/Next button: the board is expected to advance by
                 itself after the per-row clicks, so the runner waits for a new
                 page (or a primary button) and fails closed if neither lands.

Gating
------
* Capture-only (default) never issues a mouse event against the challenge and
  never presses Skip/Verify/Next.
* ``--submit`` clicks the solver's tiles/points (humanised), then exactly one
  primary Verify/Next button per page and polls for the hCaptcha token.  For
  ``odd_row`` it solves up to ``pages`` (normally 2) boards in sequence: click
  each page's points, take one primary button when present, otherwise wait for
  the page indicator/canvas to change before re-reading and solving the next
  page.  Skip is never a candidate.
* Unsupported family, unavailable solver or empty target list all fail closed
  (non-zero exit, no clicks).

Secrets
-------
Credentials are read from the environment only.  Saved artifacts contain no
passwords, cookies, hCaptcha tokens, login tokens or access tokens - only
booleans, statuses, solver output, challenge media URLs and the account's
display name (``game_name#tag_line``).  The login token and access token live
only in process/browser memory for the duration of the run.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import random
import re
import secrets
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, urlencode, urlparse

from steamgen.riot.board import (
    FAMILY_ANIMAL,
    FAMILY_ELECTRICITY,
    FAMILY_IDENTIFY_GRID,
    FAMILY_ODD_ROW,
    FAMILY_SHAPE_DRAG,
    FAMILY_SIZE_GRID,
    FAMILY_TOWERS,
    FAMILY_UNSUPPORTED,
    DEFAULT_CANVAS_SIZE,
    board_advanced,
    build_plan,
    canvas_point_to_page,
    classify_board,
    css_url,
    sanitize,
    strip_media,
)
from steamgen.riot.browser import configure_profile, resolve_chrome_path
from steamgen.riot.native_chrome import (
    REDACT_FORM_BOX,
    REDACT_POPUP_BOX,
    LOGIN_ERROR_BAD_CREDENTIALS,
    LOGIN_ERROR_CAPTCHA_CHALLENGE,
    RIOT_HOME_TITLE,
    SIGNIN_TITLE,
    VERIFICATION_TITLE,
    NativeChrome,
    available as native_available,
)
from steamgen.riot.solvers import DEFAULT_ANALYZERS, SolverUnavailable

ROOT = Path(__file__).resolve().parents[3]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ARTIFACT_ROOT = ROOT / "artifacts" / "runs" / "riot_solve"

# Riot's identity API (display-name lookup only; tokens stay in memory).
AUTH_BASE = "https://auth.riotgames.com"
AUTHORIZATION_URL = f"{AUTH_BASE}/api/v1/authorization"
LOGIN_TOKEN_URL = f"{AUTH_BASE}/api/v1/login-token"
TOKEN_URL = f"{AUTH_BASE}/token"
USERINFO_URL = f"{AUTH_BASE}/userinfo"

# Real web SSO flow (same one the Riot website / account page uses).  The old
# native riot-client URL with a static PKCE challenge was rejected with
# auth_failure; this flow generates a fresh S256 pair per run and mirrors the
# authenticated.riotgames.com request shape observed in a normal browser.
WEB_CLIENT_ID = "prod-xsso-riotgames"
WEB_REDIRECT_URI = "https://xsso.riotgames.com/redirect"
WEB_SCOPE = "openid account email offline_access"
WEB_AUTHORIZE_URL = "https://auth.riotgames.com/authorize"
AUTHENTICATE_URL = "https://authenticate.riotgames.com/"
REAL_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
)
DEFAULT_PROFILE_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
    / "steamgen"
    / "riot-profile"
)
# Dedicated profile for the native (non-CDP) login path; kept separate from
# the Playwright profile so browser-trust state is not mixed.
NATIVE_PROFILE_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
    / "steamgen"
    / "riot-profile-native"
)
NATIVE_HOME_URL = "https://www.riotgames.com/en"

USER_SELECTOR = 'input[data-testid="input-username"]'
PASS_SELECTOR = 'input[data-testid="input-password"]'
SIGNIN_SELECTOR = 'button[data-testid="btn-signin-submit"]'
PRIMARY_SELECTOR = ".button-submit"

PRIMARY_LABELS = ("verify", "next", "submit", "continue", "check", "done", "confirm")
BLOCKED_LABELS = ("skip", "cancel", "back", "close", "refresh", "report")

# Odd-row boards auto-advance after the per-row clicks; poll this long for a
# new page or a primary button before failing closed.
ODD_ROW_TRANSITION_TIMEOUT_MS = 6000
ODD_ROW_TRANSITION_POLL_MS = 250
# Animal/electricity area-select boards load page 2 after clicking Next.
CANVAS_TRANSITION_TIMEOUT_MS = 8000
CANVAS_TRANSITION_POLL_MS = 250

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NO_CREDENTIALS = 2
EXIT_UNSUPPORTED = 3
EXIT_SOLVER_UNAVAILABLE = 4
EXIT_NO_TARGETS = 5
EXIT_NO_CHALLENGE = 6
EXIT_LOGIN_FAILED = 7
EXIT_VERIFICATION_REQUIRED = 8

TOKEN_LEN_JS = r"""
() => {
  const el = document.querySelector('[name="h-captcha-response"]');
  return el && el.value ? el.value.length : 0;
}
"""

# One dump per board read.  Everything is geometry/text/media only - no
# cookies, no tokens, no form values.
BOARD_JS = r"""
() => {
  const cssUrl = (value) => {
    if (!value) return '';
    const m = /url\(\s*(['"]?)(.*?)\1\s*\)/.exec(value);
    if (m) return (m[2] || '').trim();
    const v = String(value).trim();
    return (v.startsWith('http') || v.startsWith('data:')) ? v : '';
  };
  const bg = (el) => {
    if (!el) return '';
    try { return getComputedStyle(el).backgroundImage || ''; } catch (e) { return ''; }
  };
  const rect = (el) => {
    const b = el.getBoundingClientRect();
    return { x: b.x, y: b.y, w: b.width, h: b.height };
  };
  const promptEl = document.querySelector('.prompt-text')
    || document.querySelector('#prompt-question');
  const prompt = promptEl ? (promptEl.innerText || promptEl.textContent || '').trim() : '';

  const tasks = [...document.querySelectorAll('.task')].map((task, index) => {
    const inner = task.querySelector('.image');
    return {
      index,
      aria: task.getAttribute('aria-label') || '',
      pressed: task.getAttribute('aria-pressed') || '',
      rect: rect(task),
      bg: cssUrl(bg(inner)),
      inner_bg: cssUrl(bg(task)),
    };
  });

  let reference = '';
  for (const el of document.querySelectorAll('.image')) {
    if (el.closest('.task')) continue;
    const url = cssUrl(bg(el));
    if (url) { reference = url; break; }
  }
  if (!reference) {
    const example = document.querySelector('.challenge-example .image')
      || document.querySelector('.examples .image');
    reference = cssUrl(bg(example));
  }

  const canvasEl = document.querySelector('canvas');
  let canvas = null;
  if (canvasEl) {
    let png = '';
    try { png = canvasEl.toDataURL('image/png'); } catch (e) { png = ''; }
    canvas = {
      rect: rect(canvasEl),
      iw: canvasEl.width,
      ih: canvasEl.height,
      png,
    };
  }

  const buttons = [];
  for (const el of document.querySelectorAll(
      'button, [role="button"], input[type="submit"], .button-submit')) {
    if (el.classList && el.classList.contains('task')) continue;
    if (el.closest('.task')) continue;
    const r = rect(el);
    if (r.w <= 1 || r.h <= 1) continue;
    let style = null;
    try { style = getComputedStyle(el); } catch (e) { style = null; }
    if (style && (style.visibility === 'hidden' || style.display === 'none')) continue;
    buttons.push({
      tag: el.tagName,
      text: (el.innerText || el.textContent || el.value || '').trim().slice(0, 80),
      aria: el.getAttribute('aria-label') || '',
      title: el.getAttribute('title') || '',
      cls: String(el.className || '').slice(0, 120),
      disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
      rect: r,
    });
  }

  const crumbs = document.querySelectorAll('.Crumb').length;
  const errorEl = document.querySelector('.error-text');
  return {
    url: String(location.href).slice(0, 300),
    prompt,
    tasks,
    reference,
    canvas,
    buttons,
    crumbs,
    error_text: errorEl ? (errorEl.innerText || '').trim().slice(0, 200) : '',
  };
}
"""


# ---------------------------------------------------------------------------
# Login helpers (web SSO + PKCE; probe mirrors the same URL)
# ---------------------------------------------------------------------------

_PROBE: Any | None = None


def _load_probe():
    """Best-effort import of the recon probe so the URL stays in one place."""
    global _PROBE
    if _PROBE is not None:
        return _PROBE or None
    path = ROOT / "scripts" / "live" / "riot_probe.py"
    if not path.is_file():
        _PROBE = False
        return None
    try:
        spec = importlib.util.spec_from_file_location("riot_probe_recon", path)
        if spec is None or spec.loader is None:
            _PROBE = False
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PROBE = module
    except Exception:  # noqa: BLE001 - fall back to the local copy
        _PROBE = False
        return None
    return _PROBE


def make_pkce() -> tuple[str, str]:
    """Return a fresh PKCE ``(code_verifier, S256 code_challenge)`` pair."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def make_auth_state() -> dict:
    """Fresh per-run PKCE/state material (kept in memory only)."""
    verifier, challenge = make_pkce()
    return {
        "code_verifier": verifier,
        "code_challenge": challenge,
        "state": secrets.token_hex(13),
    }


def login_url(auth_state: dict | None = None) -> str:
    """Build Riot's web SSO authorize URL with a dynamic PKCE challenge.

    This is the same starting point a browser uses when it signs in through
    the Riot website: ``auth.riotgames.com/authorize?...``.  Riot's server
    answers with a 303 to ``authenticate.riotgames.com/login?...`` carrying
    the correctly nested/encoded ``redirect_uri``; hand-building that second
    URL is what previously produced Riot's "Oops! Something went wrong"
    page.  When ``auth_state`` is supplied the generated verifier/challenge/
    state are stored there (in memory) so a later token exchange can use the
    matching verifier.
    """
    state = auth_state if auth_state is not None else {}
    verifier = state.get("code_verifier")
    challenge = state.get("code_challenge")
    nonce = state.get("state")
    if not (isinstance(verifier, str) and verifier and isinstance(challenge, str) and challenge):
        verifier, challenge = make_pkce()
        state["code_verifier"] = verifier
        state["code_challenge"] = challenge
    if not (isinstance(nonce, str) and nonce):
        nonce = secrets.token_hex(13)
        state["state"] = nonce
    return f"{WEB_AUTHORIZE_URL}?" + urlencode(
        {
            "client_id": WEB_CLIENT_ID,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "redirect_uri": WEB_REDIRECT_URI,
            "response_type": "code",
            "scope": WEB_SCOPE,
            "state": nonce,
        },
        quote_via=quote,
    )


def _uuid() -> str:
    import uuid  # noqa: PLC0415

    return str(uuid.uuid4())


def launch_browser(playwright, *, headed: bool = False):
    """System Chrome, headless by default, automation flags suppressed."""
    return playwright.chromium.launch(
        executable_path=CHROME,
        headless=not headed,
        args=["--disable-blink-features=AutomationControlled"],
        ignore_default_args=["--enable-automation"],
    )


def launch_persistent_context(playwright, *, headed: bool = False, profile_dir=None):
    """Dedicated persistent Chrome profile (keeps Riot device-trust cookies).

    Never point this at the user's personal browser profile; it defaults to a
    per-user ``steamgen/riot-profile`` directory under LOCALAPPDATA.
    """
    path = Path(profile_dir) if profile_dir else DEFAULT_PROFILE_DIR
    path.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "user_data_dir": str(path),
        "executable_path": CHROME,
        "headless": not headed,
        "locale": "en-US",
        "viewport": {"width": 1280, "height": 900},
        "user_agent": REAL_UA,
        "args": ["--disable-blink-features=AutomationControlled"],
        "ignore_default_args": ["--enable-automation"],
    }
    return playwright.chromium.launch_persistent_context(**kwargs)


def sign_in(
    page,
    user: str,
    password: str,
    *,
    wait_ms: int = 4500,
    auth_state: dict | None = None,
) -> None:
    """Open Riot's web SSO login page and submit the form once."""
    page.goto(login_url(auth_state), wait_until="domcontentloaded", timeout=60000)
    ready = False
    try:
        page.wait_for_selector(USER_SELECTOR, timeout=20000)
        ready = True
    except Exception:  # noqa: BLE001 - inspect the page before waiting longer
        pass
    if not ready:
        body = ""
        try:
            body = page.inner_text("body") or ""
        except Exception:  # noqa: BLE001
            body = ""
        if "Oops! Something went wrong" in body or "trouble right now" in body:
            raise RuntimeError(
                "Riot returned 'Oops! Something went wrong' instead of the "
                "sign-in form; refusing to submit credentials"
            )
        try:
            page.wait_for_selector(USER_SELECTOR, timeout=40000)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Riot sign-in form did not load; refusing to submit credentials"
            ) from exc
    page.wait_for_timeout(wait_ms)
    page.fill(USER_SELECTOR, user)
    page.fill(PASS_SELECTOR, password)
    # Mirror the normal web sign-in: keep the browser session ("Stay signed in").
    try:
        remember = page.locator('[data-testid="input-remember"]')
        if remember.count() and not remember.first.is_checked():
            remember.first.check(timeout=3000)
    except Exception:  # noqa: BLE001 - optional convenience checkbox
        pass
    page.wait_for_timeout(700)
    page.click(SIGNIN_SELECTOR, timeout=8000)


def challenge_frames(page) -> list:
    out = []
    try:
        frames = list(page.frames)
    except Exception:  # noqa: BLE001
        return out
    for frame in frames:
        try:
            if "frame=challenge" in (frame.url or ""):
                out.append(frame)
        except Exception:  # noqa: BLE001
            continue
    return out


def visible_challenge(page):
    """Return the visible hCaptcha challenge iframe, or ``None``."""
    for frame in challenge_frames(page):
        try:
            box = frame.frame_element().bounding_box()
        except Exception:  # noqa: BLE001
            box = None
        if box and box.get("width", 0) > 100:
            return frame
    return None


def wait_challenge(page, timeout: float = 20.0, *, poll_ms: int = 300):
    """Wait for the visible hCaptcha challenge iframe (width > 100)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        frame = visible_challenge(page)
        if frame is not None:
            return frame
        page.wait_for_timeout(poll_ms)
    return None


def board_ready(board: dict | None) -> bool:
    """True once the challenge board has rendered its canvas or 9 tiles."""
    board = board or {}
    canvas = board.get("canvas") or {}
    if isinstance(canvas, dict) and (canvas.get("png") or canvas.get("rect")):
        return True
    return len(board.get("tasks") or []) == 9


def wait_board_ready(page, frame, *, timeout: float = 20.0, poll_ms: int = 350) -> bool:
    """Wait past the loading spinner before reading the challenge board.

    Some hCaptcha boards paint the prompt header immediately but mount the
    canvas/tile grid a few seconds later.  Reading too early produces an empty
    board even though the challenge is healthy.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if board_ready(read_board(frame)):
                return True
        except Exception:  # noqa: BLE001 - frame still navigating
            pass
        page.wait_for_timeout(poll_ms)
    return False


# ---------------------------------------------------------------------------
# Board reading
# ---------------------------------------------------------------------------


def read_board(frame) -> dict:
    """Dump the challenge frame into the plain board dict used by ``board.py``."""
    info = frame.evaluate(BOARD_JS) or {}
    tasks = []
    for item in info.get("tasks") or []:
        rect = item.get("rect") or {}
        tasks.append(
            {
                "index": int(item.get("index") or len(tasks)),
                "aria": item.get("aria") or "",
                "pressed": item.get("pressed") or "",
                "rect": {
                    "x": float(rect.get("x") or 0),
                    "y": float(rect.get("y") or 0),
                    "w": float(rect.get("w") or 0),
                    "h": float(rect.get("h") or 0),
                },
                "bg": css_url(item.get("bg")),
                "inner_bg": css_url(item.get("inner_bg")),
            }
        )
    canvas = info.get("canvas")
    if isinstance(canvas, dict):
        rect = canvas.get("rect") or {}
        canvas = {
            "rect": {
                "x": float(rect.get("x") or 0),
                "y": float(rect.get("y") or 0),
                "w": float(rect.get("w") or 0),
                "h": float(rect.get("h") or 0),
            },
            "iw": int(canvas.get("iw") or 0),
            "ih": int(canvas.get("ih") or 0),
            "png": canvas.get("png") or "",
        }
    else:
        canvas = None
    return {
        "url": info.get("url") or "",
        "prompt": info.get("prompt") or "",
        "tasks": tasks,
        "reference": css_url(info.get("reference")),
        "canvas": canvas,
        "buttons": list(info.get("buttons") or []),
        "crumbs": int(info.get("crumbs") or 0),
        "error_text": info.get("error_text") or "",
    }


def iframe_box(frame) -> dict | None:
    """Challenge iframe bounding box in page coordinates."""
    try:
        element = frame.frame_element()
    except Exception:  # noqa: BLE001
        return None
    if element is None:
        return None
    try:
        box = element.bounding_box()
    except Exception:  # noqa: BLE001
        return None
    if not box:
        return None
    return {
        "x": float(box.get("x") or 0),
        "y": float(box.get("y") or 0),
        "width": float(box.get("width") or 0),
        "height": float(box.get("height") or 0),
    }


def canvas_page_box(frame, board: dict) -> dict | None:
    """Canvas rect (frame space) + iframe origin (page space) for mapping."""
    canvas = (board or {}).get("canvas") or {}
    rect = canvas.get("rect")
    if not rect:
        return None
    outer = iframe_box(frame) or {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}
    return {
        "rect": {
            "x": float(rect.get("x") or 0),
            "y": float(rect.get("y") or 0),
            "w": float(rect.get("w") or 0),
            "h": float(rect.get("h") or 0),
        },
        "iframe": outer,
        "iw": float(canvas.get("iw") or DEFAULT_CANVAS_SIZE[0]),
        "ih": float(canvas.get("ih") or DEFAULT_CANVAS_SIZE[1]),
        "mapped": outer["width"] > 0,
    }


# ---------------------------------------------------------------------------
# Humanised input
# ---------------------------------------------------------------------------


def human_move(page, x: float, y: float) -> None:
    try:
        page.mouse.move(x, y, steps=random.randint(9, 18))
    except TypeError:
        page.mouse.move(x, y)
    page.wait_for_timeout(random.randint(40, 120))


def human_click(page, x: float, y: float) -> None:
    human_move(page, x, y)
    page.wait_for_timeout(random.randint(80, 220))
    page.mouse.down()
    page.wait_for_timeout(random.randint(45, 110))
    page.mouse.up()
    page.wait_for_timeout(random.randint(90, 200))


def click_locator(page, locator) -> dict | None:
    try:
        box = locator.bounding_box()
    except Exception:  # noqa: BLE001
        return None
    if not box:
        return None
    width = float(box.get("width", box.get("w", 0)) or 0)
    height = float(box.get("height", box.get("h", 0)) or 0)
    if width <= 0 or height <= 0:
        return None
    x = float(box["x"]) + width * random.uniform(0.36, 0.64)
    y = float(box["y"]) + height * random.uniform(0.36, 0.64)
    human_click(page, x, y)
    return {"x": round(x, 1), "y": round(y, 1)}


def human_drag(page, x1: float, y1: float, x2: float, y2: float) -> None:
    """Press on the object, glide along an eased path and release at target."""
    human_move(page, x1, y1)
    page.wait_for_timeout(random.randint(120, 260))
    page.mouse.down()
    page.wait_for_timeout(random.randint(150, 300))
    steps = random.randint(18, 30)
    for step in range(1, steps + 1):
        t = step / float(steps)
        ease = t * t * (3.0 - 2.0 * t)
        if step == steps:
            x, y = x2, y2
        else:
            x = x1 + (x2 - x1) * ease + random.uniform(-1.2, 1.2)
            y = y1 + (y2 - y1) * ease + random.uniform(-1.2, 1.2)
        page.mouse.move(x, y)
        page.wait_for_timeout(random.randint(12, 28))
    page.wait_for_timeout(random.randint(180, 350))
    page.mouse.move(x2, y2)
    page.wait_for_timeout(random.randint(120, 240))
    page.mouse.up()
    page.wait_for_timeout(random.randint(250, 450))


# ---------------------------------------------------------------------------
# Button gating
# ---------------------------------------------------------------------------


def _button_label(locator) -> tuple[str, str]:
    try:
        text = (locator.inner_text() or "").strip()
    except Exception:  # noqa: BLE001
        text = ""
    try:
        aria = locator.get_attribute("aria-label") or ""
    except Exception:  # noqa: BLE001
        aria = ""
    return text, aria


def _is_disabled(locator) -> bool:
    try:
        if locator.get_attribute("aria-disabled") == "true":
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        return bool(locator.is_disabled())
    except Exception:  # noqa: BLE001
        return False


def find_primary_button(frame) -> dict | None:
    """First enabled Verify/Next/Submit button; never Skip or a secondary link."""
    try:
        locator = frame.locator(PRIMARY_SELECTOR)
        count = locator.count()
    except Exception:  # noqa: BLE001
        return None
    for index in range(count):
        try:
            element = locator.nth(index)
        except Exception:  # noqa: BLE001
            continue
        text, aria = _button_label(element)
        label = (text or aria).strip()
        if not label:
            continue
        low = label.lower()
        if any(word in low for word in BLOCKED_LABELS):
            continue
        if not any(low.startswith(word) for word in PRIMARY_LABELS):
            continue
        if _is_disabled(element):
            continue
        return {"index": index, "label": label, "locator": element}
    return None


def wait_primary_button(
    page, frame, *, timeout_ms: int = 4000, poll_ms: int = 250
) -> dict | None:
    """Poll for the post-selection Verify/Next button (the label changes async)."""
    attempts = max(1, int(timeout_ms // max(poll_ms, 1)) + 1)
    for _ in range(attempts):
        button = find_primary_button(frame)
        if button is not None:
            return button
        page.wait_for_timeout(poll_ms)
    return None


# ---------------------------------------------------------------------------
# Clicks
# ---------------------------------------------------------------------------


def click_grid_tiles(page, frame, indices: list[int]) -> list[dict]:
    """Click ``.task`` tiles by DOM index (aria ``Challenge Image N`` - 1)."""
    try:
        tasks = frame.locator(".task")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"tile locator unavailable: {exc!r}") from exc
    clicks: list[dict] = []
    for index in indices:
        try:
            locator = tasks.nth(int(index))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"tile {index} locator failed: {exc!r}") from exc
        point = click_locator(page, locator)
        if point is None:
            raise RuntimeError(f"tile {index} has no bounding box")
        clicks.append({"kind": "tile", "index": int(index), "page": [point["x"], point["y"]]})
        page.wait_for_timeout(random.randint(180, 420))
    return clicks


def click_canvas_points(page, box: dict, points: list[list[float]]) -> list[dict]:
    """Click canvas-backing points after mapping them to page coordinates."""
    order = list(points)
    random.shuffle(order)  # humans do not click in solver-confidence order
    clicks: list[dict] = []
    for point in order:
        cx, cy = float(point[0]), float(point[1])
        x, y = canvas_point_to_page(
            box["rect"], box["iframe"], cx, cy, box.get("iw"), box.get("ih")
        )
        human_click(page, x, y)
        clicks.append(
            {
                "kind": "canvas",
                "point": [round(cx, 1), round(cy, 1)],
                "page": [round(x, 1), round(y, 1)],
            }
        )
        page.wait_for_timeout(random.randint(180, 420))
    return clicks


def drag_canvas_points(
    page, box: dict, start: list[float], end: list[float]
) -> dict:
    """Drag one canvas-backing point onto another via page coordinates."""
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    x1, y1 = canvas_point_to_page(
        box["rect"], box["iframe"], sx, sy, box.get("iw"), box.get("ih")
    )
    x2, y2 = canvas_point_to_page(
        box["rect"], box["iframe"], ex, ey, box.get("iw"), box.get("ih")
    )
    human_drag(page, x1, y1, x2, y2)
    return {
        "kind": "drag",
        "from": [round(sx, 1), round(sy, 1)],
        "to": [round(ex, 1), round(ey, 1)],
        "page_from": [round(x1, 1), round(y1, 1)],
        "page_to": [round(x2, 1), round(y2, 1)],
    }


# ---------------------------------------------------------------------------
# Pass / login polling
# ---------------------------------------------------------------------------


def token_present(page) -> bool:
    """True once hCaptcha's response input holds a token (value never logged)."""
    try:
        length = int(page.evaluate(TOKEN_LEN_JS) or 0)
    except Exception:  # noqa: BLE001
        return False
    return length >= 100


def challenge_open(page) -> bool:
    for frame in challenge_frames(page):
        try:
            box = frame.frame_element().bounding_box()
        except Exception:  # noqa: BLE001
            continue
        if box and box.get("width", 0) > 100:
            return True
    return False


def wait_for_pass(page, *, timeout: float = 12.0, poll_ms: int = 400) -> dict:
    """Poll for the hCaptcha token, or for the challenge iframe to close."""
    deadline = time.time() + timeout
    token = False
    while time.time() < deadline:
        token = token_present(page)
        if token:
            return {"passed": True, "token": True, "challenge_open": challenge_open(page)}
        if not challenge_open(page):
            # The iframe can close a beat before the token lands in the parent.
            page.wait_for_timeout(poll_ms)
            token = token_present(page)
            return {
                "passed": bool(token),
                "token": token,
                "challenge_open": challenge_open(page),
            }
        page.wait_for_timeout(poll_ms)
    return {"passed": False, "token": token, "challenge_open": challenge_open(page)}


def wait_odd_row_outcome(
    page,
    frame,
    previous_board: dict,
    *,
    look_for_button: bool = True,
    timeout_ms: int = ODD_ROW_TRANSITION_TIMEOUT_MS,
    poll_ms: int = ODD_ROW_TRANSITION_POLL_MS,
) -> tuple[str, Any]:
    """Poll one odd-row page after its canvas clicks.

    Returns one of:

    * ``("button", button)`` when an enabled primary Verify/Next/Submit button
      appears (only when ``look_for_button``; Skip is never returned),
    * ``("advanced", board)`` when the frame renders a different canvas page,
    * ``("passed", None)`` when the hCaptcha token has already landed,
    * ``("", None)`` on timeout.

    Never clicks anything, so a stuck board cannot cause extra clicks.
    """
    attempts = max(1, int(timeout_ms // max(poll_ms, 1)) + 1)
    for attempt in range(attempts):
        if look_for_button:
            button = find_primary_button(frame)
            if button is not None:
                return "button", button
        if token_present(page):
            return "passed", None
        try:
            current = read_board(frame)
        except Exception:  # noqa: BLE001 - frame may be navigating between pages
            current = None
        if isinstance(current, dict) and board_advanced(previous_board, current):
            return "advanced", current
        if attempt + 1 < attempts:
            page.wait_for_timeout(poll_ms)
    return "", None


def wait_board_change(
    page,
    frame,
    previous_board: dict,
    *,
    timeout_ms: int = CANVAS_TRANSITION_TIMEOUT_MS,
    poll_ms: int = CANVAS_TRANSITION_POLL_MS,
) -> dict | None:
    """Wait for a new canvas page after a Next click; ``None`` on timeout.

    Never clicks anything.  A page counts as advanced using the same
    ``board_advanced`` fingerprint (indicator, prompt or canvas bitmap) as
    odd-row boards, so a re-render of the same page cannot be solved twice.
    """
    attempts = max(1, int(timeout_ms // max(poll_ms, 1)) + 1)
    for attempt in range(attempts):
        try:
            current = read_board(frame)
        except Exception:  # noqa: BLE001 - frame may be navigating between pages
            current = None
        if isinstance(current, dict) and board_advanced(previous_board, current):
            return current
        if attempt + 1 < attempts:
            page.wait_for_timeout(poll_ms)
    return None


def safe_url(url: str) -> str:
    """Scheme/host/path only - query strings can carry session material."""
    try:
        parsed = urlparse(url or "")
    except Exception:  # noqa: BLE001
        return ""
    if not parsed.scheme:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


_SAFE_ERROR_CODES = {
    "response",
    "auth",
    "invalid",
    "invalid_captcha",
    "invalid_credentials",
    "invalid_username",
    "invalid_password",
    "captcha_invalid",
    "credentials_invalid",
    "captcha",
    "auth_failure",
    "authentication_failed",
    "unauthorized",
    "forbidden",
    "required",
    "missing",
    "failed",
    "error",
    "bad_request",
    "not_found",
    "expired",
    "locked",
    "account_locked",
    "account_suspended",
    "rate_limited",
    "too_many_requests",
}


def _safe_error_info(data: Any) -> dict | None:
    """Key/short-code summary of a failed login JSON body (never tokens).

    Riot's auth API returns non-2xx-style failures as HTTP 200 with a JSON
    error object.  Only field names and short lower-case code-like values are
    kept so diagnostics never echo credentials or unknown strings.
    """

    def clean(value: Any) -> Any:
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value in _SAFE_ERROR_CODES:
            return value
        return None

    def walk(value: Any, depth: int) -> Any:
        if not isinstance(value, dict) or depth > 2:
            return None
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_\-]{1,32}", key):
                continue
            if isinstance(item, dict):
                nested = walk(item, depth + 1)
                if nested:
                    out[key] = nested
            else:
                cleaned = clean(item)
                if cleaned is not None:
                    out[key] = cleaned
        return out or None

    if not isinstance(data, dict):
        return None
    safe = walk(data, 0)
    return safe or None


def is_login_endpoint(url: str) -> bool:
    """Exact Riot login endpoint match (never matches ``/api/v1/login-token``)."""
    try:
        parsed = urlparse(url or "")
    except Exception:  # noqa: BLE001
        return False
    host = (parsed.hostname or "").lower()
    if not (host == "riotgames.com" or host.endswith(".riotgames.com")):
        return False
    return parsed.path == "/api/v1/login"


def is_callback_url(url: str) -> bool:
    """True for the OAuth callback URL carrying a one-time ``code``."""
    try:
        parsed = urlparse(url or "")
    except Exception:  # noqa: BLE001
        return False
    host = (parsed.hostname or "").lower()
    if host != "xsso.riotgames.com":
        return False
    if parsed.path != "/redirect":
        return False
    try:
        return "code" in parse_qs(parsed.query)
    except Exception:  # noqa: BLE001
        return False


def _callback_uri(data: dict) -> str | None:
    """Best-effort in-memory callback/login URI from a success payload."""
    for key in ("redirect_url", "redirect_uri", "uri"):
        value = data.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value
    response = data.get("response")
    parameters = response.get("parameters") if isinstance(response, dict) else None
    uri = parameters.get("uri") if isinstance(parameters, dict) else None
    if isinstance(uri, str) and uri:
        return uri
    return None


def make_response_recorder(
    events: list[dict], *, login_state: dict | None = None
) -> Callable:
    """Record safe status metadata; optionally keep tokens in memory.

    Tokens/callback URIs are written only to the caller-owned ``login_state``
    dict (never to ``events``, artifacts, logs or stdout) so the display-name
    lookup can exchange them for an authenticated session after the login.
    Recognised outcomes: success (login_token / redirect), email verification
    required (multifactor), and error/auth_failure.
    """

    def _record(response) -> None:
        try:
            url = response.url or ""
        except Exception:  # noqa: BLE001
            return
        if not is_login_endpoint(url):
            return
        try:
            status = int(response.status)
        except Exception:  # noqa: BLE001
            status = 0
        try:
            method = str(response.request.method or "").upper()
        except Exception:  # noqa: BLE001
            method = ""
        entry: dict = {
            "path": "/api/v1/login",
            "status": status,
            "method": method,
            "has_success": False,
        }
        if method in ("PUT", "POST"):
            try:
                data = response.json()
            except Exception:  # noqa: BLE001
                data = None
            if isinstance(data, dict):
                kind = data.get("type")
                if isinstance(kind, str) and re.fullmatch(r"[a-z_\-]{1,24}", kind):
                    entry["type"] = kind
                multi = data.get("multifactor")
                if kind == "multifactor" or isinstance(multi, dict):
                    entry["verification_required"] = True
                    method_value = None
                    if isinstance(multi, dict):
                        method_value = multi.get("method") or multi.get("auth_method")
                    if isinstance(method_value, str) and method_value in {
                        "email",
                        "sms",
                        "totp",
                        "riot_mobile",
                    }:
                        entry["verification_method"] = method_value
                    events.append(entry)
                    return
                success = data.get("success")
                response_obj = data.get("response")
                uri = None
                if isinstance(response_obj, dict):
                    params = response_obj.get("parameters")
                    if isinstance(params, dict):
                        candidate = params.get("uri")
                        if isinstance(candidate, str) and candidate:
                            uri = candidate
                is_success = (
                    isinstance(success, dict)
                    or kind == "success"
                    or (kind == "response" and bool(uri))
                )
                if is_success:
                    entry["has_success"] = True
                    if login_state is not None:
                        source = success if isinstance(success, dict) else data
                        for key in ("login_token", "token"):
                            token = source.get(key) if isinstance(source, dict) else None
                            if isinstance(token, str) and token:
                                login_state["login_token"] = token
                                break
                        callback = _callback_uri(data)
                        if callback:
                            login_state["callback_uri"] = callback
                else:
                    error_info = _safe_error_info(data)
                    if error_info:
                        entry["error"] = error_info
        events.append(entry)

    return _record


def wait_login_result(
    page, events: list[dict], *, timeout: float = 20.0, poll_ms: int = 400
) -> dict:
    """Wait for the actual login submission response (PUT/POST).

    A plain ``GET /api/v1/login`` (or any other GET) is only page/config
    traffic and must not be mistaken for the login submission: returning on
    it would close the browser before hCaptcha's callback posts the token.
    """
    deadline = time.time() + timeout
    while True:
        submitted = [
            evt
            for evt in events
            if str(evt.get("method") or "").upper() in ("PUT", "POST")
        ]
        if submitted:
            last = submitted[-1]
            out = {
                "posted": True,
                "status": last.get("status"),
                "method": last.get("method") or "",
                "has_success": bool(last.get("has_success")),
                "verification_required": bool(last.get("verification_required")),
                "redirected": False,
                "url": safe_url(getattr(page, "url", "") or ""),
            }
            if last.get("type"):
                out["type"] = last["type"]
            if last.get("verification_method"):
                out["verification_method"] = last["verification_method"]
            if last.get("error"):
                out["error"] = last["error"]
            return out
        try:
            url = page.url or ""
        except Exception:  # noqa: BLE001
            url = ""
        if url and "authenticate.riotgames.com" not in url and "/login" not in url:
            return {
                "posted": False,
                "status": None,
                "method": "",
                "has_success": False,
                "verification_required": False,
                "redirected": True,
                "url": safe_url(url),
            }
        if page_verification_required(page):
            return {
                "posted": False,
                "status": None,
                "method": "",
                "has_success": False,
                "verification_required": True,
                "redirected": False,
                "url": safe_url(getattr(page, "url", "") or ""),
            }
        if time.time() >= deadline:
            break
        page.wait_for_timeout(poll_ms)
    return {
        "posted": False,
        "status": None,
        "method": "",
        "has_success": False,
        "verification_required": False,
        "redirected": False,
        "url": safe_url(getattr(page, "url", "") or ""),
    }


# ---------------------------------------------------------------------------
# Display name (in-memory only)
# ---------------------------------------------------------------------------


def _uri_params(uri: str) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        parsed = urlparse(uri)
    except Exception:  # noqa: BLE001
        return values
    for part in (parsed.query or "", parsed.fragment or ""):
        try:
            for key, items in parse_qs(part).items():
                if items and isinstance(items[0], str):
                    values[key] = items[0]
        except Exception:  # noqa: BLE001
            continue
    return values


def _access_token_from_authorization(data: Any) -> str | None:
    """Pull ``access_token`` out of Riot's authorization response URI."""
    if not isinstance(data, dict):
        return None
    response = data.get("response")
    parameters = response.get("parameters") if isinstance(response, dict) else None
    uri = parameters.get("uri") if isinstance(parameters, dict) else None
    if not isinstance(uri, str) or not uri:
        return None
    token = _uri_params(uri).get("access_token")
    return token if isinstance(token, str) and token else None


def _access_token_from_token_response(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    token = data.get("access_token")
    if isinstance(token, str) and token:
        return token
    return _access_token_from_authorization(data)


def page_verification_required(page) -> bool:
    """True when Riot is showing the emailed-code verification screen."""
    try:
        text = page.inner_text("body")
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(text, str):
        return False
    lowered = text.lower()
    return (
        "verification required" in lowered
        or "enter the code we've emailed" in lowered
        or "enter the code we’ve emailed" in lowered
        or "remember this device for 30 days" in lowered
    )


def display_name_from_userinfo(data: Any) -> dict | None:
    """Extract only the account display name fields from a userinfo payload."""
    if not isinstance(data, dict):
        return None
    sources: list[dict] = []
    acct = data.get("acct")
    if isinstance(acct, dict):
        sources.append(acct)
    account = data.get("account")
    if isinstance(account, dict):
        sources.append(account)
    sources.append(data)
    for source in sources:
        name = None
        for key in ("game_name", "gameName", "display_name", "displayName", "name"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                name = value.strip()
                break
        if not name:
            continue
        if len(name) > 120:
            continue
        tag = None
        for key in ("tag_line", "tagLine", "tag", "tagline"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                tag = value.strip()
                break
        if tag and len(tag) > 24:
            tag = None
        display = f"{name}#{tag}" if tag else name
        return {
            "game_name": name,
            "tag_line": tag or "",
            "display_name": display,
        }
    return None


def _response_json(response) -> Any:
    try:
        return response.json()
    except Exception:  # noqa: BLE001
        return None


def fetch_display_name(client, login_state: dict | None, *, timeout_ms: int = 20000) -> dict:
    """Resolve the signed-in account's display name via Riot's auth API.

    Runs on Playwright's APIRequestContext, which shares the browser context's
    cookie jar.  Tokens are used transiently in memory and never returned or
    logged; only status codes and the public display name are reported.
    """
    out: dict = {
        "ok": False,
        "game_name": "",
        "tag_line": "",
        "display_name": "",
        "stages": {},
        "error": None,
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Origin": "https://account.riotgames.com",
        "Referer": "https://account.riotgames.com/",
        "User-Agent": REAL_UA,
    }
    state = login_state or {}
    verifier = state.get("code_verifier")
    if not isinstance(verifier, str):
        verifier = ""

    # 1. Exchange the one-time login token for an authenticated session cookie.
    token = state.get("login_token")
    if isinstance(token, str) and token:
        try:
            resp = client.post(
                LOGIN_TOKEN_URL,
                data={
                    "authentication_type": "RiotAuth",
                    "code_verifier": verifier,
                    "login_token": token,
                    "persist_login": False,
                },
                headers=headers,
                timeout=timeout_ms,
            )
            out["stages"]["login_token_status"] = int(resp.status)
            state["login_token"] = None  # one-time; drop as soon as it is used
        except Exception:  # noqa: BLE001
            out["stages"]["login_token_status"] = 0

    # 1b. Web SSO fallback: exchange the callback ``code`` with the PKCE
    # verifier generated for this exact login transaction.
    access_token = None
    callback = state.get("callback_uri")
    if not access_token and isinstance(callback, str) and callback and verifier:
        callback_params = _uri_params(callback)
        code = callback_params.get("code")
        expected_state = state.get("state")
        state_ok = (
            not expected_state
            or not callback_params.get("state")
            or callback_params.get("state") == expected_state
        )
        if code and state_ok:
            try:
                # OAuth token endpoint expects form-encoded parameters.
                form_headers = {
                    key: value for key, value in headers.items()
                    if key.lower() != "content-type"
                }
                resp = client.post(
                    TOKEN_URL,
                    form={
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": WEB_REDIRECT_URI,
                        "client_id": WEB_CLIENT_ID,
                        "code_verifier": verifier,
                    },
                    headers=form_headers,
                    timeout=timeout_ms,
                )
                out["stages"]["token_status"] = int(resp.status)
                access_token = _access_token_from_token_response(_response_json(resp))
                state["callback_uri"] = None
            except Exception:  # noqa: BLE001
                out["stages"]["token_status"] = 0

    # 2. Authorize the client to obtain a short-lived access token.
    if not access_token:
        try:
            resp = client.post(
                AUTHORIZATION_URL,
                data={
                    "client_id": "riot-client",
                    "nonce": base64.urlsafe_b64encode(secrets.token_bytes(16)).decode("ascii").rstrip("="),
                    "redirect_uri": "http://localhost/redirect",
                    "response_type": "token id_token",
                    "scope": "account openid",
                },
                headers=headers,
                timeout=timeout_ms,
            )
            out["stages"]["authorization_status"] = int(resp.status)
            auth_data = _response_json(resp)
            access_token = _access_token_from_authorization(auth_data)
        except Exception:  # noqa: BLE001
            out["stages"]["authorization_status"] = 0

    if not access_token:
        out["error"] = "authorization did not return a token"
        return out

    # 3. Ask userinfo for identity; keep only the display-name fields.
    try:
        resp = client.post(
            USERINFO_URL,
            data={},
            headers={**headers, "Authorization": f"Bearer {access_token}"},
            timeout=timeout_ms,
        )
        out["stages"]["userinfo_status"] = int(resp.status)
        identity = display_name_from_userinfo(_response_json(resp))
    except Exception:  # noqa: BLE001
        out["stages"]["userinfo_status"] = 0
        identity = None
    if identity is None and callable(getattr(client, "get", None)):
        try:
            get_headers = {
                key: value for key, value in headers.items()
                if key.lower() != "content-type"
            }
            resp = client.get(
                USERINFO_URL,
                headers={**get_headers, "Authorization": f"Bearer {access_token}"},
                timeout=timeout_ms,
            )
            out["stages"]["userinfo_status"] = int(resp.status)
            identity = display_name_from_userinfo(_response_json(resp))
        except Exception:  # noqa: BLE001
            pass

    if identity is None:
        out["error"] = "userinfo did not include a display name"
        return out
    out.update(identity)
    out["ok"] = True
    return out


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf8"
    )


def save_page_screenshot(page, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(path))
    except Exception:  # noqa: BLE001
        pass


def save_frame_screenshot(frame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.frame_element().screenshot(path=str(path))
    except Exception:  # noqa: BLE001
        pass


def save_canvas_png(board: dict, out_dir: Path) -> None:
    canvas = (board or {}).get("canvas") or {}
    png = canvas.get("png") or ""
    if not (isinstance(png, str) and png.startswith("data:") and "," in png):
        return
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "canvas.png").write_bytes(base64.b64decode(png.split(",", 1)[1]))
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Challenge solve / submit
# ---------------------------------------------------------------------------


def _button_record(button: dict | None, clicked: dict | None, *, submit: bool) -> dict:
    record: dict = {
        "selector": PRIMARY_SELECTOR,
        "expected": list(PRIMARY_LABELS[:3]),
        "would_click": bool(submit),
    }
    if button is not None:
        record["label"] = button.get("label", "")
        record["observed"] = True
        record["clicked"] = clicked
    else:
        record["observed"] = False
        record["label"] = ""
    return record


def run_challenge(
    page,
    frame,
    out_dir: str | Path,
    *,
    submit: bool = False,
    analyzers: dict[str, Callable[..., dict]] | None = None,
    max_pages: int = 3,
) -> dict:
    """Classify, analyse and (only with ``submit``) act on one challenge board.

    Returns a result dict with ``exit_code``; never raises for the expected
    unsupported / unavailable / no-target paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = {**DEFAULT_ANALYZERS, **(analyzers or {})}

    result: dict = {
        "family": FAMILY_UNSUPPORTED,
        "supported": False,
        "prompt": "",
        "submit": bool(submit),
        "exit_code": EXIT_ERROR,
        "clicks": [],
        "pages": [],
        "token": False,
        "passed": False,
        "error": None,
        "plan": {},
    }

    board = read_board(frame)
    save_page_screenshot(page, out_dir / "page.png")
    save_frame_screenshot(frame, out_dir / "frame.png")
    save_canvas_png(board, out_dir)
    write_json(out_dir / "board.json", strip_media(board))

    classification = classify_board(board)
    result.update(
        {
            "family": classification["family"],
            "supported": classification["supported"],
            "prompt": classification["prompt"],
            "reason": classification["reason"],
            "page": classification["page"],
            "total_pages": classification["pages"],
        }
    )

    def _finish(plan: dict, code: int, error: str | None = None) -> dict:
        write_json(out_dir / "plan.json", plan)
        result.update({"plan": plan, "exit_code": code, "error": error})
        return result

    if not classification["supported"]:
        plan = build_plan(board, classification, {}, submit=submit)
        plan["notes"].append(classification["reason"])
        return _finish(plan, EXIT_UNSUPPORTED, classification["reason"])

    analyzer = table.get(classification["family"])
    if analyzer is None:
        plan = build_plan(board, classification, {}, submit=submit)
        plan["supported"] = False
        plan["notes"].append("no analyzer registered for this family")
        return _finish(plan, EXIT_SOLVER_UNAVAILABLE, "no analyzer registered")

    try:
        analysis = analyzer(board, out_dir)
    except SolverUnavailable as exc:
        plan = build_plan(board, classification, {}, submit=submit)
        plan["supported"] = False
        plan["notes"].append(str(exc))
        return _finish(plan, EXIT_SOLVER_UNAVAILABLE, str(exc))
    except Exception as exc:  # noqa: BLE001 - fail closed on solver crashes
        plan = build_plan(board, classification, {}, submit=submit)
        plan["supported"] = False
        plan["notes"].append(f"analyzer crashed: {exc!r}")
        return _finish(plan, EXIT_ERROR, f"analyzer crashed: {exc!r}")

    write_json(out_dir / "analysis.json", sanitize(analysis.get("detail", analysis)))

    outer = iframe_box(frame) or {}
    if classification["family"] in (
        FAMILY_ANIMAL,
        FAMILY_ELECTRICITY,
        FAMILY_TOWERS,
        FAMILY_SHAPE_DRAG,
        FAMILY_ODD_ROW,
    ):
        canvas_box = canvas_page_box(frame, board) or {"iframe": outer}
    else:
        # Tiles live in iframe space too; the plan records page-space centres.
        canvas_box = {"iframe": outer}
    plan = build_plan(
        board, classification, analysis, canvas_box=canvas_box, submit=submit
    )
    if not plan["targets"]:
        plan["notes"].append("solver returned no targets")
        return _finish(plan, EXIT_NO_TARGETS, "solver returned no targets")

    write_json(out_dir / "plan.json", plan)
    result.update(
        {"plan": plan, "targets": plan["targets"], "solver": plan["solver"]}
    )

    if not submit:
        result["exit_code"] = EXIT_OK
        return result

    # ---- submit path -----------------------------------------------------
    try:
        if classification["family"] in (FAMILY_SIZE_GRID, FAMILY_IDENTIFY_GRID):
            clicks = click_grid_tiles(page, frame, plan["targets"])
            result["clicks"] = clicks
            button = wait_primary_button(page, frame)
            if button is None:
                result["plan"]["button"] = _button_record(None, None, submit=True)
                result["error"] = "Verify/Next button never appeared; not clicking Skip"
                result["exit_code"] = EXIT_ERROR
                write_json(out_dir / "plan.json", result["plan"])
                return result
            clicked = click_locator(page, button["locator"])
            result["plan"]["button"] = _button_record(button, clicked, submit=True)
            result["pages"].append(
                {"page": 1, "clicks": clicks, "button": button["label"]}
            )

        elif classification["family"] == FAMILY_ODD_ROW:
            # Odd-row pages: click the single odd object, then either press
            # the one primary button that appears or wait for the board to
            # advance to the next page (page 1 normally has no Verify/Next
            # button).  Skip is never a candidate; a stuck or unexpected board
            # fails closed.
            pages = max(
                1,
                min(
                    int(plan.get("pages") or classification.get("pages") or 1),
                    int(max_pages or 1),
                ),
            )
            current = board
            current_classification = classification
            page_points = [[float(p[0]), float(p[1])] for p in plan["targets"]]
            for page_index in range(pages):
                page_number = page_index + 1
                last_page = page_number >= pages
                box = canvas_page_box(frame, current)
                if box is None:
                    result["error"] = (
                        f"odd_row page {page_number}: challenge canvas disappeared"
                    )
                    result["exit_code"] = EXIT_ERROR
                    break
                if not page_points:
                    result["error"] = (
                        f"odd_row page {page_number}: solver returned no targets"
                    )
                    result["exit_code"] = EXIT_NO_TARGETS
                    break

                clicks = click_canvas_points(page, box, page_points)
                result["clicks"].extend(clicks)
                record: dict = {
                    "page": page_number,
                    "indicator": current_classification.get("page"),
                    "points": page_points,
                    "clicks": clicks,
                    "button": None,
                    "button_click": None,
                    "advanced": False,
                }
                result["pages"].append(record)

                event, payload = wait_odd_row_outcome(
                    page, frame, current, look_for_button=True
                )
                new_board: dict | None = None
                if event == "button":
                    label = str(payload.get("label") or "")
                    clicked = click_locator(page, payload["locator"])
                    record["button"] = label
                    record["button_click"] = clicked
                    if last_page:
                        break
                    # Exactly one primary click per page.  If more pages remain,
                    # wait for the board to advance without pressing anything else.
                    event, payload = wait_odd_row_outcome(
                        page, frame, current, look_for_button=False
                    )
                    if event == "advanced":
                        new_board = payload
                    elif event == "passed":
                        record["passed_early"] = True
                        break
                    else:
                        result["error"] = (
                            f"odd_row page {page_number}: clicked {label!r} but the "
                            "board did not advance; not clicking Skip"
                        )
                        result["exit_code"] = EXIT_ERROR
                        break
                elif event == "advanced":
                    if last_page:
                        result["error"] = (
                            f"odd_row page {page_number}: board advanced past the "
                            f"{pages}-page budget; stopping without further clicks"
                        )
                        result["exit_code"] = EXIT_ERROR
                        break
                    new_board = payload
                elif event == "passed":
                    record["passed_early"] = True
                    break
                else:
                    if last_page:
                        # No button on the final page: the clicks are expected to
                        # auto-submit; wait_for_pass below is the judge.
                        break
                    result["error"] = (
                        f"odd_row page {page_number}: no Verify/Next button and the "
                        "board did not advance; not clicking Skip"
                    )
                    result["exit_code"] = EXIT_ERROR
                    break

                if not isinstance(new_board, dict):
                    result["error"] = (
                        f"odd_row page {page_number}: no board snapshot after advance"
                    )
                    result["exit_code"] = EXIT_ERROR
                    break
                record["advanced"] = True
                current = new_board
                save_canvas_png(current, out_dir)
                next_number = page_number + 1
                write_json(out_dir / f"board_page{next_number}.json", strip_media(current))
                current_classification = classify_board(current)
                if (
                    current_classification["family"] != FAMILY_ODD_ROW
                    or not current_classification["supported"]
                ):
                    result["error"] = (
                        f"odd_row page {next_number}: board changed to "
                        f"{current_classification['family']} "
                        f"({current_classification['reason']}); stopping without clicks"
                    )
                    result["exit_code"] = EXIT_ERROR
                    break
                try:
                    next_analysis = analyzer(current, out_dir)
                except SolverUnavailable as exc:
                    result["error"] = str(exc)
                    result["exit_code"] = EXIT_SOLVER_UNAVAILABLE
                    break
                except Exception as exc:  # noqa: BLE001 - fail closed on solver crash
                    result["error"] = (
                        f"odd_row page {next_number}: analyzer crashed: {exc!r}"
                    )
                    result["exit_code"] = EXIT_ERROR
                    break
                write_json(
                    out_dir / f"analysis_page{next_number}.json",
                    sanitize(
                        next_analysis.get("detail", next_analysis)
                        if isinstance(next_analysis, dict)
                        else next_analysis
                    ),
                )
                next_box = canvas_page_box(frame, current) or {"iframe": outer}
                next_plan = build_plan(
                    current,
                    current_classification,
                    next_analysis if isinstance(next_analysis, dict) else {},
                    canvas_box=next_box,
                    submit=True,
                )
                write_json(out_dir / f"plan_page{next_number}.json", next_plan)
                page_points = [
                    [float(p[0]), float(p[1])] for p in next_plan.get("targets") or ()
                ]

        else:  # animal scene, electricity icons, towers or shape drag (canvas pages)
            pages = max(1, min(int(plan.get("pages") or 1), int(max_pages or 1)))
            current = board
            pending_board: dict | None = None
            for page_index in range(pages):
                if page_index > 0:
                    if pending_board is not None:
                        current = pending_board
                        pending_board = None
                    else:
                        page.wait_for_timeout(900)
                        current = read_board(frame)
                        save_canvas_png(current, out_dir)
                    next_classification = classify_board(current)
                    if (
                        next_classification["family"] != classification["family"]
                        or not next_classification["supported"]
                    ):
                        result["error"] = (
                            f"page {page_index + 1}: board changed to "
                            f"{next_classification['family']} "
                            f"({next_classification['reason']}); stopping without clicks"
                        )
                        result["exit_code"] = EXIT_ERROR
                        break
                box = canvas_page_box(frame, current)
                if box is None:
                    result["error"] = "challenge canvas disappeared"
                    break
                try:
                    # Page 1 was already analysed above; later pages get a
                    # fresh canvas snapshot and a fresh solve.
                    page_analysis = (
                        analysis if page_index == 0 else analyzer(current, out_dir)
                    )
                except SolverUnavailable as exc:
                    result["error"] = str(exc)
                    break
                if classification["family"] == FAMILY_SHAPE_DRAG:
                    drag = page_analysis.get("drag") if isinstance(page_analysis, dict) else None
                    if not isinstance(drag, dict) or not drag.get("from") or not drag.get("to"):
                        result["error"] = "shape_drag solver returned no drag"
                        result["exit_code"] = EXIT_NO_TARGETS
                        break
                    drag_click = drag_canvas_points(
                        page, box, drag["from"], drag["to"]
                    )
                    result["clicks"].append(drag_click)
                    button = wait_primary_button(page, frame, timeout_ms=6000)
                    if button is None:
                        result["error"] = (
                            "shape_drag: Verify/Next never appeared; not clicking Skip"
                        )
                        result["exit_code"] = EXIT_ERROR
                        break
                    clicked = click_locator(page, button["locator"])
                    result["pages"].append(
                        {
                            "page": page_index + 1,
                            "drag": drag_click,
                            "button": button["label"],
                            "button_click": clicked,
                        }
                    )
                    break
                points = [
                    [float(p[0]), float(p[1])]
                    for p in page_analysis.get("points") or ()
                ]
                if not points:
                    result["error"] = f"page {page_index + 1}: solver returned no targets"
                    result["exit_code"] = EXIT_NO_TARGETS
                    break
                clicks = click_canvas_points(page, box, points)
                result["clicks"].extend(clicks)
                button = wait_primary_button(page, frame)
                if button is None:
                    result["error"] = (
                        f"page {page_index + 1}: Verify/Next never appeared; "
                        "not clicking Skip"
                    )
                    result["exit_code"] = EXIT_ERROR
                    break
                clicked = click_locator(page, button["locator"])
                result["pages"].append(
                    {
                        "page": page_index + 1,
                        "points": points,
                        "clicks": clicks,
                        "button": button["label"],
                        "button_click": clicked,
                    }
                )
                if button["label"].strip().lower().startswith("next"):
                    if page_index + 1 < pages:
                        pending_board = wait_board_change(page, frame, current)
                        if pending_board is None:
                            result["error"] = (
                                f"page {page_index + 1}: clicked Next but the board "
                                "did not advance; stopping without more clicks"
                            )
                            result["exit_code"] = EXIT_ERROR
                            break
                        save_canvas_png(pending_board, out_dir)
                        write_json(
                            out_dir / f"board_page{page_index + 2}.json",
                            strip_media(pending_board),
                        )
                    continue
                break
    except Exception as exc:  # noqa: BLE001 - never leave a half plan silent
        result["error"] = repr(exc)
        result["exit_code"] = EXIT_ERROR
        write_json(out_dir / "plan.json", result.get("plan") or {})
        return result

    if result["error"] and result["exit_code"] == EXIT_NO_TARGETS:
        write_json(out_dir / "plan.json", result["plan"])
        return result
    if result["error"]:
        result["exit_code"] = result["exit_code"] or EXIT_ERROR
        write_json(out_dir / "plan.json", result["plan"])
        return result

    passed = wait_for_pass(page, timeout=12.0)
    result.update(
        {
            "token": bool(passed["token"]),
            "challenge_open": bool(passed["challenge_open"]),
            "passed": bool(passed["passed"]),
            "exit_code": EXIT_OK if passed["passed"] else EXIT_ERROR,
        }
    )
    write_json(out_dir / "plan.json", result["plan"])
    return result


# ---------------------------------------------------------------------------
# Session / CLI
# ---------------------------------------------------------------------------


def _apply_login_outcome(summary: dict, login: dict) -> int:
    """Map a login result to a non-zero exit code on every failure mode."""
    if login.get("verification_required"):
        summary["error"] = "email verification required"
        summary["exit_code"] = EXIT_VERIFICATION_REQUIRED
        return EXIT_VERIFICATION_REQUIRED
    if login.get("has_success"):
        summary["exit_code"] = EXIT_OK
        return EXIT_OK
    if login.get("error"):
        summary["error"] = login["error"]
    elif not login.get("posted"):
        summary["error"] = "login was not submitted"
    else:
        summary["error"] = "login failed"
    summary["exit_code"] = EXIT_LOGIN_FAILED
    return EXIT_LOGIN_FAILED


def wait_for_verification(page, *, timeout: float = 2.0, poll: float = 0.2) -> bool:
    """Give the SPA a beat to render the emailed-code screen after a PUT."""
    deadline = time.time() + max(0.0, float(timeout))
    while True:
        if page_verification_required(page):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(max(0.01, min(poll, deadline - time.time())))


def handle_login_result(
    page,
    context,
    out_root: Path,
    summary: dict,
    events: list[dict],
    login_requests: list[dict],
    login_state: dict,
    login: dict,
    *,
    verification_wait: float = 2.0,
) -> int:
    """Persist safe login metadata, resolve identity on success, set exit code."""
    save_page_screenshot(page, out_root / "after_login.png")
    if not login.get("verification_required") and wait_for_verification(
        page, timeout=verification_wait
    ):
        login["verification_required"] = True
    safe_events = []
    for evt in events:
        safe_evt = {
            "method": evt.get("method") or "",
            "status": evt.get("status"),
            "has_success": bool(evt.get("has_success")),
        }
        for key in ("type", "verification_required", "verification_method"):
            if key in evt:
                safe_evt[key] = evt[key]
        if evt.get("error"):
            safe_evt["error"] = evt["error"]
        safe_events.append(safe_evt)
    login["events"] = safe_events
    write_json(out_root / "login_events.json", safe_events)
    write_json(out_root / "login_request.json", login_requests)
    summary["login"] = login
    summary["login_requests"] = login_requests
    if login.get("has_success") and not login.get("verification_required"):
        try:
            identity = fetch_display_name(context.request, login_state)
        except Exception as exc:  # noqa: BLE001
            identity = {
                "ok": False,
                "display_name": "",
                "game_name": "",
                "tag_line": "",
                "error": f"identity lookup crashed: {type(exc).__name__}",
            }
        summary["display_name"] = identity.get("display_name") or ""
        summary["account"] = {
            "game_name": identity.get("game_name") or "",
            "tag_line": identity.get("tag_line") or "",
        }
        summary["identity"] = {
            "ok": bool(identity.get("ok")),
            "stages": identity.get("stages") or {},
            "error": identity.get("error"),
        }
    return _apply_login_outcome(summary, login)


def _native_snapshot(chrome, name: str, redact) -> None:
    """Save a redacted diagnostic snapshot; never let it abort the login."""
    try:
        chrome.snapshot(name, redact=redact)
    except Exception:  # noqa: BLE001 - diagnostics are best-effort
        pass


def run_native_session(
    args: argparse.Namespace,
    user: str,
    password: str,
    out_root: Path,
    summary: dict,
) -> int:
    """Plain-Chrome (no CDP) login via Windows input through riotgames.com.

    A CDP-controlled browser always triggers hCaptcha's visible challenge and
    Riot answers ``auth_failure`` even for valid credentials.  This path
    launches system Chrome exactly like a user would (dedicated persistent
    profile, no automation flags), opens ``https://www.riotgames.com/en``,
    clicks the homepage Sign In button, enters the credentials through Windows
    input, and clicks the form's Sign In button exactly once.  With
    ``--background`` Chrome is confined to a private hidden desktop and driven
    with trusted posted window messages, so the user's foreground app and
    cursor are never disturbed.  The main-site web SSO flow normally returns
    to the Riot homepage logged in without an emailed-code prompt (exit 0).
    If Riot still shows the emailed-code verification screen, the runner stops
    there (exit 8); only foreground mode leaves that window open.  Never
    retries.
    """
    background = bool(getattr(args, "background", False))
    summary["engine"] = "native"
    summary["profile"] = "persistent"
    summary["background"] = background
    if getattr(args, "fresh_profile", False):
        summary.update(
            {
                "error": (
                    "--fresh-profile cannot be used with --native "
                    "(a dedicated persistent profile is required)"
                ),
                "exit_code": EXIT_ERROR,
            }
        )
        print(summary["error"], flush=True)
        return EXIT_ERROR
    if not native_available():
        summary.update(
            {
                "error": "native Chrome login is only available on Windows",
                "exit_code": EXIT_ERROR,
            }
        )
        print(summary["error"], flush=True)
        return EXIT_ERROR

    profile_dir = (
        Path(args.profile_dir)
        if getattr(args, "profile_dir", None)
        else NATIVE_PROFILE_DIR
    )
    redact = (REDACT_FORM_BOX, REDACT_POPUP_BOX)
    timeout = max(1.0, float(getattr(args, "timeout", 20.0)))
    form_timeout = max(25.0, timeout)
    chrome = None
    leave_open = False
    try:
        try:
            chrome_path = resolve_chrome_path()
            configure_profile(profile_dir)
        except Exception as exc:  # noqa: BLE001
            summary.update(
                {
                    "error": f"could not prepare the browser: {exc}",
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        chrome = NativeChrome.launch(
            profile_dir,
            NATIVE_HOME_URL,
            out_root,
            chrome_path=chrome_path,
            window_timeout=form_timeout,
            background=background,
        )
        if not chrome.wait_for_title(RIOT_HOME_TITLE, timeout=form_timeout):
            if os.environ.get("STEAMGEN_DEBUG") == "1":
                try:
                    print(
                        f"[debug] home_timeout title={chrome.title()!r} "
                        f"texts={chrome.page_texts()[:8]!r}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[debug] home_timeout debug failed: {exc}", flush=True)
            _native_snapshot(chrome, "native_loaded.png", redact)
            summary.update(
                {
                    "error": (
                        "Riot homepage did not load; refusing to submit "
                        "credentials"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        if not chrome.focus():
            summary.update(
                {
                    "error": (
                        "could not focus the dedicated Chrome window; "
                        "refusing to type credentials"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        if args.submit and chrome.has_auth_session():
            # The dedicated profile already holds an unexpired Riot session.
            # If the header still shows SIGN IN the stored session is stale,
            # so fall through to a normal single-submit login.
            if not chrome.wait_for_signin_button(timeout=min(4.0, form_timeout)):
                time.sleep(0.05)
                _native_snapshot(chrome, "native_logged_in.png", redact)
                summary["login"] = {
                    "posted": False,
                    "has_success": True,
                    "already_logged_in": True,
                    "verification_required": False,
                    "engine": "native",
                    "flow": "riotgames.com",
                    "events": [],
                }
                summary["login_requests"] = []
                write_json(out_root / "login_events.json", [])
                write_json(out_root / "login_request.json", [])
                summary["error"] = None
                summary["exit_code"] = EXIT_OK
                print(
                    "Riot profile already signed in; credentials not submitted",
                    flush=True,
                )
                return EXIT_OK
        if not chrome.wait_for_signin_button(timeout=form_timeout):
            _native_snapshot(chrome, "native_loaded.png", redact)
            summary.update(
                {
                    "error": (
                        "Riot homepage Sign In button did not appear; "
                        "refusing to submit credentials"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        _native_snapshot(chrome, "native_home.png", ())

        if not args.submit:
            summary["login"] = {
                "posted": False,
                "verification_required": False,
                "engine": "native",
                "flow": "riotgames.com",
                "events": [],
            }
            summary["login_requests"] = []
            write_json(out_root / "login_events.json", [])
            write_json(out_root / "login_request.json", [])
            summary["exit_code"] = EXIT_OK
            print(
                "native capture-only: Riot homepage loaded; credentials not "
                "entered (pass --submit to sign in once)",
                flush=True,
            )
            return EXIT_OK

        if not chrome.click_home_signin(timeout=form_timeout):
            summary.update(
                {
                    "error": (
                        "could not click Sign In on the Riot homepage; "
                        "aborted before credentials"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        if not chrome.wait_for_title(SIGNIN_TITLE, timeout=form_timeout):
            _native_snapshot(chrome, "native_loaded.png", redact)
            summary.update(
                {
                    "error": (
                        "Riot sign-in form did not load; refusing to submit "
                        "credentials"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        if not chrome.focus():
            summary.update(
                {
                    "error": (
                        "could not focus the Riot sign-in window; "
                        "refusing to type credentials"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        # Initialize accessibility before submit so the inline error message
        # can be read immediately after the single submission.
        chrome.warm_uia()
        _native_snapshot(chrome, "native_ready.png", redact)

        # Riot's sign-in page can expose the form controls before its
        # client-side app finishes hydrating.  Filling too early leaves the
        # submit button disabled (and hydration can reset the fields), so
        # fill until the button reports enabled; nothing is submitted here.
        fill_deadline = time.time() + min(form_timeout, 10.0)
        while True:
            for label, value in (
                ("username", user),
                ("password", password),
            ):
                if not chrome.click_field(label, timeout=min(5.0, form_timeout)):
                    summary.update(
                        {
                            "error": (
                                f"could not click the {label} field safely; "
                                "aborted before submit"
                            ),
                            "exit_code": EXIT_ERROR,
                        }
                    )
                    print(summary["error"], flush=True)
                    return EXIT_ERROR
                filled = chrome.fill_text_field(label, value)
                if filled is False or (
                    filled is None and not chrome.type_text(value)
                ):
                    summary.update(
                        {
                            "error": (
                                f"could not fill the {label} field safely; "
                                "aborted before submit"
                            ),
                            "exit_code": EXIT_ERROR,
                        }
                    )
                    print(summary["error"], flush=True)
                    return EXIT_ERROR
            checker = getattr(chrome, "submit_button_enabled", None)
            enabled = None
            if callable(checker):
                try:
                    enabled = checker()
                except Exception:  # noqa: BLE001
                    enabled = None
            if os.environ.get("STEAMGEN_DEBUG") == "1":
                print(
                    f"[debug] form_ready enabled={enabled} "
                    f"title={chrome.title()!r}",
                    flush=True,
                )
            if enabled is not False:
                break
            if time.time() >= fill_deadline:
                summary.update(
                    {
                        "error": (
                            "sign-in form did not become ready; aborted "
                            "before submit"
                        ),
                        "exit_code": EXIT_ERROR,
                    }
                )
                print(summary["error"], flush=True)
                return EXIT_ERROR
            time.sleep(0.15)
        if not chrome.click_remember(timeout=min(5.0, form_timeout)):
            summary.update(
                {
                    "error": (
                        "could not click 'Stay signed in'; aborted before submit"
                    ),
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR
        _native_snapshot(chrome, "native_filled.png", redact)

        if not chrome.click_submit(timeout=min(5.0, form_timeout)):
            summary.update(
                {
                    "error": "could not click Sign In; nothing was submitted",
                    "exit_code": EXIT_ERROR,
                }
            )
            print(summary["error"], flush=True)
            return EXIT_ERROR

        # Exactly one submission; never re-click on timeout or error.  The
        # main-site flow normally redirects back to the Riot homepage logged
        # in; an unexpected OTP gate still stops safely.  Riot's inline
        # "username or password" error is detected from Chrome's visible
        # accessibility text so a wrong password does not wait for the full
        # timeout.
        outcome, login_error = chrome.wait_for_login_outcome(
            (RIOT_HOME_TITLE, VERIFICATION_TITLE), timeout=timeout
        )

        if login_error == LOGIN_ERROR_BAD_CREDENTIALS:
            _native_snapshot(chrome, "native_after_login.png", redact)
            summary["login"] = {
                "posted": True,
                "has_success": False,
                "verification_required": False,
                "engine": "native",
                "flow": "riotgames.com",
                "events": [],
            }
            summary["login_requests"] = []
            write_json(out_root / "login_events.json", [])
            write_json(out_root / "login_request.json", [])
            summary.update(
                {
                    "error": "Riot rejected the username or password",
                    "exit_code": EXIT_LOGIN_FAILED,
                }
            )
            print(
                "Riot rejected the username or password "
                "(detected from the page)",
                flush=True,
            )
            return EXIT_LOGIN_FAILED

        if login_error == LOGIN_ERROR_CAPTCHA_CHALLENGE:
            _native_snapshot(chrome, "native_after_login.png", redact)
            prompt = ""
            try:
                prompt = chrome.captcha_challenge_prompt() or ""
            except Exception:  # noqa: BLE001
                pass
            try:
                chrome.save_challenge_image(
                    out_root / "native_challenge.png"
                )
            except Exception:  # noqa: BLE001
                pass
            summary["login"] = {
                "posted": True,
                "has_success": False,
                "verification_required": False,
                "engine": "native",
                "flow": "riotgames.com",
                "events": [],
            }
            summary["login_requests"] = []
            write_json(out_root / "login_events.json", [])
            write_json(out_root / "login_request.json", [])
            summary.update(
                {
                    "error": (
                        "Riot's hCaptcha served a visible challenge that the "
                        "native login path does not solve"
                        + (f" ({prompt})" if prompt else "")
                    ),
                    "captcha_challenge": True,
                    "captcha_prompt": prompt,
                    "exit_code": EXIT_UNSUPPORTED,
                }
            )
            print(
                "Riot's hCaptcha served a visible challenge; native mode "
                "stopped without clicking Skip or retrying",
                flush=True,
            )
            return EXIT_UNSUPPORTED

        if outcome == RIOT_HOME_TITLE:
            # Wait for the SSO redirect to store the session cookie; this
            # normally completes in a few hundred ms, capped at 3s.
            chrome.wait_for_auth_session(timeout=3.0)
            _native_snapshot(chrome, "native_logged_in.png", redact)
            chrome.close()
            if not chrome.has_auth_session():
                summary["login"] = {
                    "posted": True,
                    "has_success": False,
                    "verification_required": False,
                    "engine": "native",
                    "flow": "riotgames.com",
                    "events": [],
                }
                summary["login_requests"] = []
                write_json(out_root / "login_events.json", [])
                write_json(out_root / "login_request.json", [])
                summary.update(
                    {
                        "error": (
                            "Riot returned to the homepage without storing a "
                            "login session"
                        ),
                        "exit_code": EXIT_ERROR,
                    }
                )
                print(summary["error"], flush=True)
                return EXIT_ERROR
            summary["login"] = {
                "posted": True,
                "has_success": True,
                "verification_required": False,
                "engine": "native",
                "flow": "riotgames.com",
                "events": [],
            }
            summary["login_requests"] = []
            write_json(out_root / "login_events.json", [])
            write_json(out_root / "login_request.json", [])
            summary["error"] = None
            summary["exit_code"] = EXIT_OK
            print(
                "Riot login succeeded via riotgames.com Sign In (no email "
                "verification prompt)",
                flush=True,
            )
            return EXIT_OK

        if outcome == VERIFICATION_TITLE:
            _native_snapshot(chrome, "native_verification.png", redact)
            summary["login"] = {
                "posted": True,
                "verification_required": True,
                "verification_method": "email",
                "engine": "native",
                "flow": "riotgames.com",
                "events": [],
            }
            summary["login_requests"] = []
            write_json(out_root / "login_events.json", [])
            write_json(out_root / "login_request.json", [])
            summary["pid"] = int(chrome.pid)
            summary["error"] = "email verification required"
            summary["exit_code"] = EXIT_VERIFICATION_REQUIRED
            if background:
                print(
                    "Verification Required reached; background login stopped "
                    "without entering a code (run --native without --background "
                    "if interactive verification is needed)",
                    flush=True,
                )
                return EXIT_VERIFICATION_REQUIRED
            leave_open = True
            print(
                "Verification Required reached; Chrome left open for the "
                f"operator to enter the emailed code (pid {chrome.pid})",
                flush=True,
            )
            return EXIT_VERIFICATION_REQUIRED

        _native_snapshot(chrome, "native_after_login.png", redact)
        try:
            diag_title = chrome.title()
        except Exception:  # noqa: BLE001
            diag_title = ""
        try:
            diag_texts = chrome.page_texts()[:12]
        except Exception:  # noqa: BLE001
            diag_texts = []
        try:
            diag_session = bool(chrome.has_auth_session())
        except Exception:  # noqa: BLE001
            diag_session = False
        print(
            "post-submit state: "
            f"title={diag_title!r} has_session={diag_session} "
            f"texts={diag_texts!r}",
            flush=True,
        )
        summary["login"] = {
            "posted": True,
            "has_success": False,
            "verification_required": False,
            "engine": "native",
            "flow": "riotgames.com",
            "events": [],
        }
        summary["login_requests"] = []
        write_json(out_root / "login_events.json", [])
        write_json(out_root / "login_request.json", [])
        summary.update(
            {
                "error": "login did not reach a logged-in or verification screen",
                "exit_code": EXIT_ERROR,
            }
        )
        print(summary["error"], flush=True)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001
        summary.update({"error": repr(exc), "exit_code": EXIT_ERROR})
        print(f"error: {exc!r}", flush=True)
        return EXIT_ERROR
    finally:
        if chrome is not None and not leave_open:
            try:
                chrome.close()
            except Exception:  # noqa: BLE001
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Riot sign-in + hCaptcha runner. Capture-only by default; "
            "pass --submit to actually answer the challenge."
        )
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="click the solver's tiles/points and Verify (default: plan only)",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help=(
            "log in via riotgames.com/en Sign In with a plain Chrome window "
            "(no Playwright/CDP); hCaptcha passes invisibly and the main-site "
            "flow normally logs in without OTP. Use --background to confine "
            "Chrome to an isolated hidden desktop with no focus/cursor change. "
            "Windows only; needs --submit to type credentials and submit once."
        ),
    )
    parser.add_argument(
        "--background",
        action="store_true",
        help=(
            "with --native, run plain Chrome on an isolated hidden Windows "
            "desktop so login never steals foreground focus, moves the cursor "
            "or appears on screen; uses PrintWindow diagnostics and closes "
            "automatically (OTP fallback stops without opening a visible window)"
        ),
    )
    parser.add_argument("--headed", action="store_true", help="show the browser")
    parser.add_argument(
        "--profile-dir",
        default=None,
        help=(
            "dedicated persistent Chrome profile directory (keeps Riot "
            "device-trust cookies between runs; defaults to "
            "%%LOCALAPPDATA%%\\steamgen\\riot-profile for Playwright and "
            "%%LOCALAPPDATA%%\\steamgen\\riot-profile-native for --native)"
        ),
    )
    parser.add_argument(
        "--fresh-profile",
        action="store_true",
        help=(
            "use an ephemeral browser context instead of the persistent "
            "profile (Playwright engine only)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="seconds to wait for the challenge frame / login result",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=3,
        help=(
            "maximum canvas pages to solve when submitting "
            "(animal_scene / odd_row)"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help="artifact directory (default artifacts/runs/riot_solve/<stamp>)",
    )
    return parser.parse_args(argv)


def open_browser_session(
    playwright,
    *,
    headed: bool = False,
    profile_dir=None,
    fresh_profile: bool = False,
):
    """Return ``(browser, context)``; ``browser`` is ``None`` for persistent."""
    if fresh_profile:
        browser = launch_browser(playwright, headed=headed)
        context_args = {
            "locale": "en-US",
            "viewport": {"width": 1280, "height": 900},
            "user_agent": REAL_UA,
        }
        context = browser.new_context(**context_args)
        return browser, context
    context = launch_persistent_context(
        playwright, headed=headed, profile_dir=profile_dir
    )
    return None, context


def run_session(args: argparse.Namespace) -> tuple[int, dict]:
    user = os.environ.get("RIOT_USER")
    password = os.environ.get("RIOT_PASS")
    if not user or not password:
        print("set RIOT_USER and RIOT_PASS (values are never logged)", flush=True)
        return EXIT_NO_CREDENTIALS, {"error": "missing credentials"}
    if getattr(args, "background", False) and not getattr(args, "native", False):
        print("--background requires --native", flush=True)
        return EXIT_ERROR, {
            "error": "--background requires --native",
            "exit_code": EXIT_ERROR,
        }

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out) if args.out else ARTIFACT_ROOT / stamp
    out_root.mkdir(parents=True, exist_ok=True)
    fresh_profile = bool(getattr(args, "fresh_profile", False))
    profile_dir = getattr(args, "profile_dir", None)

    summary: dict = {
        "stamp": stamp,
        "mode": "submit" if args.submit else "capture-only",
        "submit": bool(args.submit),
        "headed": bool(args.headed),
        "engine": "native" if getattr(args, "native", False) else "playwright",
        "profile": "fresh" if fresh_profile else "persistent",
        "out": str(out_root),
        "family": None,
        "supported": False,
        "solver": "",
        "targets": 0,
        "clicks": 0,
        "token": False,
        "passed": False,
        "display_name": "",
        "error": None,
        "exit_code": EXIT_ERROR,
    }

    if getattr(args, "native", False):
        code = run_native_session(args, user, password, out_root, summary)
        write_json(out_root / "summary.json", sanitize(summary))
        _print_summary(summary)
        return code, summary

    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    code = EXIT_ERROR
    with sync_playwright() as playwright:
        browser, context = open_browser_session(
            playwright,
            headed=args.headed,
            profile_dir=profile_dir,
            fresh_profile=fresh_profile,
        )
        pages = list(getattr(context, "pages", []) or [])
        page = pages[0] if pages else context.new_page()
        events: list[dict] = []
        login_requests: list[dict] = []
        # Holds PKCE verifier/state plus one-time login token/callback in memory
        # only; never serialized to artifacts or printed.
        login_state: dict = make_auth_state()
        page.on("response", make_response_recorder(events, login_state=login_state))

        def _record_callback(request) -> None:
            try:
                url = request.url or ""
            except Exception:  # noqa: BLE001
                return
            if is_callback_url(url):
                login_state["callback_uri"] = url

        def _record_login_request(request) -> None:
            try:
                url = request.url or ""
                method = str(request.method or "").upper()
            except Exception:  # noqa: BLE001
                return
            if not is_login_endpoint(url) or method not in ("PUT", "POST"):
                return
            info: dict = {"method": method, "keys": [], "fields": {}}
            try:
                raw = request.post_data or ""
                data = json.loads(raw) if raw else None
            except Exception:  # noqa: BLE001
                data = None
            if isinstance(data, dict):
                info["keys"] = sorted(str(k) for k in data.keys())

                def describe(field: str, value: Any) -> Any:
                    key = field.lower()
                    if "pass" in key:
                        return {
                            "len": len(value) if isinstance(value, str) else None,
                            "matches_env": value == password,
                        }
                    if key in ("username", "user", "email", "login"):
                        return {
                            "len": len(value) if isinstance(value, str) else None,
                            "matches_env": value == user,
                        }
                    if any(part in key for part in ("captcha", "token", "response")):
                        if isinstance(value, str):
                            return {"len": len(value), "present": bool(value)}
                    if isinstance(value, dict):
                        nested = {
                            str(k): describe(str(k), v) for k, v in value.items()
                        }
                        return {"keys": sorted(nested), "fields": nested}
                    if isinstance(value, (bool, int, float, type(None))):
                        return value
                    if isinstance(value, str) and len(value) <= 40:
                        return value
                    return type(value).__name__

                info["fields"] = {
                    str(k): describe(str(k), v) for k, v in data.items()
                }
            login_requests.append(info)

        page.on("request", _record_callback)
        page.on("request", _record_login_request)
        try:
            sign_in(page, user, password, auth_state=login_state)
            # Wait for a visible challenge, an invisible-pass login response,
            # or the emailed-code verification screen, whichever lands first.
            deadline = time.time() + max(1.0, float(args.timeout))
            frame = None
            while time.time() < deadline:
                frame = visible_challenge(page)
                if frame is not None:
                    break
                if any(
                    str(evt.get("method") or "").upper() in ("PUT", "POST")
                    for evt in events
                ):
                    break
                if page_verification_required(page):
                    break
                page.wait_for_timeout(300)
            if frame is None:
                login = wait_login_result(
                    page,
                    events,
                    timeout=max(8.0, min(float(args.timeout), 25.0)),
                )
                if (
                    login.get("posted")
                    or login.get("redirected")
                    or login.get("verification_required")
                    or page_verification_required(page)
                ):
                    code = handle_login_result(
                        page,
                        context,
                        out_root,
                        summary,
                        events,
                        login_requests,
                        login_state,
                        login,
                    )
                else:
                    summary.update(
                        {
                            "error": "no challenge frame after sign-in",
                            "exit_code": EXIT_NO_CHALLENGE,
                        }
                    )
                    print("no challenge frame after sign-in", flush=True)
                    code = EXIT_NO_CHALLENGE
            else:
                wait_board_ready(page, frame, timeout=max(4.0, float(args.timeout)))
                # Give the canvas a beat to paint after its DOM node mounts;
                # the 2D draw can land one frame after the spinner clears.
                page.wait_for_timeout(1200)
                result = run_challenge(
                    page,
                    frame,
                    out_root,
                    submit=args.submit,
                    max_pages=args.max_pages,
                )
                write_json(out_root / "result.json", sanitize(result))
                summary.update(
                    {
                        "family": result.get("family"),
                        "supported": result.get("supported"),
                        "solver": result.get("solver", ""),
                        "targets": len(result.get("targets") or ()),
                        "clicks": len(result.get("clicks") or ()),
                        "token": bool(result.get("token")),
                        "passed": bool(result.get("passed")),
                        "reason": result.get("reason"),
                        "error": result.get("error"),
                        "exit_code": result.get("exit_code", EXIT_ERROR),
                    }
                )
                if args.submit:
                    login_passed = bool(result.get("passed")) and bool(result.get("token"))
                    if login_passed:
                        login = wait_login_result(
                            page,
                            events,
                            timeout=max(20.0, float(args.timeout)),
                        )
                        code = handle_login_result(
                            page,
                            context,
                            out_root,
                            summary,
                            events,
                            login_requests,
                            login_state,
                            login,
                        )
                    else:
                        write_json(out_root / "login_events.json", [])
                        write_json(out_root / "login_request.json", login_requests)
                        code = int(summary["exit_code"])
                else:
                    code = int(summary["exit_code"])
        except Exception as exc:  # noqa: BLE001
            summary.update({"error": repr(exc), "exit_code": EXIT_ERROR})
            print(f"error: {exc!r}", flush=True)
            code = EXIT_ERROR
        finally:
            login_state.clear()
            try:
                context.close()
            finally:
                if browser is not None:
                    browser.close()

    write_json(out_root / "summary.json", sanitize(summary))
    _print_summary(summary)
    return code, summary


def _print_summary(summary: dict) -> None:
    mode = summary.get("mode", "capture-only")
    family = summary.get("family") or "unsupported"
    print(
        f"[{mode}] family={family} supported={summary.get('supported')} "
        f"solver={summary.get('solver') or '-'} targets={summary.get('targets')} "
        f"clicks={summary.get('clicks')} token={summary.get('token')} "
        f"passed={summary.get('passed')} exit={summary.get('exit_code')}",
        flush=True,
    )
    if summary.get("display_name"):
        print(f"  display name: {summary['display_name']}", flush=True)
    reason = summary.get("reason")
    if reason:
        print(f"  board: {reason}", flush=True)
    error = summary.get("error")
    if error:
        print(f"  error: {error}", flush=True)
    if summary.get("out"):
        print(f"  artifacts: {summary['out']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    code, _summary = run_session(args)
    return code


__all__ = [
    "BOARD_JS",
    "CHROME",
    "PRIMARY_SELECTOR",
    "build_plan",
    "canvas_page_box",
    "canvas_point_to_page",
    "challenge_open",
    "classify_board",
    "click_canvas_points",
    "click_grid_tiles",
    "drag_canvas_points",
    "find_primary_button",
    "human_click",
    "human_drag",
    "human_move",
    "iframe_box",
    "launch_browser",
    "login_url",
    "main",
    "read_board",
    "run_challenge",
    "run_native_session",
    "run_session",
    "safe_url",
    "sign_in",
    "token_present",
    "wait_board_change",
    "wait_challenge",
    "wait_for_pass",
    "wait_login_result",
    "wait_odd_row_outcome",
    "wait_primary_button",
]
