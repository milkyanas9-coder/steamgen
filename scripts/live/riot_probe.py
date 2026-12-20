"""Capture-only recon of the hCaptcha served on Riot's sign-in page.

Logs in with the account supplied through ``RIOT_USER`` / ``RIOT_PASS`` (no
account creation), submits the form once so hCaptcha's invisible widget runs,
then dumps the challenge DOM/media so the solvers can be fitted to Riot's
frontend.  Nothing is solved and the login POST never leaves the browser (a
token has to exist first), so repeated runs do not spend login attempts.

Usage
-----
    $env:RIOT_USER="..."; $env:RIOT_PASS="..."
    python scripts/live/riot_probe.py --attempts 2

Output: ``artifacts/runs/riot_probe/<stamp>/attemptNN/`` with ``dom.html``,
``dom.json``, ``frame.png``, ``page.png`` and one ``tileNN.png`` per media
element.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from playwright.sync_api import sync_playwright  # noqa: E402

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT = ROOT / "artifacts" / "runs" / "riot_probe"
CHALLENGE_JS = r"""
() => {
  const R = (e) => {
    const b = e.getBoundingClientRect();
    return {x: Math.round(b.x), y: Math.round(b.y), w: Math.round(b.width), h: Math.round(b.height)};
  };
  const bg = (e) => {
    const s = getComputedStyle(e);
    return s.backgroundImage || '';
  };
  const media = [];
  for (const el of document.querySelectorAll('canvas, img, video, [style*="background-image"], [class*="image"], [class*="task"], [aria-label]')) {
    const r = el.getBoundingClientRect();
    if (r.width * r.height < 900) continue;
    const url = bg(el);
    const src = el.currentSrc || el.src || '';
    const isCanvas = el.tagName === 'CANVAS';
    if (!isCanvas && !url.includes('url(') && !src) continue;
    media.push({
      tag: el.tagName, cls: String(el.className || '').slice(0, 90),
      aria: el.getAttribute('aria-label') || '', rect: R(el),
      src: src.slice(0, 200), bg: url.slice(0, 200),
      nat: {w: el.naturalWidth || el.width || 0, h: el.naturalHeight || el.height || 0},
      png: isCanvas ? (() => { try { return el.toDataURL('image/png'); } catch (e) { return 'tainted:' + e; } })() : '',
    });
  }
  const stripped = (() => {
    const clone = document.body.cloneNode(true);
    clone.querySelectorAll('script, style').forEach((n) => n.remove());
    return clone.innerHTML.slice(0, 40000);
  })();
  const buttons = [...document.querySelectorAll('button, [role="button"], a')].map((e) => ({
    tag: e.tagName, text: (e.innerText || '').trim().slice(0, 40),
    aria: e.getAttribute('aria-label') || '', cls: String(e.className || '').slice(0, 90),
    disabled: !!e.disabled, rect: R(e),
  })).filter((b) => b.rect.w > 0 && b.rect.h > 0);
  return {
    url: location.href.slice(0, 300),
    text: (document.body.innerText || '').slice(0, 1200),
    media, buttons,
    html: stripped,
  };
}
"""


def login_url() -> str:
    """Web SSO authorize URL with a fresh PKCE pair (matches the runner)."""
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    return "https://auth.riotgames.com/authorize?" + urlencode(
        {
            "client_id": "prod-xsso-riotgames",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "redirect_uri": "https://xsso.riotgames.com/redirect",
            "response_type": "code",
            "scope": "openid account email offline_access",
            "state": secrets.token_hex(13),
        },
        quote_via=quote,
    )


def wait_challenge(page, timeout: float = 15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for frame in page.frames:
            if "frame=challenge" not in (frame.url or ""):
                continue
            try:
                box = frame.frame_element().bounding_box()
            except Exception:
                box = None
            if box and box.get("width", 0) > 100:
                return frame
        page.wait_for_timeout(300)
    return None


def dump_attempt(frame, dest: Path, index: int) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    info = frame.evaluate(CHALLENGE_JS)
    (dest / "dom.html").write_text(info.pop("html"), encoding="utf8")
    for i, item in enumerate(info.get("media") or []):
        png = item.pop("png", "")
        if png.startswith("data:image/png;base64,"):
            import base64

            raw = base64.b64decode(png.split(",", 1)[1])
            (dest / f"canvas{i + 1:02d}.png").write_bytes(raw)
            item["canvas_file"] = f"canvas{i + 1:02d}.png"
    (dest / "dom.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )
    try:
        frame.frame_element().screenshot(path=str(dest / "frame.png"))
    except Exception as exc:  # noqa: BLE001
        info["frame_error"] = repr(exc)

    saved = []
    tasks = frame.locator(".task")
    for i in range(tasks.count()):
        try:
            tasks.nth(i).screenshot(path=str(dest / f"tile{i + 1:02d}.png"))
            saved.append(f"tile{i + 1:02d}.png")
        except Exception:
            continue
    # The size-comparison family renders its reference object as a bare
    # ``.image`` div in the header, outside the task grid.
    ref = frame.locator(".image").first
    try:
        if ref.count():
            ref.screenshot(path=str(dest / "reference.png"))
            saved.append("reference.png")
    except Exception:
        pass
    info["saved_tiles"] = saved
    print(
        f"[{index}] prompt={(info.get('text') or '').splitlines()[:1]} "
        f"media={len(info.get('media') or [])} tiles={len(saved)}",
        flush=True,
    )
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument(
        "--only",
        default="",
        help="only keep challenges whose prompt contains this text",
    )
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args(argv)

    user = os.environ.get("RIOT_USER")
    password = os.environ.get("RIOT_PASS")
    if not user or not password:
        print("set RIOT_USER and RIOT_PASS", flush=True)
        return 2

    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = OUT / stamp
    root.mkdir(parents=True, exist_ok=True)
    summary = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME,
            headless=not args.headed,
            args=["--disable-blink-features=AutomationControlled"],
            ignore_default_args=["--enable-automation"],
        )
        for n in range(1, args.attempts + 1):
            context = browser.new_context(
                locale="en-US", viewport={"width": 1280, "height": 900}
            )
            page = context.new_page()
            try:
                page.goto(login_url(), wait_until="domcontentloaded", timeout=60000)
                page.wait_for_timeout(4500)
                page.fill('input[data-testid="input-username"]', user)
                page.fill('input[data-testid="input-password"]', password)
                page.wait_for_timeout(700)
                page.click('button[data-testid="btn-signin-submit"]', timeout=8000)
                frame = wait_challenge(page)
                if frame is None:
                    print(f"[{n}] no challenge frame", flush=True)
                    summary.append({"n": n, "error": "no challenge"})
                    continue
                page.wait_for_timeout(1200)
                if args.only:
                    prompt = frame.evaluate(
                        "() => (document.querySelector('.prompt-text') || {}).innerText || ''"
                    )
                    if args.only.lower() not in (prompt or "").lower():
                        print(f"[{n}] skip family: {prompt!r}", flush=True)
                        summary.append({"n": n, "skipped_prompt": prompt})
                        continue
                dest = root / f"attempt{n:02d}"
                page.screenshot(path=str(root / f"attempt{n:02d}_page.png"))
                summary.append({"n": n, **dump_attempt(frame, dest, n)})
            except Exception as exc:  # noqa: BLE001
                print(f"[{n}] error {exc!r}", flush=True)
                summary.append({"n": n, "error": repr(exc)})
            finally:
                context.close()
            time.sleep(2)
        browser.close()

    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print("saved", root, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
