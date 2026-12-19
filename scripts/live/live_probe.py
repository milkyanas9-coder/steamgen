"""Headless live probe for per-family pass rates on the hCaptcha demo.

Each attempt gets a fresh hooked browser context (or a fresh browser with
``--fresh-browser``), solves one challenge through the normal family dispatch,
and records the prompt, family, pages, points, clicks, buttons and token.
``results.json`` is rewritten after every attempt; ``summary.json`` (with
per-family and per-prompt pass rates) is written when the run ends.

This is a measurement harness only: it does not change solvers or scripts.

Usage:
    .venv\\Scripts\\python.exe scripts/live_probe.py --key discord --attempts 4
    .venv\\Scripts\\python.exe scripts/live_probe.py --key discord \\
        --attempts 3 --max-attempts 12 --match-prompt "shorter"
    .venv\\Scripts\\python.exe scripts/live_probe.py --key difficult \\
        --attempts 2 --fresh-browser --headed
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Page, Playwright

from steamgen.agent.dispatch import classify_prompt, dispatch_challenge, read_prompt
from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser, new_hooked_context
from steamgen.agent.hooks import CHALLENGE_HOOK_JS, DUMP_JS

KEYS = {
    "easy": "c86d730b-300a-444c-a8c5-5312e7a93628",
    "moderate": "eb932362-438e-43b4-9373-141064402110",
    "discord": "4c672d35-0701-42b2-88c3-78380b0db560",
    # Steam join-captcha sitekey (type 3 = hCaptcha), fetched 2026-12-11 from
    # store.steampowered.com/join/refreshcaptcha/.  Probed only on the hCaptcha
    # demo host, which is what makes it comparable to the other demo keys.
    "steam": "8cf23430-f9c8-4aaa-9ba2-da32f65adf2e",
    "hcaptcha": "a5f74b19-9e45-40e0-b45d-47ff91b7a6c2",
    "difficult": "3fac610f-4879-4fd5-919b-ca072a134a79",
}

TOKEN_JS = (
    "() => { const el = document.querySelector('[name=\"h-captcha-response\"]');"
    " return el ? el.value : ''; }"
)

# Real hCaptcha response tokens are kilochars long.  Short values are error or
# placeholder strings (e.g. the 15-char token returned while rate-limited).
MIN_VALID_TOKEN = 100


def demo_url(key: str) -> str:
    return f"https://accounts.hcaptcha.com/demo?sitekey={KEYS[key]}"


def resolve_browser(name: str) -> tuple[str, str | None]:
    """Map the CLI browser choice to (playwright browser type, channel)."""
    if name == "msedge":
        return "chromium", "msedge"
    return "chromium", None


async def detect_user_agent(args: argparse.Namespace) -> str | None:
    """Return the real browser UA with any ``HeadlessChrome`` token removed.

    Playwright's headless launch advertises ``HeadlessChrome`` in the UA string
    even for the installed Edge channel, which is an obvious risk signal.  We
    launch once, read the real UA (version included), normalize it, and reuse it
    for every context in the run.
    """
    if args.browser == "uc":
        # Real Chrome launched by undetected-chromedriver; do not override UA.
        return args.user_agent
    if args.user_agent:
        return args.user_agent
    browser_type, channel = resolve_browser(args.browser)
    pw: Playwright | None = None
    owner: Browser | BrowserContext | None = None
    try:
        pw, owner = await launch_browser(
            headless=True, browser=browser_type, channel=channel
        )
        page = await owner.new_page()
        ua = await page.evaluate("navigator.userAgent")
        await page.close()
    except Exception:
        return None
    finally:
        if owner is not None:
            try:
                await owner.close()
            except Exception:
                pass
        if pw is not None:
            try:
                await pw.stop()
            except Exception:
                pass
    return ua.replace("HeadlessChrome", "Chrome")


def write_json(path: Path, payload: Any) -> None:
    """Atomically rewrite a JSON file so an interrupted run leaves valid data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf8",
    )
    os.replace(tmp, path)


def prompt_matches(prompt: str, needle: str | None) -> bool:
    if not needle:
        return True
    return needle.lower() in (prompt or "").lower()


async def read_token(page: Page, timeout: float = 2.0) -> str:
    token = ""
    deadline = time.time() + timeout
    while True:
        try:
            token = await page.evaluate(TOKEN_JS)
        except Exception:
            return token or ""
        if token:
            return token
        if time.time() >= deadline:
            return token or ""
        try:
            await page.wait_for_timeout(200)
        except Exception:
            return token or ""


async def wait_for_prompt(session: HCaptchaSession, timeout: float = 8.0) -> str:
    """Wait for the setup payload (canonical prompt), fall back to the DOM."""
    deadline = time.time() + timeout
    prompt = ""
    while True:
        if session.challenge is not None and session.challenge.prompt:
            return session.challenge.prompt
        frame = await session.challenge_frame()
        if frame is not None:
            try:
                dump = await frame.evaluate(DUMP_JS)
            except Exception:
                dump = None
            if (dump or {}).get("setups"):
                try:
                    prompt, _ = await read_prompt(session)
                except Exception:
                    prompt = ""
                if prompt:
                    return prompt
        # DOM fallback in case the init-script hook missed the setup payload.
        try:
            dom_prompt = await session.dom_prompt()
        except Exception:
            dom_prompt = ""
        if dom_prompt:
            return dom_prompt
        if session.pass_event.is_set() and session.challenge is None:
            return prompt
        if time.time() >= deadline:
            return prompt
        try:
            await session.page.wait_for_timeout(250)
        except Exception:
            return prompt


def empty_result() -> dict:
    return {
        "prompt": "",
        "family": "unknown",
        "dispatch_family": "",
        "pages": [],
        "points": [],
        "clicked": [],
        "buttons": [],
        "token_len": 0,
        "success": False,
        "seconds": 0.0,
        "error": "",
        "clicked_checkbox": False,
        "appeared": False,
        "screenshot": "",
        "config": {},
        "request_type": "",
        "shape_type": "",
    }


async def attempt_once(
    owner: Browser | BrowserContext,
    key: str,
    out_dir: Path,
    attempt_timeout: float,
    user_agent: str | None = None,
) -> dict:
    """Run one demo attempt in a fresh context; never raises past cleanup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rec = empty_result()
    rec["started_at"] = datetime.now().isoformat(timespec="seconds")

    ctx: BrowserContext | None = None
    page: Page | None = None
    session: HCaptchaSession | None = None
    result: dict = {}

    try:
        if isinstance(owner, BrowserContext):
            # Persistent profile mode: the context is shared across attempts,
            # so each attempt gets a fresh tab but keeps the warm profile.
            page = await owner.new_page()
        else:
            ctx = await new_hooked_context(owner, user_agent=user_agent)
            page = await ctx.new_page()
        session = HCaptchaSession(page, out_dir)

        async def solve() -> None:
            nonlocal result
            await session.goto_demo(demo_url(key), wait_ms=1800)
            rec["clicked_checkbox"] = await session.click_checkbox()
            appeared = await session.wait_for_challenge(timeout=20)
            rec["appeared"] = appeared
            if appeared:
                rec["prompt"] = await wait_for_prompt(session)
                result = await dispatch_challenge(page, session, out_dir)
            else:
                rec["error"] = "no challenge appeared"

        try:
            await asyncio.wait_for(solve(), timeout=attempt_timeout)
        except asyncio.TimeoutError:
            rec["error"] = f"attempt timed out after {attempt_timeout:.0f}s"
            rec["timed_out"] = True
        except Exception as exc:  # one bad attempt must not abort the run
            rec["error"] = repr(exc)

        token = await read_token(page, timeout=2.0)
        if token and rec.get("error") == "no challenge appeared":
            rec["error"] = ""  # checkbox solved without showing a challenge

        prompt = str(result.get("prompt") or rec.get("prompt") or "")
        rec["prompt"] = prompt
        rec["family"] = classify_prompt(prompt) if prompt else "unknown"
        rec["dispatch_family"] = str(result.get("family") or "")

        pages = result.get("pages") or []
        if not isinstance(pages, list):
            pages = [pages]
        page_records = [p for p in pages if isinstance(p, dict)]
        rec["pages"] = page_records
        rec["points"] = [p.get("points") or [] for p in page_records]
        rec["clicked"] = [p.get("clicked") or [] for p in page_records]

        buttons: list[Any] = []
        for p in page_records:
            if p.get("button"):
                buttons.append(p["button"])
        for b in result.get("buttons") or []:
            if b:
                buttons.append(b)
        rec["buttons"] = buttons

        config = result.get("config") or {}
        rec["config"] = config
        rec["request_type"] = (
            str((session.challenge.request_type if session.challenge else "") or "")
            or str(config.get("request_type") or "")
        )
        rec["shape_type"] = str(config.get("shape_type") or "")

        drag = result.get("action")
        if isinstance(drag, dict):
            rec["drag"] = {
                "from": drag.get("from"),
                "to": drag.get("to"),
                "mode": result.get("mode"),
            }
        if result.get("error"):
            rec["dispatch_error"] = str(result["error"])

        rec["token_len"] = len(token or "")
        rec["success"] = rec["token_len"] >= MIN_VALID_TOKEN or bool(result.get("success"))
        if 0 < rec["token_len"] < MIN_VALID_TOKEN:
            rec["error"] = rec.get("error") or f"short token ({rec['token_len']} chars)"
    finally:
        if session is not None:
            try:
                rec["screenshot"] = str(await session.screenshot("final.png"))
            except Exception:
                rec["screenshot"] = ""
        rec["seconds"] = round(time.time() - started, 2)
        if ctx is not None:
            try:
                await ctx.close()
            except Exception:
                pass
        elif page is not None:
            try:
                await page.close()
            except Exception:
                pass
    return rec


def build_summary(
    args: argparse.Namespace,
    results: list[dict],
    started_at: str,
    duration: float,
    out_root: Path,
) -> dict:
    matched = [r for r in results if r.get("matched")]
    wins = sum(1 for r in matched if r.get("success"))

    by_family: dict[str, dict] = {}
    by_prompt: dict[str, dict] = {}
    for rec in matched:
        family = str(rec.get("family") or "unknown")
        prompt = str(rec.get("prompt") or "(empty prompt)")
        won = 1 if rec.get("success") else 0
        for bucket, name in ((by_family, family), (by_prompt, prompt)):
            entry = bucket.setdefault(name, {"attempts": 0, "wins": 0})
            entry["attempts"] += 1
            entry["wins"] += won
        by_prompt[prompt].setdefault("family", family)

    for bucket in (by_family, by_prompt):
        for entry in bucket.values():
            entry["pass_rate"] = (
                round(entry["wins"] / entry["attempts"], 3) if entry["attempts"] else 0.0
            )

    return {
        "key": args.key,
        "sitekey": KEYS[args.key],
        "url": demo_url(args.key),
        "match_prompt": (args.match_prompt or "").strip() or None,
        "attempts_requested": args.attempts,
        "max_attempts": args.max_attempts,
        "total_attempts": len(results),
        "matching_attempts": len(matched),
        "wins": wins,
        "pass_rate": round(wins / len(matched), 3) if matched else 0.0,
        "total_wins": sum(1 for r in results if r.get("success")),
        "by_family": dict(sorted(by_family.items())),
        "by_prompt": dict(
            sorted(by_prompt.items(), key=lambda kv: (-kv[1]["attempts"], kv[0]))
        ),
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(duration, 1),
        "headless": args.uc_headless if args.browser == "uc" else args.headless,
        "browser": args.browser,
        "profile_dir": args.profile_dir,
        "uc_headless": args.uc_headless,
        "uc_visible": args.uc_visible,
        "fresh_browser": args.fresh_browser,
        "out_dir": str(out_root),
        "results_file": "results.json",
    }


async def run(args: argparse.Namespace) -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out) if args.out else Path("artifacts/runs") / f"probe_{stamp}_{args.key}"
    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    results_path = out_root / "results.json"
    summary_path = out_root / "summary.json"

    needle = (args.match_prompt or "").strip() or None
    results: list[dict] = []
    started_at = datetime.now().isoformat(timespec="seconds")
    started = time.time()
    user_agent = await detect_user_agent(args)

    pw: Playwright | None = None
    browser: Browser | BrowserContext | None = None
    uc_driver: Any | None = None
    uc_context: BrowserContext | None = None

    async def teardown() -> None:
        nonlocal pw, browser, uc_driver, uc_context
        if uc_driver is not None:
            try:
                await asyncio.to_thread(uc_driver.quit)
            except Exception:
                pass
            uc_driver = None
        if uc_context is not None:
            # driver.quit() already closed the UC browser; do not close the
            # CDP context separately.
            uc_context = None
            browser = None
        if browser is not None:
            try:
                await browser.close()
            except Exception:
                pass
            browser = None
        if pw is not None:
            try:
                await pw.stop()
            except Exception:
                pass
            pw = None

    async def ensure_browser() -> Browser | BrowserContext:
        nonlocal pw, browser, uc_driver, uc_context
        if args.browser == "uc":
            if uc_context is not None:
                return uc_context
            await teardown()
            from steamgen.agent.hcaptcha import launch_uc_context

            profile = (
                Path(args.profile_dir)
                if args.profile_dir
                else Path("artifacts/profiles/uc_chrome")
            )
            print(f"uc profile: {profile.resolve()}", flush=True)
            pw, uc_context, uc_driver = await launch_uc_context(
                profile_dir=profile,
                headless=args.uc_headless,
                visible=args.uc_visible,
            )
            browser = uc_context
            await uc_context.add_init_script(CHALLENGE_HOOK_JS)
            return uc_context
        if browser is not None:
            if isinstance(browser, BrowserContext):
                return browser
            if browser.is_connected():
                return browser
        await teardown()
        browser_type, channel = resolve_browser(args.browser)
        pw, browser = await launch_browser(
            headless=args.headless,
            profile_dir=Path(args.profile_dir) if args.profile_dir else None,
            browser=browser_type,
            channel=channel,
            user_agent=user_agent,
        )
        if isinstance(browser, BrowserContext):
            await browser.add_init_script(CHALLENGE_HOOK_JS)
        return browser

    print(f"probe output: {out_root}", flush=True)
    print(
        f"key={args.key} attempts={args.attempts} max_attempts={args.max_attempts} "
        f"match_prompt={needle!r} pw_headless={args.headless} "
        f"browser={args.browser} profile={args.profile_dir!r} "
        f"ua={user_agent!r} uc_headless={args.uc_headless} "
        f"uc_visible={args.uc_visible} "
        f"fresh_browser={args.fresh_browser} delay={args.delay}",
        flush=True,
    )

    total = 0
    matching = 0
    try:
        while total < args.max_attempts and matching < args.attempts:
            idx = total
            total += 1
            attempt_dir = out_root / f"attempt_{idx:02d}"
            try:
                active_browser = await ensure_browser()
                rec = await attempt_once(
                    active_browser,
                    args.key,
                    attempt_dir,
                    args.attempt_timeout,
                    user_agent=user_agent,
                )
            except Exception as exc:
                rec = empty_result()
                rec["started_at"] = datetime.now().isoformat(timespec="seconds")
                rec["error"] = f"attempt setup failed: {exc!r}"

            matched = prompt_matches(rec.get("prompt", ""), needle)
            rec["matched"] = matched
            rec["index"] = idx
            rec["key"] = args.key
            results.append(rec)
            if matched:
                matching += 1
            write_json(results_path, results)

            wins = sum(1 for r in results if r.get("matched") and r.get("success"))
            shown = (rec.get("prompt") or "").replace("\n", " ")[:80]
            extra = f" error={rec['error']}" if rec.get("error") else ""
            print(
                f"[{total:02d}/{args.max_attempts:02d}] "
                f"family={rec.get('family', 'unknown'):<8} "
                f"success={str(bool(rec.get('success'))):<5} "
                f"token={rec.get('token_len', 0):<5} "
                f"{rec.get('seconds', 0.0):6.1f}s "
                f"match={'Y' if matched else 'n'} "
                f"prompt={shown!r} "
                f"(matching {matching}/{args.attempts}, wins {wins}){extra}",
                flush=True,
            )

            if args.fresh_browser:
                await teardown()
            if total < args.max_attempts and matching < args.attempts:
                await asyncio.sleep(
                    max(0.0, random.uniform(args.delay * 0.6, args.delay * 1.4))
                )
    finally:
        summary = build_summary(args, results, started_at, time.time() - started, out_root)
        write_json(summary_path, summary)
        await teardown()

    print(
        f"summary: {summary['wins']}/{summary['matching_attempts']} matching wins "
        f"({summary['pass_rate']:.0%}) across {summary['total_attempts']} attempts",
        flush=True,
    )
    for family, entry in summary["by_family"].items():
        print(
            f"  {family:<8} {entry['wins']}/{entry['attempts']} "
            f"= {entry['pass_rate']:.0%}",
            flush=True,
        )
    print(f"results: {results_path}", flush=True)
    print(f"summary: {summary_path}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Measure per-family pass rates on the hCaptcha demo.",
    )
    ap.add_argument(
        "--key",
        default="discord",
        choices=sorted(KEYS),
        help="demo site key family (default: discord)",
    )
    ap.add_argument(
        "--attempts",
        type=int,
        default=4,
        help="number of matching attempts to collect (default: 4)",
    )
    ap.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="hard cap on total attempts (default: attempts * 4)",
    )
    ap.add_argument(
        "--match-prompt",
        default=None,
        help="case-insensitive substring; keep cycling until --attempts prompts match "
        "(default: no filter)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--headless",
        dest="headless",
        action="store_true",
        default=True,
        help="run without a visible browser (default)",
    )
    mode.add_argument(
        "--headed",
        dest="headless",
        action="store_false",
        help="show the browser for manual inspection",
    )
    ap.add_argument(
        "--fresh-browser",
        action="store_true",
        help="restart the whole browser (not just the context) for each attempt",
    )
    ap.add_argument(
        "--browser",
        choices=["chromium", "msedge", "uc"],
        default="chromium",
        help="chromium = bundled build; msedge = installed Edge channel; "
        "uc = real Chrome via undetected-chromedriver, attached to Playwright "
        "over CDP (off-screen headed by default, lowest automation signal)",
    )
    ap.add_argument(
        "--uc-headless",
        action="store_true",
        help="run the UC Chrome in true headless mode (more detectable; "
        "default is headed off-screen)",
    )
    ap.add_argument(
        "--uc-visible",
        action="store_true",
        help="show the UC Chrome window on the desktop (default: off-screen)",
    )
    ap.add_argument(
        "--profile-dir",
        default=None,
        help="persistent user-data directory; keeps cookies/history across "
        "attempts (warm profile, lower risk). One fresh tab per attempt.",
    )
    ap.add_argument(
        "--user-agent",
        default=None,
        help="override the browser UA; by default the real UA is detected and "
        "the HeadlessChrome token is removed",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="output directory (default: artifacts/runs/probe_<timestamp>_<key>)",
    )
    ap.add_argument(
        "--attempt-timeout",
        type=float,
        default=240.0,
        help="per-attempt wall-clock timeout in seconds",
    )
    ap.add_argument(
        "--delay",
        type=float,
        default=1.3,
        help="mean seconds between attempts, jittered around this value "
        "(default: 1.3; use 30+ to stay clear of demo rate limits)",
    )

    args = ap.parse_args(argv)
    if args.attempts < 1:
        ap.error("--attempts must be >= 1")
    if args.max_attempts is None:
        args.max_attempts = args.attempts * 4
    if args.max_attempts < 1:
        ap.error("--max-attempts must be >= 1")
    if args.max_attempts < args.attempts:
        ap.error("--max-attempts must be >= --attempts")
    if args.attempt_timeout <= 0:
        ap.error("--attempt-timeout must be > 0")
    if args.delay < 0:
        ap.error("--delay must be >= 0")
    if args.uc_headless and args.uc_visible:
        ap.error("--uc-headless and --uc-visible are mutually exclusive")
    if args.browser != "uc" and (args.uc_headless or args.uc_visible):
        ap.error("--uc-headless/--uc-visible require --browser uc")
    return args


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    args = parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
