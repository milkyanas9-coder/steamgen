"""Drive Steam's real join flow with the project solvers (UC Chrome only).

Phases:
  join    fill email + country, solve hCaptcha, click Continue, dump next step
  create  fill account name/password and submit (added after join recon)
  verify  enter the emailed code/link step (added after join recon)

The browser is real Chrome launched by undetected-chromedriver and attached to
Playwright over CDP, so the existing hCaptcha session/dispatch code is reused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from playwright.async_api import Page

from steamgen.agent.dispatch import dispatch_challenge
from steamgen.agent.hcaptcha import HCaptchaSession, launch_uc_context
from steamgen.agent.humanize import (
    human_click_locator,
    human_move,
    human_pause,
    human_type,
)

JOIN_URL = "https://store.steampowered.com/join/"
TOKEN_JS = (
    "() => { const el = document.querySelector('[name=\"h-captcha-response\"]');"
    " return el ? el.value : ''; }"
)
WIDGET_TOKEN_JS = (
    "() => {"
    " if (typeof hcaptcha === 'undefined') return '';"
    " const inst = (typeof g_hcaptchaInstance !== 'undefined') ? g_hcaptchaInstance : null;"
    " try { return hcaptcha.getResponse(inst) || ''; } catch (e) { return ''; }"
    " }"
)
MIN_VALID_TOKEN = 100


def mask_email(email: str) -> str:
    if "@" not in email:
        return email
    local, domain = email.split("@", 1)
    return f"{local[:2]}***@{domain}"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf8")
    tmp.replace(path)


async def read_token(page: Page) -> str:
    try:
        return await page.evaluate(TOKEN_JS) or ""
    except Exception:
        return ""


async def read_widget_token(page: Page) -> str:
    """Token from Steam's active hCaptcha instance (what CaptchaText() sends)."""
    try:
        return await page.evaluate(WIDGET_TOKEN_JS) or ""
    except Exception:
        return ""


async def read_gid(page: Page) -> str:
    try:
        return await page.evaluate(
            "() => { const el = document.querySelector('#captchagid'); return el ? el.value : ''; }"
        ) or ""
    except Exception:
        return ""


async def wait_for_new_gid(page: Page, old_gid: str, timeout: float = 25) -> str:
    """Wait for Steam's post-failure captcha refresh to install a new gid."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        gid = await read_gid(page)
        if gid and gid != old_gid and gid != "-1":
            return gid
        await page.wait_for_timeout(300)
    return await read_gid(page)


async def wait_for_challenge_or_pass(
    session: HCaptchaSession, page: Page, timeout: float = 30
) -> tuple[bool, str]:
    """Wait for a challenge payload/canvas, or a pass token.

    Steam preloads the hCaptcha iframes, so the mere presence of a challenge
    frame is not enough; require a parsed payload, a canvas, or a pass token.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        token = await read_token(page)
        if token and len(token) >= MIN_VALID_TOKEN:
            return True, token
        if session.challenge is not None and session.challenge.prompt:
            return False, ""
        frame = await session.challenge_frame()
        if frame is not None:
            try:
                if await frame.locator("canvas").count():
                    return False, ""
            except Exception:
                pass
        await page.wait_for_timeout(400)
    return False, ""


WARMUP_PAGES = (
    "https://store.steampowered.com/",
    "https://store.steampowered.com/app/730/CounterStrike_2/",
    "https://store.steampowered.com/specials/",
    "https://store.steampowered.com/search/?term=indie",
)


async def warm_up(page: Page, out_dir: Path, seconds: float = 120.0) -> dict:
    """Browse Steam like a shopper before signup.

    A brand-new profile that goes straight to /join with zero history is an
    obvious automation shape.  Store browsing establishes real Steam cookies
    and gives the risk engine some ordinary reading/scroll behaviour first.
    """
    started = time.time()
    visited: list[dict] = []
    viewport = page.viewport_size or {"width": 1920, "height": 1000}
    index = 0
    while time.time() - started < seconds:
        url = WARMUP_PAGES[index % len(WARMUP_PAGES)]
        index += 1
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)
        except Exception:
            continue
        await page.wait_for_timeout(random.uniform(1800, 3200))
        try:
            for sel in (
                "#acceptAllButton",
                "button:has-text('Accept all')",
                "button:has-text('Accept All')",
            ):
                button = page.locator(sel).first
                if await button.count() and await button.is_visible():
                    await human_click_locator(page, button)
                    await page.wait_for_timeout(random.uniform(700, 1500))
                    break
        except Exception:
            pass
        dwell_until = min(
            time.time() + random.uniform(18, 28), started + seconds
        )
        while time.time() < dwell_until:
            await human_move(
                page,
                random.uniform(0.15, 0.85) * viewport["width"],
                random.uniform(0.25, 0.8) * viewport["height"],
                speed=1.25,
            )
            await page.mouse.wheel(0, random.uniform(220, 680))
            await page.wait_for_timeout(random.uniform(900, 2100))
        visited.append({"url": page.url, "at_s": round(time.time() - started, 1)})
        try:
            await page.screenshot(path=str(out_dir / f"warm_{index}.png"))
        except Exception:
            pass
    return {"seconds": round(time.time() - started, 1), "visited": visited}


async def phase_join(args: argparse.Namespace, out_dir: Path) -> dict:
    profile = Path(args.profile_dir).resolve()
    profile.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    pw, ctx, driver = await launch_uc_context(
        profile_dir=profile, headless=False, visible=args.visible
    )
    result: dict = {
        "phase": "join",
        "email": args.email,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "profile": str(profile),
        "out_dir": str(out_dir),
    }
    timeline: dict[str, float | str] = {}

    def mark(name: str) -> None:
        now = time.time()
        timeline[name] = round(now, 3)
        timeline[name + "_at"] = datetime.fromtimestamp(now).isoformat(timespec="milliseconds")

    captcha_payloads: list[dict] = []

    def on_response(response) -> None:
        if "/join/refreshcaptcha" not in response.url:
            return

        async def _capture() -> None:
            try:
                body = await response.text()
                captcha_payloads.append(
                    {"ts": round(time.time(), 3), "status": response.status, "body": body[:4000]}
                )
            except Exception as exc:  # noqa: BLE001
                captcha_payloads.append(
                    {"ts": round(time.time(), 3), "status": response.status, "error": repr(exc)}
                )

        asyncio.create_task(_capture())

    page: Page | None = None
    try:
        page = await ctx.new_page()
        page.on("response", on_response)
        session = HCaptchaSession(page, out_dir)

        await page.bring_to_front()
        if args.warmup > 0:
            mark("warmup_start")
            result["warmup"] = await warm_up(page, out_dir, args.warmup)
            mark("warmup_done")
        mark("nav_start")
        await page.goto(JOIN_URL, wait_until="domcontentloaded", timeout=90000)
        mark("nav_done")
        await page.wait_for_selector("#email", state="visible", timeout=30000)
        await human_pause(page, 0.4, 0.9)
        await human_type(page, page.locator("#email"), args.email, wpm=240)
        await human_pause(page, 0.25, 0.6)
        await human_move(
            page,
            random.uniform(0.35, 0.7) * 1280,
            random.uniform(0.3, 0.55) * 900,
            speed=1.2,
        )
        await human_pause(page, 0.3, 0.8)
        await human_type(page, page.locator("#reenter_email"), args.email, wpm=250)
        await human_pause(page, 0.3, 0.8)
        # Country stays at the site default (geo-IP), matching a normal visit.
        try:
            agree = page.locator("label[for='i_agree_check']").first
            if not await agree.count():
                agree = page.locator("#i_agree_check").first
            await human_click_locator(page, agree)
            if not await page.is_checked("#i_agree_check"):
                await page.check("#i_agree_check", timeout=3000)
        except Exception:
            try:
                await page.check("#i_agree_check", timeout=3000)
            except Exception:
                pass
        result["email_filled"] = True
        mark("form_filled")

        # Casual pointer drift before touching the widget.
        viewport = page.viewport_size or {"width": 1280, "height": 900}
        await human_move(
            page,
            random.uniform(0.25, 0.75) * viewport["width"],
            random.uniform(0.55, 0.75) * viewport["height"],
        )
        await human_pause(page, 0.4, 0.9)

        await page.screenshot(path=str(out_dir / "01_form.png"), full_page=True)

        ajax_requests: list[dict] = []

        def on_request(req) -> None:
            if "/join/ajax" in req.url:
                ajax_requests.append(
                    {
                        "url": req.url,
                        "method": req.method,
                        "post_data": (req.post_data or "")[:6000],
                    }
                )

        page.on("request", on_request)

        attempts: list[dict] = []
        final_token = ""
        final_attempt: dict | None = None
        max_attempts = max(1, int(args.attempts))
        previous_gid = ""
        submitted_tokens: set[str] = set()
        old_token = ""

        for attempt_idx in range(max_attempts):
            attempt: dict = {"attempt": attempt_idx}
            if attempt_idx > 0:
                # Steam calls RefreshCaptcha() after a rejected token.  Solve
                # the fresh widget in this same session instead of starting
                # over with a new browser and a cold hCaptcha identity.
                gid = await wait_for_new_gid(page, previous_gid, timeout=25)
                attempt["gid"] = gid
                session.challenge = None
                session.pass_event.clear()
                old_token = await read_token(page)
                await page.wait_for_timeout(500)
                clicked = await session.click_checkbox()
                attempt["clicked_checkbox"] = clicked
                mark(f"attempt{attempt_idx}_checkbox")
                if old_token:
                    deadline = time.time() + 5
                    while time.time() < deadline:
                        token = await read_token(page)
                        if token != old_token:
                            break
                        await page.wait_for_timeout(250)
            else:
                clicked = await session.click_checkbox()
                result["clicked_checkbox"] = clicked
                mark("checkbox_clicked")

            passed, token = await wait_for_challenge_or_pass(
                session, page, timeout=args.timeout
            )
            if attempt_idx > 0 and token and token == old_token:
                # The refreshed widget has not published its new response yet.
                deadline = time.time() + 10
                while time.time() < deadline:
                    await page.wait_for_timeout(300)
                    candidate = await read_token(page)
                    if candidate != old_token:
                        token = candidate
                        break
                if token == old_token:
                    token = ""
                    passed = False
            attempt["immediate_pass"] = bool(passed)
            if attempt_idx == 0:
                mark("challenge_or_pass")
                result["immediate_pass"] = bool(passed)

            if not passed:
                challenge = session.challenge
                if challenge is not None:
                    attempt["request_type"] = challenge.request_type
                    attempt["prompt"] = challenge.prompt
                    attempt["shapes"] = challenge.max_shapes
                    attempt["task_images"] = len(challenge.images)
                    if attempt_idx == 0:
                        for i, img in enumerate(challenge.images[:12]):
                            img.save(out_dir / f"task_{i:02d}.png")
                frame = await session.challenge_frame()
                if frame is not None:
                    try:
                        attempt["prompt_dom"] = await session.dom_prompt()
                    except Exception:
                        pass
                await page.screenshot(
                    path=str(out_dir / f"02_challenge_a{attempt_idx}.png"),
                    full_page=True,
                )
                attempt["dispatch"] = await dispatch_challenge(
                    page, session, out_dir / f"solve_a{attempt_idx}"
                )
                token = await read_token(page)
                widget_token = await read_widget_token(page)
                if len(widget_token) >= MIN_VALID_TOKEN:
                    token = widget_token

            attempt["token_len"] = len(token)
            attempt["solved"] = len(token) >= MIN_VALID_TOKEN
            attempts.append(attempt)
            if attempt_idx == 0:
                result["token_len"] = len(token)
                result["solved"] = attempt["solved"]
                if attempt.get("prompt_dom"):
                    result["prompt_dom"] = attempt["prompt_dom"]
                result["dispatch"] = attempt.get("dispatch")
                mark("token_seen")

            if not attempt["solved"]:
                break

            # Compare the hidden field with what Steam's own JS will send:
            # CaptchaText() calls hcaptcha.getResponse(g_hcaptchaInstance).
            try:
                widget = await page.evaluate(
                    """() => {
                        const dom = document.querySelector('[name="h-captcha-response"]');
                        const hasH = typeof hcaptcha !== 'undefined';
                        const inst = (typeof g_hcaptchaInstance !== 'undefined') ? g_hcaptchaInstance : null;
                        let resp = null;
                        try { resp = hasH ? hcaptcha.getResponse(inst) : null; } catch (e) { resp = 'ERR:' + e; }
                        return {hasH, inst, resp, dom: dom ? dom.value : ''};
                    }"""
                )
                attempt["widget"] = {
                    "has_hcaptcha": widget.get("hasH"),
                    "has_instance": widget.get("inst") is not None,
                    "response_len": len(widget.get("resp") or ""),
                    "dom_len": len(widget.get("dom") or ""),
                    "response_matches_dom": (widget.get("resp") or "")
                    == (widget.get("dom") or ""),
                }
                if attempt_idx == 0:
                    result["widget"] = attempt["widget"]
            except Exception as exc:
                attempt["widget_error"] = repr(exc)

            if token in submitted_tokens:
                attempt["duplicate_token"] = True
                attempt["solved"] = False
                break
            submitted_tokens.add(token)

            previous_gid = await read_gid(page)
            attempt["gid"] = previous_gid
            await page.wait_for_timeout(random.uniform(300, 800))
            mark(f"submit_click_a{attempt_idx}")
            try:
                async with page.expect_response(
                    lambda r: "/join/ajaxverifyemail" in r.url, timeout=30000
                ) as resp_info:
                    submit_button = page.locator("#createAccountButton")
                    if not await human_click_locator(page, submit_button):
                        await page.click("#createAccountButton", timeout=15000)
                resp = await resp_info.value
                mark(f"submit_response_a{attempt_idx}")
                attempt["submit_status"] = resp.status
                try:
                    attempt["submit_response"] = (await resp.text())[:4000]
                except Exception as exc:
                    attempt["submit_response_error"] = repr(exc)
            except Exception as exc:
                attempt["submit_error"] = repr(exc)

            final_token = token
            final_attempt = attempt
            try:
                body = json.loads(attempt.get("submit_response") or "{}")
            except Exception:
                body = {}
            if body.get("success") == 1:
                break
            # 101 means the token was rejected.  Steam has already refreshed
            # the widget, so solve the fresh one in this same session.
            if body.get("success") != 101:
                break
            await page.wait_for_timeout(1200)

        result["attempts"] = attempts
        result["solved"] = any(a.get("solved") for a in attempts)
        if final_attempt is not None:
            result["submit_status"] = final_attempt.get("submit_status")
            result["submit_response"] = final_attempt.get("submit_response")
            result["submit_error"] = final_attempt.get("submit_error")
        result["ajax_requests"] = ajax_requests

        if result["solved"]:
            await page.wait_for_timeout(3000)
            result["next_url"] = page.url
            result["next_title"] = await page.title()
            result["next_text"] = (await page.evaluate("document.body.innerText"))[:4000]
            result["next_elements"] = await page.evaluate(
                """() => {
                    const out = [];
                    for (const el of document.querySelectorAll('input, select, button, a[role=button]')) {
                        const r = el.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0) continue;
                        out.push({tag: el.tagName, type: el.type || '', id: el.id || '',
                                  name: el.name || '', placeholder: el.placeholder || '',
                                  text: (el.innerText || '').trim().slice(0, 80)});
                    }
                    return out;
                }"""
            )
            await page.screenshot(path=str(out_dir / "04_next_step.png"), full_page=True)
        else:
            result["error"] = "no valid hCaptcha token"
            await page.screenshot(path=str(out_dir / "04_failed.png"), full_page=True)

        token = final_token or token

        # Token diagnostics run after the submit so they never age the token.
        if token:
            # Short-lived diagnostic copy; never commit or share this file.
            (out_dir / "token.txt").write_text(token, encoding="utf8")
            try:
                import base64 as _b64

                import msgpack

                parts = token.split(".")
                raw = _b64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
                claims = msgpack.unpackb(raw, strict_map_key=False)
                result["token_claims"] = {
                    "exp": claims.get("exp"),
                    "kr": claims.get("kr"),
                    "shard_id": claims.get("shard_id"),
                    "passkey_len": len(claims.get("passkey") or b""),
                }
            except Exception as exc:
                result["token_claims_error"] = repr(exc)
        await session.dump_state("state")
        if result["solved"]:
            await page.screenshot(path=str(out_dir / "03_after_solve.png"), full_page=True)
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
        if page is not None:
            try:
                await page.screenshot(path=str(out_dir / "99_error.png"), full_page=True)
            except Exception:
                pass
    finally:
        result["finished_at"] = datetime.now().isoformat(timespec="seconds")
        result["timeline"] = timeline
        result["refresh_payloads"] = captcha_payloads
        write_json(out_dir / "result.json", result)
        try:
            await asyncio.to_thread(driver.quit)
        except Exception:
            pass
        try:
            await pw.stop()
        except Exception:
            pass
    return result


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Steam join flow driver (UC Chrome).")
    ap.add_argument("--email", required=True, help="email to register")
    ap.add_argument("--phase", choices=["join", "create", "verify"], default="join")
    ap.add_argument("--profile-dir", default="artifacts/profiles/uc_steam_signup")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument(
        "--attempts",
        type=int,
        default=2,
        help="captcha submissions in one browser session (Steam refreshes after a reject)",
    )
    ap.add_argument(
        "--warmup",
        type=float,
        default=120.0,
        help="seconds to browse Steam before opening /join (0 disables)",
    )
    ap.add_argument("--visible", action="store_true", help="show the Chrome window")
    ap.add_argument("--account-name", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--code", default=None)
    args = ap.parse_args(argv)
    if args.phase != "join":
        ap.error("only --phase join is implemented until the next step is captured")
    return args


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path("artifacts/runs") / f"steam_join_{stamp}"
    result = asyncio.run(phase_join(args, out_dir.resolve()))
    print(json.dumps({k: v for k, v in result.items() if k not in ("next_text",)}, indent=2)[:8000])
    print("out:", out_dir.resolve())


if __name__ == "__main__":
    main()
