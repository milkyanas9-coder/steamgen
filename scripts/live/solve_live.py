"""Run end-to-end hCaptcha demo attempts using family dispatch."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

from steamgen.agent.dispatch import dispatch_challenge, read_prompt
from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser, new_hooked_context
from steamgen.agent.hooks import DUMP_JS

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


async def wait_for_setup(session, timeout: float = 6.0) -> bool:
    frame = await session.challenge_frame()
    if frame is None:
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            dump = await frame.evaluate(DUMP_JS)
            if (dump or {}).get("setups"):
                return True
        except Exception:
            return False
        await session.page.wait_for_timeout(250)
    return False


async def attempt(page, key: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = HCaptchaSession(page, out_dir)
    started = time.time()
    await session.goto_demo(
        f"https://accounts.hcaptcha.com/demo?sitekey={key}", wait_ms=1700
    )
    clicked = await session.click_checkbox()
    appeared = await session.wait_for_challenge(timeout=15)
    if appeared:
        await wait_for_setup(session)
        try:
            prompt, _ = await read_prompt(session)
        except Exception:
            prompt = ""
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf8")
        result = await dispatch_challenge(page, session, out_dir)
    else:
        result = {"success": False, "error": "no challenge appeared"}
    token = await page.evaluate(
        """() => { const el = document.querySelector('[name="h-captcha-response"]'); return el ? el.value : ''; }"""
    )
    result.update(
        {
            "clicked_checkbox": clicked,
            "appeared": appeared,
            "token_len": len(token or ""),
            "success": bool(result.get("success") or token),
            "seconds": round(time.time() - started, 1),
        }
    )
    await page.screenshot(path=str(out_dir / "final.png"))
    return result


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="easy", choices=sorted(KEYS))
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    key = KEYS[args.key]
    root = Path(args.out or f"artifacts/runs/{time.strftime('%Y%m%d_%H%M%S')}_{args.key}")
    root.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=args.headless)
    results = []
    try:
        ctx = await new_hooked_context(browser)
        page = await ctx.new_page()
        for i in range(args.attempts):
            out = root / f"attempt_{i:02d}"
            try:
                res = await attempt(page, key, out)
            except Exception as exc:
                res = {"success": False, "error": repr(exc)}
            res["index"] = i
            results.append(res)
            (root / "results.json").write_text(
                json.dumps(results, indent=2, default=str), encoding="utf8"
            )
            print(f"[{i}] success={res.get('success')} family={res.get('family')} "
                  f"prompt={res.get('prompt', '')!r} err={res.get('error', '')!r}", flush=True)
            await page.goto("about:blank")
            await page.wait_for_timeout(int(random.uniform(2500, 5000)))
    finally:
        await browser.close()
        await pw.stop()
    n = len(results)
    wins = sum(1 for r in results if r.get("success"))
    print(f"pass rate: {wins}/{n} = {wins / max(1, n):.0%}")
    (root / "summary.json").write_text(
        json.dumps({"key": args.key, "attempts": n, "wins": wins}, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    asyncio.run(main())
