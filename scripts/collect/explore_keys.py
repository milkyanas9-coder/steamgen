"""Explore which demo site keys produce which hCaptcha challenge families."""

import asyncio
import json
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser

KEYS = {
    "easy": "c86d730b-300a-444c-a8c5-5312e7a93628",
    "moderate": "eb932362-438e-43b4-9373-141064402110",
    "difficult": "3fac610f-4879-4fd5-919b-ca072a134a79",
    "hcaptcha": "a5f74b19-9e45-40e0-b45d-47ff91b7a6c2",
    "epic": "91e4137f-95af-4bc9-97af-cdcedce21c8c",
    "discord": "4c672d35-0701-42b2-88c3-78380b0db560",
    "signup": "13257c82-e129-4f09-a733-2a7cb3102832",
    "newtype": "ace50dd0-0d68-44ff-931a-63b670c7eed7",
}


async def main():
    out = Path("artifacts/collected/keys")
    out.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    report = {}
    for name, key in KEYS.items():
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
        page = await ctx.new_page()
        session = HCaptchaSession(page, out / name)
        try:
            await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={key}", wait_ms=2500)
            clicked = await session.click_checkbox()
            appeared = await session.wait_for_challenge(timeout=12)
            await page.wait_for_timeout(1200)
            tiles = await session.dom_tiles() if appeared else []
            media = await session.dom_media() if appeared else []
            prompt = (session.challenge.prompt if session.challenge else "") or (await session.dom_prompt() if appeared else "")
            d = await session.dump_state("state") if appeared else None
            report[name] = {
                "key": key,
                "clicked": clicked,
                "challenge": appeared,
                "request_type": session.challenge.request_type if session.challenge else None,
                "prompt": prompt,
                "n_tiles": len(tiles),
                "media": media[:4],
                "dump": str(d) if d else None,
            }
            await page.screenshot(path=str(out / f"{name}.png"))
            print(name, json.dumps({k: v for k, v in report[name].items() if k not in ("media", "dump")}, ensure_ascii=False))
        except Exception as e:
            report[name] = {"key": key, "error": repr(e)}
            print(name, "ERROR", e)
        finally:
            await ctx.close()
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    await browser.close()
    await pw.stop()


if __name__ == "__main__":
    asyncio.run(main())
