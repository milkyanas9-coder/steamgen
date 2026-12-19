"""Capture the canvas rendering of each live challenge family."""

import asyncio
import json
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser

CASES = {
    "easy": "c86d730b-300a-444c-a8c5-5312e7a93628",
    "moderate": "eb932362-438e-43b4-9373-141064402110",
    "discord": "4c672d35-0701-42b2-88c3-78380b0db560",
}


async def main():
    out = Path("artifacts/collected/canvas")
    out.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    report = {}
    for name, key in CASES.items():
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
        page = await ctx.new_page()
        session = HCaptchaSession(page, out / name)
        try:
            await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={key}")
            await session.click_checkbox()
            appeared = await session.wait_for_challenge(timeout=15)
            await page.wait_for_timeout(1200)
            prompt = await session.dom_prompt()
            cap = await session.canvas_capture(out / name / "canvas.png") if appeared else None
            report[name] = {
                "key": key,
                "appeared": appeared,
                "prompt": prompt,
                "canvas": {"path": str(cap[0]), "box": cap[1]} if cap else None,
                "media": await session.dom_media() if appeared else [],
            }
            await page.screenshot(path=str(out / name / "page.png"))
            print(name, json.dumps(report[name], ensure_ascii=False)[:500])
        except Exception as e:
            report[name] = {"error": repr(e)}
            print(name, "ERROR", e)
        finally:
            await ctx.close()
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    await browser.close()
    await pw.stop()


if __name__ == "__main__":
    asyncio.run(main())
