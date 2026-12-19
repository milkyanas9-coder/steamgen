"""Capture the full-resolution challenge canvas bitmap and test in-browser image fetch."""

import asyncio
import base64
import json
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser

KEY = "4c672d35-0701-42b2-88c3-78380b0db560"


async def main():
    out = Path("artifacts/collected/canvas_hires/discord")
    out.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
    page = await ctx.new_page()
    session = HCaptchaSession(page, out)
    await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={KEY}")
    await session.click_checkbox()
    appeared = await session.wait_for_challenge(timeout=15)
    await page.wait_for_timeout(2500)
    frame = await session.challenge_frame()
    print("appeared", appeared, "frame", bool(frame))
    if frame:
        result = await frame.evaluate(
            """
            async () => {
              const c = document.querySelector('canvas');
              const out = {data: c ? c.toDataURL('image/png') : null};
              try {
                const s = document.createElement('script');
                out.globals = Object.getOwnPropertyNames(window).filter(k => /__hc/.test(k));
              } catch (e) {}
              return out;
            }
            """
        )
        data = result.get("data") or ""
        if data.startswith("data:image/png;base64,"):
            png = base64.b64decode(data.split(",", 1)[1])
            (out / "canvas_hires.png").write_bytes(png)
            print("saved canvas", len(png))
        else:
            print("no canvas data")
        # try in-browser fetch of the current task image URL from draw log
        urls = await frame.evaluate(
            """
            () => {
              const seen = [];
              return (window.__drawn_urls || seen);
            }
            """
        )
        print("urls from hook", urls)
    await page.screenshot(path=str(out / "page.png"))
    await browser.close()
    await pw.stop()


if __name__ == "__main__":
    asyncio.run(main())
