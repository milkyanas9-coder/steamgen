"""Diagnostic: open the hCaptcha demo, capture a challenge, dump DOM + network."""

import asyncio
import json
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser


async def main():
    out = Path("artifacts/collected/probe")
    out.mkdir(parents=True, exist_ok=True)
    pw, ctx = await launch_browser(headless=False)
    browser = ctx
    page = await browser.new_page()
    session = HCaptchaSession(page, out)
    await session.goto_demo()
    print("title:", await page.title())
    print("frames:", [f.url for f in page.frames])
    clicked = await session.click_checkbox()
    print("checkbox clicked:", clicked)
    got = await session.wait_for_challenge(timeout=20)
    print("challenge appeared:", got)
    await page.wait_for_timeout(1500)
    d = await session.dump_state("diagnostic")
    print("dump:", d.resolve())
    if session.challenge:
        print("payload:", session.challenge.request_type, session.challenge.prompt, len(session.challenge.images))
    print("dom prompt:", await session.dom_prompt())
    tiles = await session.dom_tiles()
    print("dom tiles:", len(tiles), [t.index for t in tiles])
    await page.wait_for_timeout(2000)
    await browser.close()
    await pw.stop()


if __name__ == "__main__":
    asyncio.run(main())
