"""Collect live hCaptcha challenge instances with setup data and hi-res canvas."""

import asyncio
import base64
import json
import time
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser
from steamgen.agent.hooks import CANVAS_BOX_JS, CANVAS_PNG_JS, CHALLENGE_HOOK_JS, DUMP_JS

KEYS = {
    "easy": "c86d730b-300a-444c-a8c5-5312e7a93628",
    "moderate": "eb932362-438e-43b4-9373-141064402110",
    "discord": "4c672d35-0701-42b2-88c3-78380b0db560",
    "hcaptcha": "a5f74b19-9e45-40e0-b45d-47ff91b7a6c2",
}

STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = Path("artifacts/live") / STAMP


async def collect_one(browser, key: str, label: str, idx: int) -> dict:
    d = OUT / f"{idx:02d}_{label}"
    d.mkdir(parents=True, exist_ok=True)
    ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
    await ctx.add_init_script(CHALLENGE_HOOK_JS)
    page = await ctx.new_page()
    session = HCaptchaSession(page, d)
    meta: dict = {"key": key, "label": label, "idx": idx, "started": time.time()}
    try:
        await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={key}", wait_ms=1800)
        meta["clicked"] = await session.click_checkbox()
        meta["appeared"] = await session.wait_for_challenge(timeout=12)
        await page.wait_for_timeout(2200)
        meta["prompt_dom"] = await session.dom_prompt()
        frame = await session.challenge_frame()
        if frame:
            dump = await frame.evaluate(DUMP_JS)
            (d / "dump.json").write_text(json.dumps(dump, indent=2)[:8_000_000], encoding="utf8")
            data = await frame.evaluate(CANVAS_PNG_JS)
            if data and data.startswith("data:image/png;base64,"):
                (d / "canvas.png").write_bytes(base64.b64decode(data.split(",", 1)[1]))
            box = await frame.evaluate(CANVAS_BOX_JS)
            meta["canvas_box"] = box
            setups = dump.get("setups") or []
            if setups:
                s = json.loads(setups[0]["data"])
                meta.update(
                    {
                        "prompt": s.get("requester_question"),
                        "request_type": s.get("request_type"),
                        "shape_type": (s.get("request_config") or {}).get("shape_type"),
                        "min": (s.get("request_config") or {}).get("min_shapes_per_image"),
                        "max": (s.get("request_config") or {}).get("max_shapes_per_image"),
                        "n_tasks": len(s.get("tasklist") or []),
                        "task_uris": [t.get("datapoint_uri") for t in (s.get("tasklist") or [])],
                    }
                )
            meta["draws"] = len(dump.get("draws") or [])
        await session.screenshot("page.png")
    except Exception as e:
        meta["error"] = repr(e)
    finally:
        meta["ended"] = time.time()
        (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
        await ctx.close()
    return meta


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    idx = 0
    summary = []
    try:
        for round_no in range(4):
            for label, key in KEYS.items():
                meta = await collect_one(browser, key, label, idx)
                idx += 1
                summary.append(meta)
                p = meta.get("prompt") or meta.get("prompt_dom")
                if isinstance(p, dict):
                    p = p.get("en", "")
                print(
                    f"{idx:02d} {label:9s} | {meta.get('request_type')} | {meta.get('shape_type')} "
                    f"min={meta.get('min')} max={meta.get('max')} | {str(p)[:90]}"
                )
                await asyncio.sleep(1.5)
    finally:
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
        await browser.close()
        await pw.stop()


if __name__ == "__main__":
    asyncio.run(main())
