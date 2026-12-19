"""Oracle test: click the gold icon on a sports task and submit; observe acceptance."""

import asyncio
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser
from steamgen.agent.hooks import CANVAS_BOX_JS, CANVAS_PNG_JS, CHALLENGE_HOOK_JS, DUMP_JS

KEY = "c86d730b-300a-444c-a8c5-5312e7a93628"
OUT = Path("artifacts/oracle") / time.strftime("%Y%m%d_%H%M%S")


def gold_blobs(png: bytes) -> list[dict]:
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    # task region on the 2x canvas
    roi = img[260:920, 20:980]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 130)).astype(
        np.uint8
    ) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 1500 or bw < 30 or bh < 30 or bw > 400 or bh > 400:
            continue
        # center in full canvas px
        cx, cy = x + bw / 2 + 20, y + bh / 2 + 260
        out.append({"area": int(area), "bbox": [int(x + 20), int(y + 260), int(bw), int(bh)], "center": [cx, cy]})
    out.sort(key=lambda d: -d["area"])
    cv2.imwrite(str(OUT / "gold_mask.png"), mask)
    return out


async def buttons(frame) -> list[dict]:
    return await frame.evaluate(
        """
        () => Array.from(document.querySelectorAll('button, [role="button"], .button-submit'))
          .map(el => { const r = el.getBoundingClientRect();
            return {tag: el.tagName, cls: el.className || '', text: (el.innerText||'').slice(0,60),
                    aria: el.getAttribute('aria-label')||'', x:r.x, y:r.y, w:r.width, h:r.height}; })
          .filter(b => b.w > 0 && b.h > 0);
        """
    )


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    report = {"key": KEY}
    try:
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
        await ctx.add_init_script(CHALLENGE_HOOK_JS)
        page = await ctx.new_page()
        session = HCaptchaSession(page, OUT)
        await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={KEY}", wait_ms=1800)
        await session.click_checkbox()
        report["appeared"] = await session.wait_for_challenge(timeout=12)
        await page.wait_for_timeout(2000)
        frame = await session.challenge_frame()
        dump = await frame.evaluate(DUMP_JS)
        setups = dump.get("setups") or []
        setup = json.loads(setups[0]["data"]) if setups else {}
        prompt = (setup.get("requester_question") or {}).get("en", "")
        report["prompt"] = prompt
        report["config"] = setup.get("request_config")
        data = await frame.evaluate(CANVAS_PNG_JS)
        png = base64.b64decode(data.split(",", 1)[1])
        (OUT / "before.png").write_bytes(png)
        box = await frame.evaluate(CANVAS_BOX_JS)
        report["box"] = box
        blobs = gold_blobs(png)
        report["gold"] = blobs
        print("prompt:", prompt)
        print("gold blobs:", blobs[:5])

        # visual with blob centers
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        for b in blobs:
            x, y, w, h = b["bbox"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 4)
        cv2.imwrite(str(OUT / "gold_vis.png"), img)

        clicked = None
        if blobs and box:
            cx, cy = blobs[0]["center"]
            px = box["x"] + cx / 2
            py = box["y"] + cy / 2
            report["click_page"] = [px, py]
            await page.mouse.move(px, py, steps=10)
            await page.mouse.click(px, py, delay=120)
            clicked = True
            await page.wait_for_timeout(600)
        report["clicked"] = clicked
        report["buttons_after_click"] = await buttons(frame)
        await page.screenshot(path=str(OUT / "after_click.png"))

        # click the most likely submit button
        submit = None
        for b in report["buttons_after_click"]:
            text = (b.get("text") or "").lower()
            cls = (b.get("cls") or "").lower()
            aria = (b.get("aria") or "").lower()
            if "submit" in cls or "verify" in text or "submit" in text or "verify" in aria:
                submit = b
                break
        if submit is None:
            # check for checkmark-style buttons
            for b in report["buttons_after_click"]:
                if "check" in (b.get("cls") or "").lower() or "check" in (b.get("aria") or "").lower():
                    submit = b
                    break
        report["submit"] = submit
        if submit:
            sx = submit["x"] + submit["w"] / 2
            sy = submit["y"] + submit["h"] / 2
            await page.mouse.click(sx, sy, delay=120)
            await page.wait_for_timeout(3500)
        dump2 = await frame.evaluate(DUMP_JS)
        setups2 = dump2.get("setups") or []
        report["n_setups_after"] = len(setups2)
        report["instances_after"] = [
            {k: v for k, v in inst.items() if k in ("__served", "__total")} for inst in (dump2.get("instances") or [])
        ]
        report["createtasks"] = len(dump2.get("createtasks") or [])
        token = await page.evaluate(
            """() => { const el = document.querySelector('[name="h-captcha-response"]'); return el ? el.value.slice(0,40) : ''; }"""
        )
        report["token"] = token
        report["pass_event"] = session.pass_event.is_set()
        await page.screenshot(path=str(OUT / "after_submit.png"))
        print(json.dumps(report, indent=2)[:4000])
    finally:
        (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        await browser.close()
        await pw.stop()


if __name__ == "__main__":
    asyncio.run(main())
