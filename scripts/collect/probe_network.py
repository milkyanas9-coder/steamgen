"""Deep network/JS probe of live hCaptcha challenge families."""

import asyncio
import json
import re
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser

CASES = {
    "easy": "c86d730b-300a-444c-a8c5-5312e7a93628",
    "moderate": "eb932362-438e-43b4-9373-141064402110",
    "discord": "4c672d35-0701-42b2-88c3-78380b0db560",
}

INTERESTING = re.compile(r"(challenge|getcaptcha|captcha|asset|sprite|icon|image|json|entity)", re.I)


async def main():
    out = Path("artifacts/collected/network")
    out.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    report = {}
    for name, key in CASES.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
        page = await ctx.new_page()
        session = HCaptchaSession(page, d)
        reqs: list[dict] = []
        resps: list[dict] = []

        def on_request(req):
            try:
                if INTERESTING.search(req.url):
                    reqs.append(
                        {
                            "method": req.method,
                            "url": req.url[:400],
                            "type": req.resource_type,
                            "post": (req.post_data or "")[:1000],
                        }
                    )
            except Exception:
                pass

        async def on_response(resp):
            try:
                if not INTERESTING.search(resp.url):
                    return
                ctype = (resp.headers.get("content-type") or "").lower()
                entry = {"url": resp.url[:400], "status": resp.status, "ctype": ctype}
                if "json" in ctype or url_has_json(resp.url):
                    try:
                        body = await resp.body()
                        entry["len"] = len(body)
                        txt = body[:300_000].decode("utf8", "replace")
                        entry["body"] = txt
                        fname = re.sub(r"[^a-zA-Z0-9._-]+", "_", resp.url.split("?")[0])[-120:]
                        (d / f"resp_{len(resps):03d}_{fname}.json").write_text(txt, encoding="utf8", errors="replace")
                    except Exception as e:
                        entry["err"] = repr(e)
                resps.append(entry)
            except Exception:
                pass

        def url_has_json(url: str) -> bool:
            return ".json" in url.lower()

        page.on("request", on_request)
        page.on("response", lambda r: asyncio.create_task(on_response(r)))
        try:
            await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={key}")
            await session.click_checkbox()
            appeared = await session.wait_for_challenge(timeout=15)
            await page.wait_for_timeout(2000)
            prompt = await session.dom_prompt() if appeared else ""
            cap = await session.canvas_capture(d / "canvas.png") if appeared else None
            report[name] = {"key": key, "appeared": appeared, "prompt": prompt, "canvas": bool(cap)}

            # evaluate globals in challenge frame
            globals_dump = {}
            frame = await session.challenge_frame()
            if frame:
                try:
                    globals_dump = await frame.evaluate(
                        """
                        () => {
                          const out = {};
                          for (const k of Object.getOwnPropertyNames(window)) {
                            if (!/captcha|challenge|hcap|data|state|store|entit|image|task|prompt|canvas/i.test(k)) continue;
                            try {
                              const v = window[k];
                              if (v === null || v === undefined) { out[k] = String(v); continue; }
                              if (typeof v === 'function') { out[k] = 'function'; continue; }
                              if (typeof v === 'object') {
                                const s = JSON.stringify(v);
                                out[k] = s ? s.slice(0, 1500) : '{}';
                              } else out[k] = String(v).slice(0, 300);
                            } catch (e) { out[k] = 'ERR ' + e; }
                          }
                          try {
                            out['__scripts'] = Array.from(document.scripts).map(s => s.src).filter(Boolean);
                            out['__canvas'] = Array.from(document.querySelectorAll('canvas')).map(c => ({
                              w: c.width, h: c.height,
                              cls: c.className, id: c.id,
                              attrs: Array.from(c.attributes).map(a => [a.name, a.value.slice(0, 200)]),
                            }));
                            out['__perf'] = performance.getEntriesByType('resource').map(e => e.name).filter(u => /captcha|asset|static|challenge/i.test(u)).slice(0, 200);
                          } catch (e) {}
                          return out;
                        }
                        """
                    )
                except Exception as e:
                    globals_dump = {"error": repr(e)}
            (d / "globals.json").write_text(json.dumps(globals_dump, indent=2)[:3_000_000], encoding="utf8")

            # parent page globals
            parent_dump = {}
            try:
                parent_dump = await page.evaluate(
                    """() => {
                      const out = {};
                      for (const k of Object.getOwnPropertyNames(window)) {
                        if (!/hcap|captcha|config|challenge/i.test(k)) continue;
                        try { const v = window[k]; out[k] = typeof v === 'object' ? JSON.stringify(v).slice(0, 1000) : String(v).slice(0, 200); } catch (e) {}
                      }
                      return out;
                    }"""
                )
            except Exception as e:
                parent_dump = {"error": repr(e)}
            (d / "parent_globals.json").write_text(json.dumps(parent_dump, indent=2)[:1_000_000], encoding="utf8")

            (d / "requests.json").write_text(json.dumps(reqs, indent=2)[:3_000_000], encoding="utf8")
            (d / "responses.json").write_text(json.dumps(resps, indent=2)[:3_000_000], encoding="utf8")
            await page.screenshot(path=str(d / "page.png"))
            print(name, json.dumps(report[name], ensure_ascii=False))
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
