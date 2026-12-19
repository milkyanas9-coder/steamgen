"""Hook hCaptcha challenge internals: capture _data/tasklist, messages, image sources."""

import asyncio
import json
from pathlib import Path

from steamgen.agent.hcaptcha import HCaptchaSession, launch_browser

CASES = {
    "easy": "c86d730b-300a-444c-a8c5-5312e7a93628",
    "moderate": "eb932362-438e-43b4-9373-141064402110",
    "discord": "4c672d35-0701-42b2-88c3-78380b0db560",
}

INIT = r"""
(() => {
  window.__hc_log = [];
  window.__hc_msgs = [];
  window.__hc_setups = [];
  window.__hc_images = [];
  window.__hc_draws = [];
  window.__hc_instances = [];

  function note(kind, payload) {
    try {
      const s = JSON.stringify(payload);
      window.__hc_log.push({kind, s: (s || '').slice(0, 2000)});
      if (window.__hc_log.length > 500) window.__hc_log.shift();
    } catch (e) {}
  }

  // message capture
  window.addEventListener('message', (e) => {
    try {
      let d = e.data;
      if (d && typeof d === 'object') d = JSON.stringify(d);
      window.__hc_msgs.push(String(d).slice(0, 4000));
    } catch (err) {}
  }, true);

  // image src capture
  try {
    const desc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
    Object.defineProperty(HTMLImageElement.prototype, 'src', {
      configurable: true,
      get: desc.get,
      set(v) {
        try {
          if (window.__hc_images.length < 500) {
            window.__hc_images.push({src: String(v).slice(0, 300), stack: (new Error()).stack.slice(0, 300)});
          }
        } catch (e) {}
        return desc.set.call(this, v);
      },
    });
  } catch (e) {}

  // drawImage capture for 2d contexts
  for (const proto of [window.CanvasRenderingContext2D, window.OffscreenCanvasRenderingContext2D]) {
    if (!proto) continue;
    try {
      const orig = proto.prototype.drawImage;
      proto.prototype.drawImage = function (img) {
        try {
          if (window.__hc_draws.length < 3000) {
            const args = Array.prototype.slice.call(arguments, 1).map((a) => (typeof a === 'number' ? Math.round(a) : a));
            window.__hc_draws.push({
              w: img && img.width, h: img && img.height,
              src: img && img.src ? String(img.src).slice(0, 160) : (img && img.tagName ? img.tagName : typeof img),
              args,
            });
          }
        } catch (e) {}
        return orig.apply(this, arguments);
      };
    } catch (e) {}
  }

  // wrap the challenge class via accessor on the global name
  let real;
  try {
    Object.defineProperty(window, 'image_label_area_select', {
      configurable: true,
      get() { return real; },
      set(v) {
        try {
          note('define', {type: typeof v, keys: v ? Object.getOwnPropertyNames(v) : []});
          real = new Proxy(v, {
            construct(target, args, newTarget) {
              const inst = Reflect.construct(target, args, newTarget);
              try {
                window.__hc_instances.push(inst);
                const origSetup = inst.setup;
                inst.setup = function (data, orientation) {
                  try {
                    window.__hc_setups.push({
                      data: JSON.stringify(data).slice(0, 200000),
                      orientation,
                    });
                  } catch (e) {}
                  return origSetup.apply(this, arguments);
                };
                const origCreate = inst.createTask;
                if (origCreate) {
                  inst.createTask = function () {
                    try {
                      note('createTask', Array.prototype.slice.call(arguments, 0, 1));
                    } catch (e) {}
                    return origCreate.apply(this, arguments);
                  };
                }
              } catch (e) {}
              return inst;
            },
            apply(target, thisArg, args) {
              const r = Reflect.apply(target, thisArg, args);
              try { window.__hc_instances.push(r); } catch (e) {}
              return r;
            },
          });
        } catch (e) { real = v; }
      },
    });
  } catch (e) {}
})();
"""

DUMP = r"""
() => {
  const safe = (v, n) => { try { const s = JSON.stringify(v); return s ? s.slice(0, n) : s; } catch (e) { return 'ERR ' + e; } };
  const inst = (window.__hc_instances || [])
    .filter(Boolean)
    .map((i) => {
      const out = {};
      try {
        for (const k of Object.getOwnPropertyNames(i)) {
          const v = i[k];
          if (typeof v === 'function') continue;
          if (k === 'view' || k === 'canvas') continue;
          out[k] = safe(v, 300000);
        }
      } catch (e) {}
      return out;
    });
  return {
    log: window.__hc_log || [],
    msgs: window.__hc_msgs || [],
    setups: window.__hc_setups || [],
    images: window.__hc_images || [],
    draws: (window.__hc_draws || []).slice(0, 500),
    instances: inst,
  };
}
"""


async def main():
    out = Path("artifacts/collected/hooks")
    out.mkdir(parents=True, exist_ok=True)
    pw, browser = await launch_browser(headless=False)
    report = {}
    for name, key in CASES.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
        await ctx.add_init_script(INIT)
        page = await ctx.new_page()
        session = HCaptchaSession(page, d)

        async def save_payload(resp):
            try:
                if "/getcaptcha/" in resp.url:
                    body = await resp.body()
                    (d / "getcaptcha.bin").write_bytes(body)
                    (d / "getcaptcha_meta.json").write_text(
                        json.dumps({"url": resp.url, "ct": resp.headers.get("content-type"), "len": len(body)}),
                        encoding="utf8",
                    )
            except Exception:
                pass

        page.on("response", lambda r: asyncio.create_task(save_payload(r)))
        try:
            await session.goto_demo(f"https://accounts.hcaptcha.com/demo?sitekey={key}")
            await session.click_checkbox()
            appeared = await session.wait_for_challenge(timeout=15)
            await page.wait_for_timeout(2500)
            frame = await session.challenge_frame()
            dumped = {}
            if frame:
                dumped = await frame.evaluate(DUMP)
            (d / "dump.json").write_text(json.dumps(dumped, indent=2)[:6_000_000], encoding="utf8")
            report[name] = {
                "key": key,
                "appeared": appeared,
                "prompt": await session.dom_prompt() if appeared else "",
                "n_setups": len(dumped.get("setups", [])),
                "n_instances": len(dumped.get("instances", [])),
                "n_images": len(dumped.get("images", [])),
                "n_draws": len(dumped.get("draws", [])),
                "n_msgs": len(dumped.get("msgs", [])),
                "setup_head": (dumped.get("setups") or [{}])[0].get("data", "")[:500] if dumped.get("setups") else "",
            }
            await page.screenshot(path=str(d / "page.png"))
            print(name, json.dumps(report[name], ensure_ascii=False)[:1200])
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
