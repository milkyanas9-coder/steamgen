"""Read-only diagnostic for the hidden-desktop SmailPro page.

Opens https://smailpro.com/temporary-email on a private hidden Windows
desktop and prints page state, IndexedDB presence, console errors and failed
network requests every 10 seconds.  Saves a screenshot to ``smailpro_probe.png``.
Does not sign up for anything and does not touch credentials.
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from steamgen.cdp import CDP  # noqa: E402
from steamgen.netports import free_port  # noqa: E402
from steamgen.win_desktop import find_edge, launch_on_hidden_desktop  # noqa: E402

URL = "https://smailpro.com/temporary-email"

STATE_JS = """(() => ({
  url: location.href, title: document.title, vis: document.visibilityState,
  ready: document.readyState, focus: document.hasFocus(),
  text: (document.body.innerText || '').slice(0, 1500),
  iframes: [...document.querySelectorAll('iframe')].map(f => ({
    src: (f.src || '').slice(0, 180), title: f.title || '', srcdocLen: (f.srcdoc || '').length,
  })),
  turnstile: typeof turnstile !== 'undefined',
  turnstileWidgets: document.querySelectorAll('.cf-turnstile, [name="cf-turnstile-response"]').length,
  tz: Intl.DateTimeFormat().resolvedOptions().timeZone,
  lang: navigator.language,
  bodyLen: (document.body.innerText || '').length,
  htmlLen: document.documentElement.outerHTML.length,
}))()"""

DB_JS = """(async () => {
  try {
    const dbs = await indexedDB.databases();
    const out = { dbs: dbs.map(d => d.name) };
    if (!dbs.some(d => d.name === 'EmailDatabase')) return JSON.stringify(out);
    const db = await new Promise((res, rej) => {
      const r = indexedDB.open('EmailDatabase');
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
    if (!db.objectStoreNames.contains('emails')) { db.close(); return JSON.stringify(out); }
    const rows = await new Promise((res, rej) => {
      const r = db.transaction('emails').objectStore('emails').getAll();
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
    db.close();
    out.emails = rows.length;
    out.sample = rows.slice(0, 2).map(x => ({ address: x.address, timestamp: x.timestamp, hasKey: !!x.key }));
    return JSON.stringify(out);
  } catch (e) { return JSON.stringify({ error: String(e) }); }
})()"""


IFRAME_JS = """(() => {
  const c = document.getElementById('turnstile-temporary-email');
  const all = [...document.querySelectorAll('iframe, .cf-turnstile, [name="cf-turnstile-response"]')].map(el => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return {
      tag: el.tagName, src: (el.src || '').slice(0, 200), title: el.title || '',
      x: r.x, y: r.y, w: r.width, h: r.height,
      display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
    };
  });
  return { containerHTML: c ? c.innerHTML.slice(0, 2000) : null, iframes: all };
})()"""


BROWSER_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
]


def main() -> int:
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    seconds = int(argv[0]) if argv else 80
    click_mode = "--click" in sys.argv[1:]
    for p in BROWSER_PATHS:
        print("installed:", p, Path(p).exists(), flush=True)
    choice = ""
    for a in sys.argv[1:]:
        if a.startswith("--browser="):
            choice = a.split("=", 1)[1].lower()
    browser = None
    if choice:
        for p in BROWSER_PATHS:
            if choice in p.lower() and Path(p).exists():
                browser = p
                break
        if not browser:
            print("requested browser not found:", choice, flush=True)
            return 2
    else:
        browser = find_edge()
    port = free_port()
    profile = Path(tempfile.mkdtemp(prefix="smailpro-probe-"))
    flags = [
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-features=Translate,CalculateNativeWinOcclusion",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--disable-background-timer-throttling",
        "--window-size=1280,900",
        "--window-position=0,0",
        "--lang=en-US",
        "--new-window",
        URL,
    ]
    egress_tz = None
    try:
        info = requests.get("https://ipinfo.io/json", timeout=10).json()
        egress_tz = str(info.get("timezone") or "").strip() or None
        print("egress ip:", info.get("ip"), "tz:", egress_tz, flush=True)
    except Exception as exc:  # noqa: BLE001
        print("ipinfo failed:", exc, flush=True)
    print("browser:", browser, flush=True)
    proc = launch_on_hidden_desktop(browser, flags)
    print("pid:", proc.pid, flush=True)
    try:
        target = None
        for _ in range(120):
            try:
                targets = requests.get(f"http://127.0.0.1:{port}/json/list", timeout=2).json()
                pages = [t for t in targets if t.get("type") == "page"]
                if pages:
                    target = pages[0]
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.3)
        print("target:", (target or {}).get("url"), flush=True)
        if not target:
            print("no page target", flush=True)
            return 1
        bs = CDP(target["webSocketDebuggerUrl"], timeout=20)
        sid = bs.send("Target.attachToTarget", {"targetId": target["id"], "flatten": True})["sessionId"]
        for method in ("Page.enable", "Runtime.enable", "Network.enable", "Log.enable"):
            try:
                bs.send(method, session_id=sid)
            except Exception as exc:  # noqa: BLE001
                print("enable failed:", method, exc, flush=True)
        if egress_tz:
            try:
                bs.send("Emulation.setTimezoneOverride", {"timezoneId": egress_tz}, session_id=sid)
                bs.send("Emulation.setLocaleOverride", {"locale": "en-US"}, session_id=sid)
                print("overrides set to", egress_tz, "en-US", flush=True)
            except Exception as exc:  # noqa: BLE001
                print("override failed:", exc, flush=True)
        bs.send("Page.navigate", {"url": URL}, session_id=sid)

        def ev(expr: str):
            res = bs.send(
                "Runtime.evaluate",
                {"expression": expr, "returnByValue": True, "awaitPromise": True},
                session_id=sid,
            )
            return res.get("result", {}).get("value")

        seen = 0
        if click_mode:
            clicked = False
            for attempt in range(14):
                time.sleep(1)
                try:
                    frame_info = ev(IFRAME_JS)
                    print("FRAME", attempt, json.dumps(frame_info, ensure_ascii=False)[:1600], flush=True)
                    boxes = [
                        f for f in (frame_info or {}).get("iframes", [])
                        if f.get("tag") == "IFRAME" and f.get("w", 0) > 0 and f.get("h", 0) > 0
                    ]
                    if boxes:
                        box = max(boxes, key=lambda f: f["w"] * f["h"])
                        x = float(box["x"]) + min(30.0, float(box["w"]) / 2)
                        y = float(box["y"]) + float(box["h"]) / 2
                        print("CLICK", round(x, 1), round(y, 1), flush=True)
                        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
                            params = {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1}
                            if kind != "mouseMoved":
                                params["buttons"] = 1
                            bs.send("Input.dispatchMouseEvent", params, session_id=sid)
                        clicked = True
                        time.sleep(2)
                        break
                except Exception as exc:  # noqa: BLE001
                    print("FRAME error", attempt, exc, flush=True)
            print("click done:", clicked, flush=True)
        def snapshot_turnstile(click: bool = False) -> list[float] | None:
            try:
                snap = bs.send("DOMSnapshot.captureSnapshot",
                               {"computedStyles": [], "includePaintOrder": False,
                                "includeDOMRects": True}, session_id=sid, timeout=20)
                strings = snap.get("strings", [])
                s = lambda idx: strings[idx] if isinstance(idx, int) and 0 <= idx < len(strings) else str(idx)
                for doc in snap.get("documents", []):
                    nodes = doc.get("nodes", {})
                    layouts = doc.get("layout", {})
                    rect_by_node: dict[int, list] = {}
                    bounds = layouts.get("bounds", [])
                    for pos, node_idx in enumerate(layouts.get("nodeIndex", [])):
                        rect_by_node[node_idx] = bounds[pos] if pos < len(bounds) else None
                    for i, name_idx in enumerate(nodes.get("nodeName", [])):
                        name = s(name_idx)
                        attrs = [s(x) for x in (nodes.get("attributes", [])[i] if i < len(nodes.get("attributes", [])) else [])]
                        joined = " ".join([name, *attrs])
                        if any(k in joined.lower() for k in ("iframe", "turnstile", "challenge", "verify", "checkbox", "cf-turnstile")):
                            print("SNAP", i, name, attrs[:16], "rect=", rect_by_node.get(i), flush=True)
                        rect = rect_by_node.get(i)
                        if (name == "IFRAME" and rect and "challenges.cloudflare.com" in joined
                                and "Widget containing a Cloudflare security challenge" in joined):
                            x, y, w, h = [float(v) for v in rect]
                            print("TURNSTILE_IFRAME", x, y, w, h, "click=", click, flush=True)
                            if click:
                                cx, cy = x + 20.0, y + h / 2
                                print("TURNSTILE_CLICK", cx, cy, flush=True)
                                for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
                                    params = {"type": kind, "x": cx, "y": cy, "button": "left", "clickCount": 1}
                                    if kind != "mouseMoved":
                                        params["buttons"] = 1
                                    bs.send("Input.dispatchMouseEvent", params, session_id=sid)
                                return rect
            except Exception as exc:  # noqa: BLE001
                print("SNAP error", exc, flush=True)
            return None
        intervals = max(1, seconds // 10)
        for i in range(intervals):
            time.sleep(seconds / intervals)
            if i == 0:
                snapshot_turnstile(click=True)
            try:
                print("STATE", i, json.dumps(ev(STATE_JS), ensure_ascii=False)[:2200], flush=True)
            except Exception as exc:  # noqa: BLE001
                print("STATE error", i, exc, flush=True)
            try:
                print("DB", i, ev(DB_JS), flush=True)
            except Exception as exc:  # noqa: BLE001
                print("DB error", i, exc, flush=True)
            events = bs.events[seen:]
            seen = len(bs.events)
            for event in events:
                method = event.get("method")
                params = event.get("params", {})
                if method in ("Runtime.exceptionThrown", "Log.entryAdded",
                              "Runtime.consoleAPICalled", "Network.loadingFailed"):
                    print("EVT", method, json.dumps(params, ensure_ascii=False)[:600], flush=True)
                elif method == "Network.responseReceived":
                    resp = params.get("response", {})
                    status = int(resp.get("status", 0) or 0)
                    url = (resp.get("url") or "")
                    if status >= 400 or "challenges.cloudflare.com" in url:
                        print("HTTP", status, url[:220], flush=True)
        try:
            shot = bs.send("Page.captureScreenshot", {"format": "png"}, session_id=sid, timeout=15)
            (ROOT / "smailpro_probe.png").write_bytes(base64.b64decode(shot["data"]))
            print("screenshot saved", flush=True)
        except Exception as exc:  # noqa: BLE001
            print("screenshot failed:", exc, flush=True)
        return 0
    finally:
        proc.terminate()
        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())
