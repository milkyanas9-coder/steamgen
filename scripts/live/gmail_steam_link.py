"""Find the newest Steam email-verification link in Gmail (Brave CDP, READ-ONLY).

Drives the already-logged-in Gmail tab in Brave over CDP on port 9223: runs a
Gmail search, opens the newest Steam thread, and prints the verification link
found in the message body.  It never sends mail, clicks external links, or
touches the Steam page — the caller decides what to open.

Usage:  python scripts/live/gmail_steam_link.py [--query "from:steam newer_than:1d"]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from steamgen.cdp import CDP  # noqa: E402

GM_PORT = 9223
OUT = ROOT / "artifacts" / "runs" / "steam_client_probe" / "gmail_link.json"

ROWS_JS = r"""(() => {
  const R=e=>{const b=e.getBoundingClientRect();
    return {x:Math.round(b.x),y:Math.round(b.y),w:Math.round(b.width),h:Math.round(b.height)};};
  const rows=[...document.querySelectorAll('tr.zA')];
  const out=[];
  for (const e of rows) {
    const r=R(e);
    if (r.w < 40 || r.h < 10) continue;
    out.push({r, text:(e.innerText||'').replace(/\s+/g,' ').slice(0,220)});
  }
  return out.slice(0,15);
})()"""

THREAD_JS = r"""(() => {
  const bodies=[...document.querySelectorAll('.a3s')];
  const last=bodies[bodies.length-1];
  const links=last?[...last.querySelectorAll('a[href]')].map(a=>a.href)
      .filter(h=>/newaccountverification|AccountCreationEmailVerification/i.test(h)):[];
  return {
    subject: document.title,
    body: last ? (last.innerText||'').replace(/\s+/g,' ').slice(0,1200) : '',
    links: [...new Set(links)],
  };
})()"""


def ev(bs: CDP, sid: str, expr: str):
    res = bs.send(
        "Runtime.evaluate",
        {"expression": expr, "returnByValue": True, "awaitPromise": True},
        session_id=sid,
    )
    return res.get("result", {}).get("value")


def click(bs: CDP, sid: str, x: float, y: float) -> None:
    for typ in ("mouseMoved", "mousePressed", "mouseReleased"):
        bs.send(
            "Input.dispatchMouseEvent",
            {"type": typ, "x": x, "y": y, "button": "left", "clickCount": 1},
            session_id=sid,
        )
        time.sleep(0.06)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="from:steam newer_than:1d")
    ap.add_argument("--wait", type=float, default=0.0,
                    help="keep polling the inbox up to this many seconds for a row")
    args = ap.parse_args()
    query = requests.utils.quote(args.query, safe="")
    # Use the hash-style search Gmail accepts.
    hash_query = args.query.replace(" ", "+").replace(":", "%3A")

    v = requests.get(f"http://127.0.0.1:{GM_PORT}/json/version", timeout=10).json()
    bs = CDP(v["webSocketDebuggerUrl"])
    try:
        page = next(
            t for t in bs.send("Target.getTargets")["targetInfos"]
            if t.get("type") == "page" and "mail.google.com" in (t.get("url") or "")
        )
        sid = bs.send("Target.attachToTarget",
                      {"targetId": page["targetId"], "flatten": True})["sessionId"]
        bs.send("Runtime.enable", session_id=sid)

        # leave any open message and go to inbox first
        ev(bs, sid, "location.hash='#inbox'")
        time.sleep(2.0)

        found = None
        deadline = time.time() + max(args.wait, 1.0)
        attempt = 0
        while time.time() < deadline:
            attempt += 1
            ev(bs, sid, f"location.hash='#search/{hash_query}'")
            time.sleep(2.0)
            rows = ev(bs, sid, ROWS_JS) or []
            for r in rows:
                t = r["text"].lower()
                if "steam" in t and ("verification" in t or "new account" in t
                                     or "access" in t or "guard" in t):
                    found = r
                    break
            if found:
                break
            ev(bs, sid, "location.reload()")
            time.sleep(4.0)
        if not found:
            print(json.dumps({"error": "no steam row found", "rows_seen": len(rows or [])}))
            return 1

        print("OPEN ROW:", json.dumps(found, ensure_ascii=False)[:300])
        r = found["r"]
        click(bs, sid, r["x"] + min(260, r["w"] // 3), r["y"] + r["h"] / 2)
        time.sleep(2.5)

        val = {}
        for _ in range(30):
            val = ev(bs, sid, THREAD_JS) or {}
            links = val.get("links") or []
            if links:
                break
            # Some Gmail messages load body on demand; nudge with a click on the
            # message body area if a collapsed message is present.
            time.sleep(0.5)

        if not val.get("links"):
            # try expanding all messages (collapsed Gmail messages)
            ev(bs, sid, "document.querySelectorAll('.adn.ads').forEach(e=>e.click())")
            time.sleep(1.0)
            val = ev(bs, sid, THREAD_JS) or {}

        print(json.dumps(val, indent=1, ensure_ascii=False)[:3000])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(val, indent=2, ensure_ascii=False), encoding="utf8")
        return 0 if val.get("links") else 2
    finally:
        bs.close()


if __name__ == "__main__":
    raise SystemExit(main())
