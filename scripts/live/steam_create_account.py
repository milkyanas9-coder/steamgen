"""Complete a verified Steam signup on the /join/completesignup page (one click).

The Steam client CEF window must already be showing the completesignup page
for the verified creationid.  This picks the first available account name
from ``--names``, generates (or uses) a password, clicks ``#createAccountButton``
exactly once, captures the ``/join/createaccount`` response, and writes
credentials under ``--run-dir``.

Usage:
  python scripts/live/steam_create_account.py --email grokaala@gmail.com \
      --run-dir artifacts/runs/account_grokaala_1 --names grokaala,grokaala1
"""
from __future__ import annotations

import argparse
import base64
import json
import secrets
import string
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from steamgen.cdp import CDP  # noqa: E402

CDP_URL = "http://127.0.0.1:8080"


def ev(bs: CDP, sid: str, expr: str):
    return bs.send(
        "Runtime.evaluate",
        {"expression": expr, "returnByValue": True, "awaitPromise": True},
        session_id=sid,
    ).get("result", {}).get("value")


def click(bs: CDP, sid: str, x: float, y: float) -> None:
    for t in ("mouseMoved", "mousePressed", "mouseReleased"):
        bs.send(
            "Input.dispatchMouseEvent",
            {"type": t, "x": x, "y": y, "button": "left", "clickCount": 1},
            session_id=sid,
        )
        time.sleep(0.05)


def gen_password(n: int = 20) -> str:
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*-_=+"
    while True:
        pw = "".join(secrets.choice(alphabet) for _ in range(n))
        if (any(c.islower() for c in pw) and any(c.isupper() for c in pw)
                and any(c.isdigit() for c in pw) and any(c in "!@#$%^&*-_=+" for c in pw)):
            return pw


def steamid_from_body(body: str) -> tuple[str, dict]:
    try:
        parsed = json.loads(body or "{}")
    except Exception:  # noqa: BLE001
        return "", {}
    steamid = str(parsed.get("steamid") or parsed.get("steamID") or "")
    if not steamid and parsed.get("refresh_token"):
        try:
            payload = parsed["refresh_token"].split(".")[1]
            payload += "=" * (-len(payload) % 4)
            steamid = str(json.loads(base64.urlsafe_b64decode(payload)).get("sub") or "")
        except Exception:  # noqa: BLE001
            pass
    return steamid, parsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--names", required=True, help="comma-separated account-name candidates")
    ap.add_argument("--password", default=None)
    ap.add_argument("--cdp-url", default=None,
                    help="browser CDP endpoint (default Steam CEF on 127.0.0.1:8080)")
    args = ap.parse_args(argv)
    cdp_url = (args.cdp_url or CDP_URL).rstrip("/")

    out = Path(args.run_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    password = args.password or gen_password()

    v = requests.get(f"{cdp_url}/json/version", timeout=10).json()
    bs = CDP(v["webSocketDebuggerUrl"])
    try:
        tg = next(
            (t for t in bs.send("Target.getTargets")["targetInfos"]
             if t.get("type") == "page" and "completesignup" in (t.get("url") or "")),
            None,
        )
        if not tg:
            print(json.dumps({"error": "completesignup target missing"}))
            return 2
        sid = bs.send("Target.attachToTarget",
                      {"targetId": tg["targetId"], "flatten": True})["sessionId"]
        bs.send("Runtime.enable", session_id=sid)
        bs.send("Page.enable", session_id=sid)

        # ---- account name -------------------------------------------------
        chosen = None
        last_state: dict = {}
        for name in names:
            ev(
                bs, sid,
                f"""(() => {{
                  window.g_bAccountNameAvailable = false;
                  const e=document.querySelector('#accountname');
                  const set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;
                  e.focus(); set.call(e,{json.dumps(name)});
                  e.dispatchEvent(new Event('input',{{bubbles:true}}));
                  e.dispatchEvent(new Event('change',{{bubbles:true}}));
                  CheckAccountNameAvailability();
                }})()""",
            )
            for _ in range(30):
                time.sleep(0.5)
                last_state = ev(
                    bs, sid,
                    """(() => ({
                      avail: window.g_bAccountNameAvailable === true,
                      val: (document.querySelector('#accountname')||{}).value || '',
                      text: ((document.querySelector('#accountname_availability')||{}).innerText || '').trim(),
                      sug: [1,2,3].map(i=>{const e=document.querySelector('#suggested_name_'+i);
                        return e?(e.getAttribute('value')||e.innerText||'').trim():'';}).filter(Boolean)
                    }))()""",
                ) or {}
                if last_state.get("avail"):
                    break
                if "not available" in (last_state.get("text") or "").lower():
                    break
            print(f"name {name!r}: {json.dumps(last_state, ensure_ascii=False)}", flush=True)
            if last_state.get("avail") and last_state.get("val") == name:
                chosen = name
                break
        if not chosen:
            print(json.dumps({"error": "no available account name", "tried": names}))
            return 3

        # ---- password -----------------------------------------------------
        ev(
            bs, sid,
            f"""(() => {{
              const p=document.querySelector('#password'), r=document.querySelector('#reenter_password');
              const set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;
              for (const e of [p,r]) {{
                e.focus(); set.call(e,{json.dumps(password)});
                for (const t of ['input','keyup','change','blur'])
                  e.dispatchEvent(new Event(t,{{bubbles:true}}));
              }}
              CheckPasswordStrength();
            }})()""",
        )
        pw: dict = {}
        for _ in range(30):
            time.sleep(0.5)
            pw = ev(
                bs, sid,
                """(() => ({
                  ok: window.g_bPasswordAvailable === true,
                  tag: ((document.querySelector('#password_tag')||{}).innerText || '').trim(),
                  match: ((document.querySelector('#reenter_tag')||{}).innerText || '').trim(),
                  len: ((document.querySelector('#password')||{}).value || '').length,
                  relen: ((document.querySelector('#reenter_password')||{}).value || '').length
                }))()""",
            ) or {}
            if pw.get("ok"):
                break
        print("password:", json.dumps(pw, ensure_ascii=False), flush=True)
        if not pw.get("ok"):
            print(json.dumps({"error": "password not accepted", "state": pw}))
            return 4

        form = ev(
            bs, sid,
            """(() => ({
              name: (document.querySelector('#accountname')||{}).value,
              len: ((document.querySelector('#password')||{}).value || '').length,
              relen: ((document.querySelector('#reenter_password')||{}).value || '').length,
              email: ((document.querySelector('#email')||{}).value) || ''
            }))()""",
        )
        print("form:", json.dumps(form, ensure_ascii=False), flush=True)
        if form.get("name") != chosen or form.get("len") != len(password):
            print(json.dumps({"error": "form mismatch before click", "form": form}))
            return 5

        # ---- click once ---------------------------------------------------
        bs.send("Network.enable", {}, session_id=sid)
        btn = ev(
            bs, sid,
            """(() => {const e=document.querySelector('#createAccountButton');
              if(!e) return null;
              const b=e.getBoundingClientRect();
              return {x:b.x,y:b.y,w:b.width,h:b.height,txt:(e.innerText||'').trim(),disabled:!!e.disabled};})()""",
        )
        print("click:", json.dumps(btn, ensure_ascii=False), flush=True)
        if not btn or btn.get("disabled"):
            print(json.dumps({"error": "create button missing/disabled", "btn": btn}))
            return 6
        click(bs, sid, btn["x"] + btn["w"] / 2, btn["y"] + btn["h"] / 2)
        clicked_at = time.time()
        js_fallback = False

        body = None
        status = None
        request_id = None
        deadline = time.time() + 45
        while time.time() < deadline:
            if (not request_id and not js_fallback
                    and time.time() - clicked_at > 8.0):
                # Hidden/occluded CEF windows drop synthesized mouse input but
                # still run the page's own submit handler.
                try:
                    ev(bs, sid, "document.querySelector('#createAccountButton').click(); 1")
                except Exception:  # noqa: BLE001
                    pass
                js_fallback = True
                print("mouse click not seen; used DOM click fallback", flush=True)
            for e in list(bs.events):
                if e.get("method") == "Network.responseReceived":
                    resp = e.get("params", {}).get("response", {})
                    if "/join/createaccount" in (resp.get("url") or ""):
                        request_id = e["params"].get("requestId")
                        status = resp.get("status")
            if request_id:
                try:
                    got = bs.send("Network.getResponseBody",
                                  {"requestId": request_id}, session_id=sid, timeout=5.0)
                    if got and "body" in got:
                        body = got["body"]
                        break
                except Exception:  # noqa: BLE001
                    pass
            try:
                ev(bs, sid, "1")
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.25)

        time.sleep(2.5)
        page_state = ev(
            bs, sid,
            """(() => ({
              url: location.href,
              title: document.title,
              text: (document.body.innerText || '').replace(/\\s+/g,' ').slice(0, 500),
              err: ((document.querySelector('#error_display')||{}).innerText || ''),
              dialog: [...document.querySelectorAll('[role=dialog],.newmodal,.dialog')]
                .map(e=>(e.innerText||'').replace(/\\s+/g,' ').slice(0,300)).filter(Boolean)
            }))()""",
        ) or {}

        steamid, parsed = steamid_from_body(body or "")
        parsed_scrubbed = {k: v for k, v in parsed.items() if k != "refresh_token"}
        result = {
            "status": status,
            "body": json.dumps(parsed_scrubbed),
            "page": page_state,
            "account": chosen,
            "steamid": steamid,
            "email": args.email,
        }
        (out / "account_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
        )

        try:
            shot = bs.send("Page.captureScreenshot", {"format": "png"}, session_id=sid, timeout=8.0)
            (out / "account_created.png").write_bytes(base64.b64decode(shot["data"]))
        except Exception as exc:  # noqa: BLE001
            print("screenshot failed:", exc)

        page_text = (page_state.get("text") or "")
        ok = bool(parsed_scrubbed.get("bSuccess")) or "New Account Created Successfully" in page_text
        if ok:
            creds = {
                "email": args.email,
                "account_name": chosen,
                "password": password,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "steamid": steamid,
                "account_created": True,
                "note": "created by steamgen live run; change password after first login",
            }
            (out / "account_credentials.json").write_text(
                json.dumps(creds, indent=2), encoding="utf8"
            )
            print("ACCOUNT CREATED", json.dumps({**creds, "password": "***"}))
            return 0
        print("ACCOUNT NOT CONFIRMED", json.dumps(result, ensure_ascii=False)[:800])
        return 7
    finally:
        bs.close()


if __name__ == "__main__":
    raise SystemExit(main())
