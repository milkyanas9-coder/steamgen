"""One-shot Steam account using SmailPro temporary Gmail, fully isolated.

Default (no key, no visible windows):
  * SmailPro: fresh Edge/Chrome profile on a private hidden Windows desktop
    opens https://smailpro.com/temporary-email and auto-creates a pooled Gmail
    address in a few seconds (no taskbar entry, no focus change).
  * Steam join: a second isolated hidden-desktop Edge profile opens
    store.steampowered.com/join, hCaptcha is solved through CDP, the form is
    submitted once.
  * The verification mail is polled through the SmailPro page, the link and
    completesignup are opened in the isolated browser, the account is created
    and credentials are saved.

Nothing is drawn on the user's desktop and the user's foreground window never
changes.  With ``--api`` the Sonjj API is used for the mailbox instead of the
web profile (needs ``SONJJ_API_KEY``).  Usage:

  python scripts/live/account_via_smailpro.py --label smailpro_1 \
      --names grokaala_test,grokaala_test2
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "live"))
from steamgen import netproxy  # noqa: E402
from steamgen.cdp import CDP  # noqa: E402
from steamgen.jsonstore import update_json_list  # noqa: E402
from steamgen.mail import smailpro as sp  # noqa: E402
from steamgen.netports import free_port, release_port  # noqa: E402
from steamgen.steam import http_signup  # noqa: E402
from steamgen.mail.smailpro_web import (  # noqa: E402
    LEDGER as SMAILPRO_WEB_LEDGER,
    SmailProWebError,
    SmailProWebInbox,
)
from steamgen.win_desktop import (  # noqa: E402
    HiddenDesktopError,
    find_edge,
    launch_on_hidden_desktop,
)

JOIN_URL = "https://store.steampowered.com/join/?l=english"
LEDGER = ROOT / "artifacts" / "emails" / "smailpro_accounts.json"
EXIT_IP_REFUSED = 11
JOIN_CHALLENGE_EGRESS = 12


def _is_captcha_egress_error(exc: object) -> bool:
    """True when SmailPro's Turnstile refuses/times out for this egress IP.

    On flagged proxy exits the Turnstile either reports an explicit error
    (``Error: CAPTCHA failed/timeout``) or silently keeps spinning, so no
    address is ever auto-created.  Both outcomes should rotate the proxy.
    """
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "captcha failed",
            "captcha error",
            "captcha timeout",
            "no smailpro address",
        )
    )


def _fresh_json(path: Path, attempt_started: float) -> dict | None:
    """Read a per-attempt JSON file only when written by this attempt."""
    try:
        if path.stat().st_mtime < attempt_started - 1.0:
            return None
        data = json.loads(path.read_text(encoding="utf8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _submit_is_ip_error(jf, attempt_started: float) -> bool:
    out = jf.current_out()
    verdict = _fresh_json(out / "submit_verdict.json", attempt_started)
    if netproxy.is_ip_error_verdict(verdict):
        return True
    result = _fresh_json(out / "submit_result.json", attempt_started)
    return netproxy.is_ip_error_verdict(result)


def _free_port() -> int:
    return free_port()


class _RedactingStream:
    """Keep proxy credentials out of public logs even in tracebacks."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        return self._stream.write(netproxy.redact(text))

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _install_redacting_streams() -> None:
    # Always wrap: the proxy may be rotated mid-run to a URL whose secret was
    # not in the environment when the process started.
    if not isinstance(sys.stdout, _RedactingStream):
        sys.stdout = _RedactingStream(sys.stdout)
    if not isinstance(sys.stderr, _RedactingStream):
        sys.stderr = _RedactingStream(sys.stderr)


class IsolatedBrowser:
    """A fresh Edge profile on a private hidden Windows desktop."""

    def __init__(self, url: str, label: str = "steam") -> None:
        self.url = url
        self.label = label
        self.port = _free_port()
        self.cdp_url = f"http://127.0.0.1:{self.port}"
        self.profile_dir = str(
            Path(tempfile.gettempdir()) / "steamgen-isolated" / f"{label}-{uuid.uuid4().hex[:10]}"
        )
        self._hidden = None

    def start(self, timeout: float = 40.0) -> dict:
        browser = find_edge()
        Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
        flags = [
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-features=Translate,CalculateNativeWinOcclusion",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-background-timer-throttling",
            "--window-size=1280,1000",
            "--window-position=0,0",
            *netproxy.browser_proxy_args(),
            "--new-window",
            self.url,
        ]
        try:
            self._hidden = launch_on_hidden_desktop(browser, flags)
        except HiddenDesktopError as exc:
            raise RuntimeError(f"isolated browser failed: {exc}") from None
        deadline = time.time() + timeout
        last: dict | None = None
        while time.time() < deadline:
            try:
                targets = requests.get(f"{self.cdp_url}/json/list", timeout=2).json()
            except Exception:  # noqa: BLE001
                targets = []
            for t in targets:
                if t.get("type") != "page":
                    continue
                u = t.get("url") or ""
                last = t
                if "store.steampowered.com" in u or "smailpro.com" in u:
                    return t
            time.sleep(0.3)
        raise RuntimeError(f"isolated browser page did not load ({last and last.get('url')})")

    def close(self) -> None:
        if self._hidden is not None:
            self._hidden.terminate()
            self._hidden = None
        shutil.rmtree(self.profile_dir, ignore_errors=True)
        release_port(self.port)

    def __enter__(self) -> "IsolatedBrowser":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _ev(bs: CDP, sid: str, expr: str):
    return bs.send(
        "Runtime.evaluate",
        {"expression": expr, "returnByValue": True, "awaitPromise": True},
        session_id=sid,
    ).get("result", {}).get("value")


def _steam_target(bs: CDP) -> dict | None:
    for t in bs.send("Target.getTargets")["targetInfos"]:
        u = t.get("url") or ""
        if t.get("type") == "page" and u.startswith("https://store.steampowered.com/"):
            return t
    return None


def _attach(bs: CDP, target_id: str) -> str:
    sid = bs.send("Target.attachToTarget",
                  {"targetId": target_id, "flatten": True})["sessionId"]
    bs.send("Page.enable", session_id=sid)
    bs.send("Runtime.enable", session_id=sid)
    return sid


def _navigate(bs: CDP, sid: str, url: str) -> None:
    bs.send("Page.navigate", {"url": url}, session_id=sid)


def _wait_selector(bs: CDP, sid: str, sel: str, timeout: float = 45.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if _ev(bs, sid, f"!!document.querySelector({json.dumps(sel)})"):
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
    return False


def _ensure_join_page(cdp_url: str) -> bool:
    """Make sure the isolated browser is on the join form before an attempt."""
    try:
        v = requests.get(f"{cdp_url}/json/version", timeout=10).json()
    except Exception as exc:  # noqa: BLE001
        print(f"isolated browser CDP unreachable: {exc}", flush=True)
        return False
    bs = CDP(v["webSocketDebuggerUrl"])
    try:
        tg = _steam_target(bs)
        if not tg:
            print("Steam join target not found in isolated browser", flush=True)
            return False
        sid = _attach(bs, tg["targetId"])
        if not (tg.get("url") or "").startswith("https://store.steampowered.com/join"):
            print(f"navigating isolated browser back to join (was {tg.get('url','')[:70]})",
                  flush=True)
            _navigate(bs, sid, JOIN_URL)
            _wait_selector(bs, sid, "#email", 45.0)
        return True
    finally:
        bs.close()


def _open_completesignup(link: str, email: str, cdp_url: str) -> bool:
    q = urllib.parse.parse_qs(urllib.parse.urlparse(link).query)
    creationid = (q.get("creationid") or [""])[0]
    if not creationid:
        print("verification link has no creationid", flush=True)
        return False
    v = requests.get(f"{cdp_url}/json/version", timeout=10).json()
    bs = CDP(v["webSocketDebuggerUrl"])
    try:
        tg = _steam_target(bs)
        if not tg:
            print("Steam target not found in isolated browser", flush=True)
            return False
        sid = _attach(bs, tg["targetId"])
        _navigate(bs, sid, link)
        time.sleep(4.0)
        print("verification page:", _ev(bs, sid, "document.title"), flush=True)
        url = (f"https://store.steampowered.com/join/completesignup"
               f"?l=english&creationid={urllib.parse.quote(creationid)}")
        _navigate(bs, sid, url)
        ok = _wait_selector(bs, sid, "#accountname", 45.0)
        if ok:
            print("completesignup ready:", _ev(bs, sid, "location.href"), flush=True)
        else:
            print("completesignup form did not load", flush=True)
        return ok
    finally:
        bs.close()


def _ledger_add(row: dict) -> None:
    update_json_list(LEDGER, lambda rows: [*rows, row])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="run dir name under artifacts/runs/")
    ap.add_argument("--names", required=True, help="comma-separated account-name candidates")
    ap.add_argument("--api", action="store_true",
                    help="use the Sonjj API with an API key instead of a fresh web profile")
    ap.add_argument("--provider", default="gmail", choices=["gmail", "outlook"])
    ap.add_argument("--kind", default="alias", choices=["alias", "real"])
    ap.add_argument("--email", default=None,
                    help="reuse an existing SmailPro address (with --api or --profile-dir)")
    ap.add_argument("--resume-email", default=None,
                    help="skip the join submission: restore this address from the "
                         "smailpro web ledger and finish verification/account creation")
    ap.add_argument("--since", type=int, default=0, help="timestamp for --email reuse")
    ap.add_argument("--profile-dir", default=None,
                    help="reuse a persisted browser profile for the web flow")
    ap.add_argument("--keep-browser", action="store_true",
                    help="leave isolated browsers open after the run")
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for mail")
    ap.add_argument("--poll", type=float, default=5.0, help="seconds between inbox polls")
    ap.add_argument("--attempts", type=int, default=3,
                    help="max join attempts on non-submitting challenge failures")
    ap.add_argument(
        "--proxy-rotations",
        type=int,
        default=2,
        help="max automatic proxy switches when Steam refuses the egress IP "
             "(success:105); each switch restarts the flow with a fresh proxy",
    )
    ap.add_argument("--key-file", default=None)
    ap.add_argument(
        "--hybrid",
        action="store_true",
        help="use hidden browsers only for SmailPro/address and Steam hCaptcha; "
             "submit the join form, verify e-mail, check names and create the "
             "account over plain HTTP with the browser's cookies + token",
    )
    args = ap.parse_args(argv)
    _install_redacting_streams()
    try:
        netproxy.proxy_url()
    except ValueError as exc:
        print(f"proxy config error: {exc}", file=sys.stderr)
        return 2

    rotations = 0
    limit = max(0, args.proxy_rotations)
    while True:
        rc = _run_once(args)
        if rc != EXIT_IP_REFUSED:
            return rc
        if rotations >= limit:
            print(
                "The current egress IP was refused (Steam/hCaptcha) and the "
                f"proxy rotation limit was reached ({limit})",
                file=sys.stderr,
            )
            return 10
        rotations += 1
        print(
            "The current egress IP was refused (Steam/hCaptcha); switching "
            f"proxy ({rotations}/{limit})",
            flush=True,
        )
        try:
            netproxy.rotate_proxy(reason="steam_ip_refusal")
        except Exception as exc:  # noqa: BLE001 - report without leaking secrets
            print(f"proxy switch failed: {netproxy.redact(exc)}", file=sys.stderr)
            return 10
        print("proxy switched; restarting account flow", flush=True)


def _run_once(args: argparse.Namespace) -> int:
    inbox: SmailProWebInbox | None = None
    key: str | None = None
    resume = bool(args.resume_email)
    if resume:
        if args.api:
            print("--resume-email cannot be combined with --api", file=sys.stderr)
            return 2
        try:
            rows = json.loads(SMAILPRO_WEB_LEDGER.read_text(encoding="utf8"))
        except Exception as exc:  # noqa: BLE001
            print(f"smailpro web ledger unreadable: {exc}", file=sys.stderr)
            return 2
        row = next(
            (r for r in rows if isinstance(r, dict)
             and str(r.get("email", "")).lower() == args.resume_email.strip().lower()),
            None,
        )
        if not row or not row.get("key"):
            print(f"no saved smailpro mailbox for {args.resume_email}", file=sys.stderr)
            return 2
        inbox = SmailProWebInbox(
            address=row["email"],
            timestamp=int(row.get("timestamp") or 0),
            key=str(row["key"]),
            log=lambda m: print(m, flush=True),
        )
        try:
            created = inbox.start(wait_address=60.0)
        except SmailProWebError as exc:
            print(f"smailpro web failed: {exc}", file=sys.stderr)
            inbox.close()
            if _is_captcha_egress_error(exc):
                return EXIT_IP_REFUSED
            return 3
        email = created["email"]
        since = int(created.get("timestamp") or time.time())
        print(f"smailpro resume email: {email} (since={since})", flush=True)
        mail_source = "smailpro_web_resume"
    elif args.api:
        if args.key_file:
            key = Path(args.key_file).read_text(encoding="utf-8").strip()
        try:
            sp.config(key)
        except sp.SmailProError as exc:
            print(f"smailpro: {exc}", file=sys.stderr)
            return 2
        if args.email:
            email, since = args.email.strip(), int(args.since or time.time())
        else:
            try:
                created = sp.create_email(args.provider, kind=args.kind, key=key)
            except sp.SmailProError as exc:
                print(f"smailpro create failed: {exc}", file=sys.stderr)
                return 3
            email = created["email"]
            since = int(created.get("timestamp") or time.time())
            print(f"smailpro api email: {email} (provider={args.provider} kind={args.kind} since={since})",
                  flush=True)
        mail_source = "sonjj_api"
    else:
        inbox = SmailProWebInbox(
            profile_dir=args.profile_dir,
            keep_browser=args.keep_browser,
            log=lambda m: print(m, flush=True),
        )
        if args.email:
            inbox.requested_address = args.email.strip()
        try:
            created = inbox.start(wait_address=60.0)
        except SmailProWebError as exc:
            print(f"smailpro web failed: {exc}", file=sys.stderr)
            inbox.close()
            if _is_captcha_egress_error(exc):
                return EXIT_IP_REFUSED
            return 3
        email = created["email"]
        since = int(created.get("timestamp") or time.time())
        args.provider = created.get("provider") or args.provider
        args.kind = created.get("kind") or args.kind
        print(f"smailpro web email: {email} (since={since})", flush=True)
        mail_source = "smailpro_web"

    isolated: IsolatedBrowser | None = None
    try:
        cdp_url: str | None = None
        if not (args.hybrid and resume):
            try:
                isolated = IsolatedBrowser(JOIN_URL, label="steam")
                isolated.start(timeout=45.0)
            except (RuntimeError, HiddenDesktopError) as exc:
                print(f"isolated steam browser failed: {exc}", file=sys.stderr)
                return 4
            cdp_url = isolated.cdp_url
            print(f"isolated Steam browser: {cdp_url}", flush=True)
        else:
            print("hybrid resume: skipping isolated browser", flush=True)

        import steamgen.steam.join_flow as jf  # noqa: E402
        import steam_create_account as sca  # noqa: E402

        accepted = resume
        accepted_rc = None
        stalled_challenges = 0
        for attempt in range(1, (1 if resume else max(1, args.attempts)) + 1):
            if resume:
                print("resume mode: skipping join submission", flush=True)
                break
            if not cdp_url or not _ensure_join_page(cdp_url):
                return 4
            print(f"join attempt {attempt}/{args.attempts}", flush=True)
            attempt_started = time.time()
            join_args = [
                "--email", email, "--allow-drag", "--submit",
                "--cdp-url", cdp_url,
            ]
            if args.hybrid:
                join_args.append("--http-submit")
            rc = jf.main(join_args)
            print(f"join rc={rc}", flush=True)
            if rc != 3:
                stalled_challenges = 0
            else:
                stalled_challenges += 1
                if stalled_challenges >= 2:
                    print(
                        "hCaptcha did not open a challenge twice for this "
                        "egress IP; proxy switch needed",
                        flush=True,
                    )
                    return EXIT_IP_REFUSED
            if rc == 0:
                # rc 0 with --submit is ambiguous only when the jigsaw path ends
                # without a token; require a verdict file written by this attempt.
                # Use this run's isolated probe directory (legacy path for direct
                # single runs) so parallel runs never read another account's verdict.
                v = _fresh_json(jf.current_out() / "submit_verdict.json", attempt_started)
                accepted_rc = v.get("success") if v else None
                if accepted_rc == 1:
                    accepted = True
                    break
                print("join returned 0 without an accepted submit; retrying", flush=True)
                continue
            if rc == 10:
                if _submit_is_ip_error(jf, attempt_started):
                    print("submit refused for the current egress IP; proxy switch needed",
                          flush=True)
                    return EXIT_IP_REFUSED
                verdict = _fresh_json(
                    jf.current_out() / "submit_verdict.json", attempt_started
                )
                if verdict and verdict.get("success") == 101:
                    # hCaptcha issued a token, but Steam's server-side check
                    # rejected it ("CAPTCHA appears to be invalid").  On free
                    # shared exits this tracks an exit-IP mismatch/flag, so
                    # switch proxy instead of burning attempts on the same IP.
                    print(
                        "Steam rejected the CAPTCHA token (success=101) for "
                        "this egress IP; proxy switch needed",
                        flush=True,
                    )
                    return EXIT_IP_REFUSED
                print("submit was not accepted (see submit_verdict.json hint); stopping",
                      flush=True)
                return 10
            if rc == JOIN_CHALLENGE_EGRESS:
                print(
                    "hCaptcha errored/blanked the challenge for the current "
                    "egress IP; proxy switch needed",
                    flush=True,
                )
                return EXIT_IP_REFUSED
            if rc == 8:
                print("stale token; stopping", flush=True)
                return 8
            # challenge unsupported / solve failed: nothing was submitted, retry
        if not accepted:
            print("no accepted submission after retries", flush=True)
            return 5

        steam_session = jf.current_http_session() if args.hybrid else None
        if args.hybrid and isolated is not None and not args.keep_browser:
            # The browser's job (hCaptcha token + cookies) is done; close it
            # before the e-mail wait so verification/creation use only HTTP.
            isolated.close()
            isolated = None
            print("steam browser closed after accepted submit", flush=True)

        try:
            if inbox is not None:
                link, seen = inbox.wait_for_steam_link(
                    timeout=args.timeout, poll=args.poll,
                    use_http_poll=args.hybrid,
                )
            else:
                link, seen = sp.wait_for_steam_link(
                    email, since=since, timeout=args.timeout,
                    provider=args.provider, key=key,
                )
        except sp.SmailProError as exc:
            print(f"smailpro poll failed: {exc}", file=sys.stderr)
            return 6
        except SmailProWebError as exc:
            print(f"smailpro web poll failed: {exc}", file=sys.stderr)
            return 6
        safe_seen = [
            {**row, "link": bool(row.get("link"))}
            for row in seen
            if isinstance(row, dict)
        ]
        print(f"mail seen={json.dumps(safe_seen, ensure_ascii=False)[:400]}", flush=True)
        if not link:
            print(f"no Steam verification mail within {args.timeout:.0f}s", flush=True)
            return 7
        print("verification link received", flush=True)

        run_dir = f"artifacts/runs/{args.label}"
        if args.hybrid:
            if steam_session is None:
                print("hybrid: no join HTTP session; loading fresh Steam cookies", flush=True)
                try:
                    steam_session = http_signup.fresh_session()
                except Exception as exc:  # noqa: BLE001
                    print(f"hybrid: fresh Steam session failed: {exc}", file=sys.stderr)
                    return 8
            rc = http_signup.complete_signup_http(
                steam_session,
                link=link,
                email=email,
                names=[n.strip() for n in args.names.split(",") if n.strip()],
                run_dir=run_dir,
                root=ROOT,
                log=lambda m: print(m, flush=True),
            )
        else:
            if not cdp_url or not _open_completesignup(link, email, cdp_url):
                return 8
            rc = sca.main([
                "--email", email, "--run-dir", run_dir, "--names", args.names,
                "--cdp-url", cdp_url,
            ])
        if rc == 0:
            creds_path = ROOT / run_dir / "account_credentials.json"
            try:
                creds = json.loads(creds_path.read_text(encoding="utf8"))
            except Exception:  # noqa: BLE001
                creds = {}
            _ledger_add(
                {
                    "email": email,
                    "provider": args.provider,
                    "kind": args.kind,
                    "mail_source": mail_source,
                    "account_name": creds.get("account_name"),
                    "steamid": creds.get("steamid"),
                    "run_dir": run_dir,
                    "created_at": creds.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "temporary_mail": True,
                    "note": "SmailPro pool address; not recoverable after rotation",
                }
            )
            try:
                from steamgen.accounts.linking import link_run_into_vault  # noqa: E402
                linked = link_run_into_vault(
                    run_dir, root=ROOT, mail_source=mail_source
                )
                if linked:
                    print(
                        f"account center: {linked['account_name']} linked "
                        f"(email authenticator={'yes' if linked.get('has_mailbox') else 'no'}, "
                        f"TOTP={'yes' if linked.get('has_totp') else 'no'})",
                        flush=True,
                    )
                else:
                    print("account center: credentials not found for linking", flush=True)
            except Exception as exc:  # noqa: BLE001 - never fail signup over the vault
                print(f"account center link failed: {exc}", flush=True)
            print(f"account created: {creds.get('account_name')} ({creds.get('steamid')})")
            print(f"credentials: {run_dir}/account_credentials.json")
            return 0
        print(f"account creation failed rc={rc}", flush=True)
        return rc
    finally:
        if isolated is not None:
            isolated.close()
        if inbox is not None:
            inbox.close()


if __name__ == "__main__":
    raise SystemExit(main())
