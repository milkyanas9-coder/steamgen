"""HTTP helpers for the hybrid hidden-browser signup flow.

The hidden browser is only needed for the two JavaScript gates:

* SmailPro address creation / Turnstile, and
* Steam hCaptcha (the ``h-captcha-response`` token).

Once the browser has produced a fresh token, the browser's Steam cookies are
copied into a ``requests.Session`` and the remaining Steam steps are plain
HTTP:

1. ``POST /join/ajaxverifyemail`` with the solved hCaptcha token,
2. ``GET`` the verification link from the Steam e-mail,
3. ``GET /join/completesignup?creationid=...``,
4. ``POST /join/checkavail/`` for account-name availability,
5. ``POST /join/createaccount/`` to create the account.

This module has no CDP dependency, so everything here can be tested offline
with fake sessions/responses.  Password values are written only to the run's
credentials file and are never logged.
"""
from __future__ import annotations

import base64
import json
import re
import secrets
import string
import time
import urllib.parse
from html import unescape
from http.cookiejar import Cookie
from pathlib import Path
from typing import Any, Callable

import requests

from steamgen import netproxy

STORE = "https://store.steampowered.com"
JOIN_URL = STORE + "/join/?l=english"
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
)
HTML_ACCEPT = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
XHR_ACCEPT = "*/*"
_STEAM_COOKIE_SUFFIXES = ("steampowered.com", "steamcommunity.com", "steamgames.com")


def _is_steam_domain(domain: str) -> bool:
    dom = (domain or "").lstrip(".").lower()
    return any(dom == s or dom.endswith("." + s) for s in _STEAM_COOKIE_SUFFIXES)


def make_session(
    *, user_agent: str | None = None, languages: list[str] | None = None
) -> requests.Session:
    """Create a requests session with browser-like defaults.

    The isolated Steam browser does not use the shell's ``HTTP(S)_PROXY`` env
    vars.  Steam validates the hCaptcha token against the submitting client's
    IP, so the HTTP session must use the same egress as the browser.  When
    ``STEAMGEN_PROXY_URL`` is set, both sides use that explicit proxy; shell
    proxy variables are still ignored.
    """
    session = requests.Session()
    session.trust_env = False
    netproxy.apply_session_proxy(session)
    lang = ", ".join(languages or []) or "en-US,en;q=0.9"
    session.headers.update(
        {
            "User-Agent": user_agent or DEFAULT_UA,
            "Accept-Language": lang,
            "Accept": HTML_ACCEPT,
        }
    )
    return session


def add_cdp_cookies(session: requests.Session, cookies: list[dict]) -> int:
    """Copy Steam-domain cookies returned by CDP ``Storage.getCookies``."""
    added = 0
    for raw in cookies or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "")
        domain = str(raw.get("domain") or "")
        if not name or not _is_steam_domain(domain):
            continue
        expires_raw = raw.get("expires")
        try:
            expires_val = float(expires_raw) if expires_raw is not None else -1.0
        except (TypeError, ValueError):
            expires_val = -1.0
        has_expiry = expires_val > 0
        cookie = Cookie(
            version=0,
            name=name,
            value=str(raw.get("value") or ""),
            port=None,
            port_specified=False,
            domain=domain,
            domain_specified=True,
            domain_initial_dot=domain.startswith("."),
            path=str(raw.get("path") or "/"),
            path_specified=True,
            secure=bool(raw.get("secure")),
            expires=int(expires_val) if has_expiry else None,
            discard=not has_expiry,
            comment=None,
            comment_url=None,
            rest={"HttpOnly": None} if raw.get("httpOnly") else {},
            rfc2109=False,
        )
        session.cookies.set_cookie(cookie)
        added += 1
    return added


def session_from_browser_cookies(
    cookies: list[dict],
    *,
    user_agent: str | None = None,
    languages: list[str] | None = None,
) -> requests.Session:
    session = make_session(user_agent=user_agent, languages=languages)
    add_cdp_cookies(session, cookies)
    return session


def fresh_session(*, timeout: float = 30.0) -> requests.Session:
    """Session with a fresh Steam join page loaded to obtain its cookies."""
    session = make_session()
    resp = session.get(JOIN_URL, headers={"Accept": HTML_ACCEPT}, timeout=timeout)
    resp.raise_for_status()
    return session


def _xhr_headers(referer: str) -> dict[str, str]:
    # Same-origin browser XHR does not send Origin; keep only the headers the
    # join page's own AJAX calls send (Accept-Language comes from the session).
    return {
        "Accept": XHR_ACCEPT,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": referer,
    }


def submit_ajaxverifyemail(
    session: requests.Session,
    *,
    email: str,
    token: str,
    gid: str,
    init_id: str,
    guest: int | str = 0,
    timeout: float = 35.0,
) -> dict[str, Any]:
    """Submit the solved hCaptcha token to ``/join/ajaxverifyemail`` once."""
    data = {
        "email": email,
        "captchagid": gid,
        "captcha_text": token,
        "elang": "0",
        "init_id": init_id,
        "guest": str(guest),
    }
    try:
        resp = session.post(
            STORE + "/join/ajaxverifyemail",
            data=data,
            headers=_xhr_headers(JOIN_URL),
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {
            "mode": "http",
            "error": f"{type(exc).__name__}: {exc}",
            "status": None,
            "body": None,
        }
    return {
        "mode": "http",
        "status": resp.status_code,
        "body": resp.text,
        "url": resp.url,
    }


def creationid_from_link(link: str) -> str:
    """Extract the ``creationid`` query parameter from a verification link."""
    try:
        query = urllib.parse.urlparse(link or "").query
        values = urllib.parse.parse_qs(query).get("creationid") or [""]
        return str(values[0] or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def extract_input_value(html: str, elem_id: str) -> str | None:
    """Return the value of ``<input id=...>`` (or matching name), else None."""
    if not html:
        return None
    id_pat = re.compile(
        r'\b(?:id|name)\s*=\s*["\']' + re.escape(elem_id) + r'["\']', re.I
    )
    for tag in re.findall(r"<input\b[^>]*>", html, re.I):
        if not id_pat.search(tag):
            continue
        value = re.search(r'\bvalue\s*=\s*(["\'])(.*?)\1', tag, re.I | re.S)
        return unescape(value.group(2)) if value else ""
    return None


def check_account_name(
    session: requests.Session,
    *,
    creationid: str,
    name: str,
    count: int = 1,
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = (
        f"{STORE}/join/completesignup?l=english&creationid="
        f"{urllib.parse.quote(creationid)}"
    )
    resp = session.post(
        STORE + "/join/checkavail/",
        data={"accountname": name, "count": str(count), "creationid": creationid},
        headers=_xhr_headers(url),
        timeout=timeout,
    )
    try:
        parsed = resp.json()
    except ValueError:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    return {"status": resp.status_code, "json": parsed, "body": resp.text}


def create_account(
    session: requests.Session,
    *,
    creationid: str,
    name: str,
    password: str,
    lt: str = "0",
    embedded_appid: int | str = 0,
    guest: int | str = 0,
    count: int = 2,
    timeout: float = 45.0,
) -> dict[str, Any]:
    url = (
        f"{STORE}/join/completesignup?l=english&creationid="
        f"{urllib.parse.quote(creationid)}"
    )
    data = {
        "accountname": name,
        "password": password,
        "count": str(count),
        "lt": str(lt if lt is not None else "0"),
        "creation_sessionid": creationid,
        "embedded_appid": str(embedded_appid),
        "guest": str(guest),
    }
    resp = session.post(
        STORE + "/join/createaccount/",
        data=data,
        headers=_xhr_headers(url),
        timeout=timeout,
    )
    try:
        parsed = resp.json()
    except ValueError:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    return {"status": resp.status_code, "json": parsed, "body": resp.text}


def generate_password(n: int = 20) -> str:
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*-_=+"
    while True:
        pw = "".join(secrets.choice(alphabet) for _ in range(n))
        if (
            any(c.islower() for c in pw)
            and any(c.isupper() for c in pw)
            and any(c.isdigit() for c in pw)
            and any(c in "!@#$%^&*-_=+" for c in pw)
        ):
            return pw


def steamid_from_parsed(parsed: dict) -> str:
    steamid = str(parsed.get("steamid") or parsed.get("steamID") or "")
    if not steamid and parsed.get("refresh_token"):
        try:
            payload = str(parsed["refresh_token"]).split(".")[1]
            payload += "=" * (-len(payload) % 4)
            steamid = str(
                json.loads(base64.urlsafe_b64decode(payload)).get("sub") or ""
            )
        except Exception:  # noqa: BLE001
            pass
    return steamid


def complete_signup_http(
    session: requests.Session,
    *,
    link: str,
    email: str,
    names: list[str],
    run_dir: str | Path,
    root: str | Path | None = None,
    password: str | None = None,
    timeout: float = 35.0,
    log: Callable[[str], None] = print,
) -> int:
    """Verify the e-mail link, choose a name, and create the account over HTTP.

    Returns ``0`` when the account was created and credentials were written,
    otherwise a non-zero rc matching the browser flow conventions.
    """
    out = Path(run_dir)
    if not out.is_absolute() and root is not None:
        out = Path(root) / out
    out.mkdir(parents=True, exist_ok=True)

    creationid = creationid_from_link(link)
    if not creationid:
        log("verification link has no creationid")
        return 8

    # 1) Open the verification link from the e-mail (sets/refreshes cookies).
    try:
        vr = session.get(
            link,
            headers={"Accept": HTML_ACCEPT, "Referer": JOIN_URL},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        log(f"http verification failed: {type(exc).__name__}: {exc}")
        return 8
    try:
        _u = urllib.parse.urlsplit(vr.url)
        _safe_url = f"{_u.scheme}://{_u.netloc}{_u.path}"
    except Exception:  # noqa: BLE001
        _safe_url = "<redacted>"
    log(f"http verification: status={vr.status_code} url={_safe_url}")
    if vr.status_code >= 400:
        log("verification page rejected the link")
        return 8

    # 2) Load completesignup for the verified creationid.
    completesignup_url = (
        f"{STORE}/join/completesignup?l=english&creationid="
        f"{urllib.parse.quote(creationid)}"
    )
    try:
        cr = session.get(
            completesignup_url,
            headers={"Accept": HTML_ACCEPT, "Referer": link},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        log(f"http completesignup failed: {type(exc).__name__}: {exc}")
        return 8
    log(
        f"http completesignup: status={cr.status_code} "
        f"has_form={'accountname' in (cr.text or '')}"
    )
    if cr.status_code >= 400 or "accountname" not in (cr.text or ""):
        log("completesignup form did not load")
        return 8
    lt = extract_input_value(cr.text, "lt")
    if lt is None:
        lt = "0"

    # 3) Pick the first available account name.  If every explicit candidate
    # is taken, fall back to the server's suggestions (the browser form does
    # the same via its suggested-name buttons).
    chosen: str | None = None
    tried: set[str] = set()
    suggested_pool: list[str] = []
    count = 1

    def try_name(name: str) -> bool:
        nonlocal count
        if not name or name in tried:
            return False
        tried.add(name)
        try:
            checked = check_account_name(
                session,
                creationid=creationid,
                name=name,
                count=count,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            log(f"name check {name!r} failed: {type(exc).__name__}: {exc}")
            count += 1
            return False
        result = checked.get("json") or {}
        available = bool(result.get("bAvailable"))
        suggestions = result.get("rgSuggestions") or result.get("suggestions") or []
        log(
            f"name {name!r}: status={checked.get('status')} "
            f"available={available} suggestions={suggestions}"
        )
        for suggestion in suggestions:
            text = str(suggestion or "").strip()
            if text and text not in tried and text not in suggested_pool:
                suggested_pool.append(text)
        count += 1
        return available

    for name in [n.strip() for n in names if n and n.strip()]:
        if try_name(name):
            chosen = name
            break
    if not chosen:
        for name in list(suggested_pool):
            if try_name(name):
                chosen = name
                break
    if not chosen:
        log("no available account name")
        return 3

    # 4) Create the account with one POST.
    pw = password or generate_password()
    try:
        created = create_account(
            session,
            creationid=creationid,
            name=chosen,
            password=pw,
            lt=lt,
            count=count,
            timeout=max(timeout, 45.0),
        )
    except requests.RequestException as exc:
        parsed: dict = {}
        result_doc = {
            "status": None,
            "body": json.dumps({"error": f"{type(exc).__name__}: {exc}"}),
            "page": {"url": completesignup_url, "title": "completesignup (http)"},
            "account": chosen,
            "steamid": "",
            "email": email,
        }
        (out / "account_result.json").write_text(
            json.dumps(result_doc, indent=2, ensure_ascii=False), encoding="utf8"
        )
        log(f"http createaccount failed: {type(exc).__name__}: {exc}")
        return 7

    parsed = created.get("json") or {}
    scrubbed = {k: v for k, v in parsed.items() if k != "refresh_token"}
    steamid = steamid_from_parsed(parsed)
    result_doc = {
        "status": created.get("status"),
        "body": json.dumps(scrubbed),
        "page": {"url": completesignup_url, "title": "completesignup (http)"},
        "account": chosen,
        "steamid": steamid,
        "email": email,
    }
    (out / "account_result.json").write_text(
        json.dumps(result_doc, indent=2, ensure_ascii=False), encoding="utf8"
    )

    if bool(parsed.get("bSuccess")):
        creds = {
            "email": email,
            "account_name": chosen,
            "password": pw,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "steamid": steamid,
            "account_created": True,
            "note": "created by steamgen live run; change password after first login",
        }
        (out / "account_credentials.json").write_text(
            json.dumps(creds, indent=2), encoding="utf8"
        )
        print(
            "ACCOUNT CREATED "
            + json.dumps({**creds, "password": "***"}, ensure_ascii=False),
            flush=True,
        )
        return 0

    log("ACCOUNT NOT CONFIRMED " + json.dumps(result_doc, ensure_ascii=False)[:800])
    return 7


__all__ = [
    "DEFAULT_UA",
    "JOIN_URL",
    "STORE",
    "add_cdp_cookies",
    "check_account_name",
    "complete_signup_http",
    "create_account",
    "creationid_from_link",
    "extract_input_value",
    "fresh_session",
    "generate_password",
    "make_session",
    "session_from_browser_cookies",
    "steamid_from_parsed",
    "submit_ajaxverifyemail",
]
