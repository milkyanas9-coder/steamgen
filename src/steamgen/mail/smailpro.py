"""SmailPro / Sonjj temporary-mail client (``https://app.sonjj.com``).

SmailPro hands out receive-only addresses from pools of real Gmail/Outlook
mailboxes (aliases by default).  Unlike managed disposable domains these are
not on Steam's blocklist as often, but they are still *temporary*: the address
can rotate away, so a Steam account verified through one is not recoverable
later.  Use it only for throwaway test accounts.

Auth is a single ``X-Api-Key`` header (credits are charged per successful
call).  Endpoints used here::

    GET /v1/temp_gmail/random?type=alias|real   -> {"email", "timestamp", ...}
    GET /v1/temp_gmail/inbox?email=&timestamp=  -> {"messages": [...]}
    GET /v1/temp_gmail/message?email=&mid=      -> {"body": "<html>", ...}

The same three calls exist under ``/v1/temp_outlook/`` (``timestamp`` is
optional there).  Configure the key with ``SONJJ_API_KEY`` (or
``SMAILPRO_API_KEY``), or pass ``key=`` explicitly.
"""

from __future__ import annotations

import os
import re
import time
from html import unescape
from typing import Any
from urllib.parse import urlencode

import requests

BASE = "https://app.sonjj.com"
KEY_ENV = "SONJJ_API_KEY"
KEY_ENV_ALIASES = ("SMAILPRO_API_KEY",)
KEY_FILE_ENV = "SMAILPRO_KEY_FILE"

_LINK_RE = re.compile(r'''https?://[^\s"'<>]+''')
_STEAM_HINTS = ("newaccountverification", "AccountCreationEmailVerification", "completesignup")


class SmailProError(RuntimeError):
    """A Sonjj/SmailPro request failed or returned an unusable payload."""


def _key_from_file() -> str:
    path = (os.environ.get(KEY_FILE_ENV) or "").strip()
    if not path:
        return ""
    try:
        return open(path, encoding="utf-8").read().strip()
    except OSError:
        return ""


def config(key: str | None = None) -> str:
    """Resolve the API key from an argument, env vars, or ``SMAILPRO_KEY_FILE``."""
    if key and key.strip():
        return key.strip()
    for name in (KEY_ENV, *KEY_ENV_ALIASES):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    value = _key_from_file()
    if value:
        return value
    raise SmailProError(
        f"no API key: pass key=, set {KEY_ENV} or {KEY_ENV_ALIASES[0]}, "
        f"or point {KEY_FILE_ENV} at a file containing the key"
    )


def _request(
    session: Any,
    url: str,
    *,
    key: str,
    timeout: float = 25.0,
) -> Any:
    client = session if session is not None else requests
    try:
        response = client.get(url, headers={"X-Api-Key": key}, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - surface class/message only
        raise SmailProError(f"GET {url} failed: {exc.__class__.__name__}: {exc}") from None
    status = int(getattr(response, "status_code", 0) or 0)
    if status >= 400:
        body = str(getattr(response, "text", "") or "")[:200]
        raise SmailProError(f"GET {url} HTTP {status}: {body}")
    try:
        return response.json()
    except ValueError:
        raise SmailProError(f"GET {url} did not return JSON") from None


def create_email(
    provider: str = "gmail",
    *,
    kind: str = "alias",
    password: str | None = None,
    key: str | None = None,
    session: Any = None,
) -> dict:
    """Create (assign) a temporary address: ``{"email", "timestamp", "type"}``."""
    k = config(key)
    provider = (provider or "gmail").lower()
    if provider not in ("gmail", "outlook"):
        raise SmailProError(f"unknown provider {provider!r}")
    params: dict[str, Any] = {"type": kind}
    if password:
        params["password"] = password
    data = _request(session, f"{BASE}/v1/temp_{provider}/random?{urlencode(params)}", key=k)
    if not isinstance(data, dict) or not data.get("email"):
        raise SmailProError(f"unexpected create response: {str(data)[:200]}")
    return dict(data)


def list_inbox(
    email: str,
    *,
    since: int = 0,
    provider: str = "gmail",
    key: str | None = None,
    session: Any = None,
) -> list[dict]:
    """List message headers for ``email`` received at/after ``since``."""
    k = config(key)
    provider = (provider or "gmail").lower()
    params = {"email": email, "timestamp": int(since)}
    data = _request(session, f"{BASE}/v1/temp_{provider}/inbox?{urlencode(params)}", key=k)
    if isinstance(data, list):
        return [dict(m) for m in data if isinstance(m, dict)]
    if isinstance(data, dict):
        rows = data.get("messages") or data.get("data") or []
        if isinstance(rows, list):
            return [dict(m) for m in rows if isinstance(m, dict)]
    return []


def get_message(
    email: str,
    mid: str,
    *,
    provider: str = "gmail",
    key: str | None = None,
    session: Any = None,
) -> dict:
    """Fetch one message body (HTML) by ``mid``."""
    k = config(key)
    provider = (provider or "gmail").lower()
    params = {"email": email, "mid": mid}
    data = _request(session, f"{BASE}/v1/temp_{provider}/message?{urlencode(params)}", key=k)
    return dict(data or {})


def _blob(msg: dict) -> str:
    chunks: list[str] = []
    for name in ("body", "html", "text", "content"):
        value = msg.get(name)
        if value:
            chunks.append(str(value))
    return unescape("\n".join(chunks))


def extract_links(msg: dict) -> list[str]:
    """All URLs found in a message body (``&amp;`` decoded)."""
    raw = _blob(msg)
    return [link.rstrip(".,);]") for link in _LINK_RE.findall(raw)]


def steam_verification_link(msg: dict) -> str | None:
    """Best Steam verification URL inside a message body."""
    links = [l for l in extract_links(msg) if "steampowered.com" in l or "steamcommunity.com" in l]
    for hint in _STEAM_HINTS:
        for link in links:
            if hint in link:
                return link
    return links[0] if links else None


def wait_for_steam_link(
    email: str,
    *,
    since: int = 0,
    timeout: float = 180.0,
    poll: float = 5.0,
    provider: str = "gmail",
    key: str | None = None,
    session: Any = None,
    sleep: Any = time.sleep,
) -> tuple[str | None, list[dict]]:
    """Poll the pool inbox until a Steam verification mail arrives.

    Returns ``(link_or_None, seen)`` where ``seen`` is a compact audit trail.
    ``timeout=0`` performs a single pass.
    """
    k = config(key)
    deadline = time.monotonic() + max(0.0, timeout)
    seen: list[dict] = []
    looked: set[str] = set()
    while True:
        try:
            heads = list_inbox(email, since=since, provider=provider, key=k, session=session)
        except SmailProError:
            heads = []
        for head in heads:
            mid = str(head.get("mid") or head.get("id") or "")
            if not mid or mid in looked:
                continue
            looked.add(mid)
            try:
                full = get_message(email, mid, provider=provider, key=k, session=session)
            except SmailProError:
                continue
            link = steam_verification_link(full)
            seen.append(
                {
                    "mid": mid,
                    "from": head.get("textFrom") or head.get("from"),
                    "subject": head.get("textSubject") or head.get("subject"),
                    "date": head.get("textDate") or head.get("date"),
                    "link": link,
                }
            )
            if link:
                return link, seen
        if time.monotonic() >= deadline:
            return None, seen
        sleep(min(poll, max(0.0, deadline - time.monotonic())))


__all__ = [
    "BASE",
    "KEY_ENV",
    "SmailProError",
    "config",
    "create_email",
    "extract_links",
    "get_message",
    "list_inbox",
    "steam_verification_link",
    "wait_for_steam_link",
]
