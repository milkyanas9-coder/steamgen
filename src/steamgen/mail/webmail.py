"""Client for the ``email_generation`` Cloudflare webmail (Worker + D1).

The Worker lives in ``email_generation/`` and exposes::

    GET  /health
    GET  /api/stats
    GET  /api/messages?folder=inbox&q=&limit=&before=
    GET  /api/messages/:id            (full text_body/html_body, marks read)
    POST /api/sync                    (Guerrilla Mail stopgap poll, until a
                                       custom domain is on Email Routing)
    PATCH/DELETE /api/messages/:id

Every ``/api/*`` call needs ``Authorization: Bearer <API_TOKEN>``.  Configure
the client with ``WEBMAIL_BASE`` (e.g. ``https://webmail-api.<sub>.workers.dev``)
and ``WEBMAIL_TOKEN``; callers may also pass ``base``/``token`` explicitly.
Messages are read from D1, so they survive the Guerrilla Mail 1-hour window.
"""

from __future__ import annotations

import os
import re
import time
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

BASE_ENV = "WEBMAIL_BASE"
TOKEN_ENV = "WEBMAIL_TOKEN"
_LOCAL_VARS = Path(__file__).resolve().parents[3] / "email_generation" / ".dev.vars"

_LINK_RE = re.compile(r'''https?://[^\s"'<>]+''')
_STEAM_HINTS = ("completesignup", "verify", "join/", "newaccount", "account/")


class WebmailError(RuntimeError):
    """A webmail Worker request failed or returned an unusable payload."""


def _local_value(name: str) -> str:
    """Read KEY=VALUE from ``email_generation/.dev.vars`` (local fallback)."""
    try:
        for line in _LOCAL_VARS.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def _setting(name: str) -> str:
    return (os.environ.get(name) or "").strip() or _local_value(name)


def config(
    base: str | None = None, token: str | None = None
) -> tuple[str, str]:
    """Resolve ``(base, token)`` from arguments, env vars, or ``.dev.vars``."""
    b = (base or _setting(BASE_ENV) or "").strip().rstrip("/")
    t = (token or _setting(TOKEN_ENV) or _local_value("API_TOKEN") or "").strip()
    if not b:
        raise WebmailError(f"no webmail URL: pass base or set {BASE_ENV}")
    if not t:
        raise WebmailError(f"no webmail token: pass token or set {TOKEN_ENV}")
    if t.lower().startswith("bearer "):
        t = t[7:].strip()
    return b, t


def _request(
    session: Any,
    method: str,
    url: str,
    *,
    token: str,
    timeout: float = 25.0,
    **kwargs: Any,
) -> Any:
    headers = dict(kwargs.pop("headers", {}) or {})
    headers["Authorization"] = f"Bearer {token}"
    client = session if session is not None else requests
    call = getattr(client, method)
    try:
        response = call(url, headers=headers, timeout=timeout, **kwargs)
    except Exception as exc:  # noqa: BLE001 - surface only the class/message
        raise WebmailError(f"{method.upper()} {url} failed: {exc.__class__.__name__}: {exc}") from None
    status = int(getattr(response, "status_code", 0) or 0)
    if status >= 400:
        body = str(getattr(response, "text", "") or "")[:200]
        raise WebmailError(f"{method.upper()} {url} HTTP {status}: {body}")
    try:
        return response.json()
    except ValueError:
        raise WebmailError(f"{method.upper()} {url} did not return JSON") from None


def health(base: str | None = None, *, session: Any = None, timeout: float = 15.0) -> dict:
    """Unauthenticated liveness probe (``GET /health``)."""
    b = (base or _setting(BASE_ENV) or "").strip().rstrip("/")
    if not b:
        raise WebmailError(f"no webmail URL: pass base or set {BASE_ENV}")
    client = session if session is not None else requests
    try:
        response = client.get(f"{b}/health", timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        raise WebmailError(f"GET {b}/health failed: {exc.__class__.__name__}: {exc}") from None
    status = int(getattr(response, "status_code", 0) or 0)
    if status >= 400:
        raise WebmailError(f"GET {b}/health HTTP {status}")
    try:
        return dict(response.json() or {})
    except ValueError:
        raise WebmailError("GET /health did not return JSON") from None


def list_messages(
    *,
    base: str | None = None,
    token: str | None = None,
    folder: str = "inbox",
    q: str = "",
    limit: int = 50,
    before: int | None = None,
    session: Any = None,
) -> list[dict]:
    """List message headers newest-first (``GET /api/messages``)."""
    b, t = config(base, token)
    params: dict[str, Any] = {"folder": folder, "limit": max(1, min(int(limit), 200))}
    if q:
        params["q"] = q
    if before is not None:
        params["before"] = int(before)
    data = _request(session, "get", f"{b}/api/messages?{urlencode(params)}", token=t)
    return list((data or {}).get("messages") or [])


def get_message(
    message_id: str | int,
    *,
    base: str | None = None,
    token: str | None = None,
    session: Any = None,
) -> dict:
    """Fetch one full message: ``{"message": {...}, "attachments": [...]}``."""
    b, t = config(base, token)
    data = _request(session, "get", f"{b}/api/messages/{int(message_id)}", token=t)
    return dict(data or {})


def sync(
    *, base: str | None = None, token: str | None = None, session: Any = None
) -> dict:
    """Trigger the Worker's inbound poll on demand (``POST /api/sync``)."""
    b, t = config(base, token)
    data = _request(session, "post", f"{b}/api/sync", token=t, json={})
    return dict(data or {})


def _blob(msg: dict) -> str:
    """Concatenate a message's text and HTML bodies (unescaped)."""
    chunks: list[str] = []
    for key in ("text_body", "html_body", "text", "html"):
        value = msg.get(key)
        if isinstance(value, list):
            chunks.extend(str(part) for part in value)
        elif value:
            chunks.append(str(value))
    return unescape("\n".join(chunks))


def extract_links(msg: dict) -> list[str]:
    """All URLs found in a message's bodies (``&amp;`` already decoded)."""
    raw = _blob(msg).replace("=\r\n", "").replace("=\n", "")
    return [link.rstrip(".,);]") for link in _LINK_RE.findall(raw)]


def steam_verification_link(msg: dict) -> str | None:
    """Best-guess Steam verification URL inside a Worker message."""
    links = [
        link
        for link in extract_links(msg)
        if "steampowered.com" in link or "steamcommunity.com" in link
    ]
    for hint in _STEAM_HINTS:
        for link in links:
            if hint in link:
                return link
    return links[0] if links else None


def wait_for_steam_link(
    *,
    to_addr: str | None = None,
    timeout: float = 180.0,
    poll: float = 5.0,
    base: str | None = None,
    token: str | None = None,
    session: Any = None,
    sleep: Any = time.sleep,
    sync_first: bool = True,
) -> tuple[str | None, list[dict]]:
    """Poll the Worker until a message with a Steam link arrives.

    ``to_addr`` filters to one recipient (catch-all or stopgap inbox).  A
    link found in *any* earlier message is returned too, so a retry after a
    restart still sees the mail.  Returns ``(link_or_None, seen)`` where
    ``seen`` is a compact audit trail; ``timeout=0`` performs one pass.
    """
    b, t = config(base, token)
    if sync_first:
        try:
            sync(base=b, token=t, session=session)
        except WebmailError:
            pass  # listing still works if the stopgap poll fails
    deadline = time.monotonic() + max(0.0, timeout)
    seen: list[dict] = []
    looked: set[str] = set()
    while True:
        try:
            heads = list_messages(base=b, token=t, limit=50, session=session)
        except WebmailError:
            heads = []
        for head in heads:
            if to_addr and str(head.get("to_addr") or "").lower() != to_addr.lower():
                continue
            message_id = str(head.get("id") or "")
            if not message_id or message_id in looked:
                continue
            looked.add(message_id)
            try:
                full = dict(get_message(message_id, base=b, token=t, session=session) or {})
            except WebmailError:
                continue
            msg = full.get("message") if isinstance(full.get("message"), dict) else full
            link = steam_verification_link(msg)
            seen.append(
                {
                    "id": message_id,
                    "subject": msg.get("subject") or head.get("subject"),
                    "from": msg.get("from_addr") or head.get("from_addr"),
                    "to": msg.get("to_addr") or head.get("to_addr"),
                    "link": link,
                }
            )
            if link:
                return link, seen
        if time.monotonic() >= deadline:
            return None, seen
        sleep(min(poll, max(0.0, deadline - time.monotonic())))
