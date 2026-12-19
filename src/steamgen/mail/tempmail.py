"""mail.tm disposable-inbox client (free, no API key).

mail.tm is a temporary-email service with a small REST API.  The flow is:

1. ``GET /domains``                      -> pick an active public domain
2. ``POST /accounts`` {address,password} -> create the mailbox (HTTP 201)
3. ``POST /token``    {address,password} -> bearer token for the mailbox
4. ``GET /messages``  (Authorization)    -> list messages
5. ``GET /messages/{id}``                -> full ``text``/``html`` bodies

Addresses are disposable: they work for the signup/verification step but the
inbox (and therefore Steam Guard / password-reset codes) dies if the service
drops the mailbox.  Treat this as a *test* provider, not a long-term address.

Nothing here is Steam-specific except :func:`steam_verification_link`.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import asdict, dataclass
from html import unescape
from pathlib import Path
from typing import Any

import requests

from steamgen.paths import ARTIFACTS_DIR

API = "https://api.mail.tm"
LEDGER_PATH = ARTIFACTS_DIR / "emails" / "tempmail_inboxes.json"

_LINK_RE = re.compile(r'''https?://[^\s"'<>]+''')
_STEAM_HINTS = ("completesignup", "verify", "join/", "newaccount", "account/")


class TempMailError(RuntimeError):
    """A mail.tm request failed or returned an unusable payload."""


@dataclass
class Inbox:
    address: str
    password: str
    token: str = ""
    id: str = ""
    domain: str = ""
    created_at: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _request(
    session: Any,
    method: str,
    url: str,
    *,
    token: str | None = None,
    timeout: float = 20.0,
    **kwargs: Any,
) -> Any:
    headers = dict(kwargs.pop("headers", {}) or {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    client = session if session is not None else requests
    call = getattr(client, method)
    try:
        response = call(url, headers=headers, timeout=timeout, **kwargs)
    except Exception as exc:  # noqa: BLE001 - surface only the class/message
        raise TempMailError(f"{method.upper()} {url} failed: {exc}") from None
    status = int(getattr(response, "status_code", 0) or 0)
    if status >= 400:
        body = str(getattr(response, "text", "") or "")[:200]
        raise TempMailError(f"{method.upper()} {url} HTTP {status}: {body}")
    try:
        return response.json()
    except ValueError:
        raise TempMailError(f"{method.upper()} {url} did not return JSON") from None


def available_domains(*, session: Any = None) -> list[str]:
    """Return the active, public domains mail.tm is currently serving."""
    data = _request(session, "get", f"{API}/domains")
    members = (data or {}).get("hydra:member") or []
    return [
        str(item["domain"])
        for item in members
        if item.get("domain") and item.get("isActive") and not item.get("isPrivate")
    ]


def _local_part(prefix: str) -> str:
    stem = re.sub(r"[^a-z0-9]", "", prefix.lower()) or "user"
    return f"{stem}{secrets.token_hex(4)}"


def create_inbox(
    *,
    prefix: str = "user",
    domain: str | None = None,
    password: str | None = None,
    session: Any = None,
) -> Inbox:
    """Create a fresh mailbox and return it with a ready-to-use token.

    mail.tm rejects some reserved local parts (e.g. anything starting with
    ``steam``) with ``422 ... username is not valid``.  Retry once with a
    purely random local part before giving up.
    """
    domains = [domain] if domain else available_domains(session=session)
    if not domains:
        raise TempMailError("mail.tm returned no active public domains")
    chosen = domains[0]
    secret = password or secrets.token_urlsafe(18)
    candidates = [_local_part(prefix), "u" + secrets.token_hex(6)]
    address = ""
    last: TempMailError | None = None
    for local in candidates:
        address = f"{local}@{chosen}"
        try:
            _request(
                session,
                "post",
                f"{API}/accounts",
                json={"address": address, "password": secret},
                timeout=30.0,
            )
            break
        except TempMailError as exc:
            last = exc
            if "not valid" not in str(exc).lower():
                raise
    else:
        assert last is not None
        raise last
    data = _request(
        session,
        "post",
        f"{API}/token",
        json={"address": address, "password": secret},
    )
    return Inbox(
        address=address,
        password=secret,
        token=str((data or {}).get("token") or ""),
        id=str((data or {}).get("id") or ""),
        domain=chosen,
        created_at=time.time(),
    )


def login(address: str, password: str, *, session: Any = None) -> Inbox:
    """Re-authenticate an existing mailbox (e.g. from the ledger)."""
    data = _request(
        session, "post", f"{API}/token", json={"address": address, "password": password}
    )
    return Inbox(
        address=address,
        password=password,
        token=str((data or {}).get("token") or ""),
        id=str((data or {}).get("id") or ""),
        domain=address.split("@", 1)[-1],
    )


def messages(token: str, *, session: Any = None) -> list[dict]:
    """List message headers (newest first is not guaranteed by mail.tm)."""
    data = _request(session, "get", f"{API}/messages", token=token)
    return list((data or {}).get("hydra:member") or [])


def message(token: str, message_id: str, *, session: Any = None) -> dict:
    """Fetch one full message (``text`` and ``html`` bodies)."""
    data = _request(session, "get", f"{API}/messages/{message_id}", token=token)
    return dict(data or {})


def _blob(msg: dict) -> str:
    chunks: list[str] = []
    text = msg.get("text")
    if isinstance(text, list):
        chunks.extend(str(part) for part in text)
    elif text:
        chunks.append(str(text))
    html = msg.get("html")
    if isinstance(html, list):
        chunks.extend(str(part) for part in html)
    elif html:
        chunks.append(str(html))
    return unescape("\n".join(chunks))


def extract_links(msg: dict) -> list[str]:
    """All URLs found in a message's text/html bodies."""
    return _LINK_RE.findall(_blob(msg))


def steam_verification_link(msg: dict) -> str | None:
    """Best-guess Steam verification URL inside a message."""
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
    token: str,
    *,
    timeout: float = 180.0,
    poll: float = 5.0,
    session: Any = None,
    sleep: Any = time.sleep,
) -> tuple[str | None, list[dict]]:
    """Poll the inbox until a message with a Steam link arrives.

    Returns ``(link_or_None, seen)`` where ``seen`` is a compact audit trail of
    every message inspected.  ``timeout=0`` performs exactly one pass.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    seen: list[dict] = []
    while True:
        for head in messages(token, session=session):
            message_id = str(head.get("id") or "")
            if not message_id:
                continue
            try:
                full = message(token, message_id, session=session)
            except TempMailError:
                continue
            subject = str(full.get("subject") or head.get("subject") or "")
            link = steam_verification_link(full)
            seen.append(
                {
                    "id": message_id,
                    "subject": subject,
                    "from": full.get("from") or head.get("from"),
                    "link": link,
                }
            )
            if link:
                return link, seen
        if time.monotonic() >= deadline:
            return None, seen
        sleep(min(poll, max(0.0, deadline - time.monotonic())))


def record_inbox(
    inbox: Inbox, *, path: Path | None = None, **fields: Any
) -> Path:
    """Upsert the inbox in the local JSON ledger and return the path."""
    target = Path(path) if path is not None else LEDGER_PATH
    rows: list[dict] = []
    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            rows = loaded if isinstance(loaded, list) else []
        except (OSError, ValueError):
            rows = []
    rows = [row for row in rows if row.get("address") != inbox.address]
    rows.append(
        {
            "address": inbox.address,
            "password": inbox.password,
            "domain": inbox.domain,
            "created_at": inbox.created_at or time.time(),
            **fields,
        }
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def inbox_from_ledger(address: str, *, path: Path | None = None) -> Inbox:
    """Look up a ledger row and log back in (raises if missing)."""
    target = Path(path) if path is not None else LEDGER_PATH
    try:
        rows = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rows = []
    for row in rows if isinstance(rows, list) else []:
        if row.get("address") == address:
            return login(address, str(row.get("password") or ""))
    raise TempMailError(f"{address} not found in {target}")
