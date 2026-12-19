"""DuckDuckGo Email Protection helpers (fresh ``@duck.com`` aliases).

The endpoint is the one DuckDuckGo's own clients use (it is not a documented
public API, so it can change)::

    POST https://quack.duckduckgo.com/api/email/addresses
    Authorization: Bearer <token>
    -> 201 {"address": "bw7prt"}   # full address: bw7prt@duck.com

The bearer token is the one shown by the Email Protection autofill page:
DevTools -> Network -> "Generate Private Duck Address" -> the ``addresses``
request.  Keep it in ``DDG_EMAIL_TOKEN``; it is never echoed by this module.

Aliases forward to the inbox of the DuckDuckGo account, so a Steam
verification mail sent to an alias still lands in the configured mailbox.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from steamgen.paths import ARTIFACTS_DIR

API_URL = "https://quack.duckduckgo.com/api/email/addresses"
DOMAIN = "duck.com"
TOKEN_ENV = "DDG_EMAIL_TOKEN"
TOKEN_FILE_ENV = "DDG_EMAIL_TOKEN_FILE"
LEDGER_PATH = ARTIFACTS_DIR / "emails" / "duck_aliases.json"

_LOCAL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,62}")


class DuckAliasError(RuntimeError):
    """Alias creation failed.  The message never contains the bearer token."""


def token_from_env() -> str:
    """Return the configured bearer token, or an empty string.

    ``DDG_EMAIL_TOKEN`` wins; if it is unset, ``DDG_EMAIL_TOKEN_FILE`` can
    point at a file containing the token (keeps it out of process arguments
    and shell history).
    """
    value = (os.environ.get(TOKEN_ENV) or "").strip()
    if value:
        return value
    path = (os.environ.get(TOKEN_FILE_ENV) or "").strip()
    if not path:
        return ""
    try:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _token(token: str | None) -> str:
    value = (token or token_from_env()).strip()
    if value.lower().startswith("bearer "):
        value = value[7:].strip()
    if not value:
        raise DuckAliasError(
            f"no DuckDuckGo token: set {TOKEN_ENV} or {TOKEN_FILE_ENV}"
            " (or pass --token)"
        )
    return value


def create_alias(
    token: str | None = None,
    *,
    timeout: float = 20.0,
    session: Any = None,
    avoid: set[str] | None = None,
    attempts: int = 3,
) -> str:
    """Create and return a fresh ``<local>@duck.com`` address.

    ``avoid`` rejects aliases already used in this run.  DuckDuckGo may
    re-serve the same address for a while when a token is being rate-limited,
    so retrying a few times is the least surprising behaviour.
    """
    bearer = _token(token)
    poster = session.post if session is not None else requests.post
    headers = {
        "Authorization": f"Bearer {bearer}",
        "Content-Type": "application/json",
    }
    seen = avoid if avoid is not None else set()
    last = ""
    for _ in range(max(1, attempts)):
        try:
            response = poster(API_URL, headers=headers, json={}, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - never surface request details
            raise DuckAliasError(
                f"alias request failed: {exc.__class__.__name__}: {exc}"
            ) from None
        status = int(getattr(response, "status_code", 0) or 0)
        if status == 401:
            raise DuckAliasError("DuckDuckGo rejected the token (HTTP 401)")
        if status and status >= 400:
            body = str(getattr(response, "text", "") or "")[:160]
            raise DuckAliasError(f"alias request HTTP {status}: {body}")
        try:
            payload = response.json()
        except ValueError:
            raise DuckAliasError("alias response was not JSON") from None
        local = str((payload or {}).get("address") or "").strip()
        if not _LOCAL_RE.fullmatch(local):
            raise DuckAliasError(f"unexpected alias payload: {local!r}")
        last = f"{local}@{DOMAIN}"
        if last not in seen:
            return last
    return last


def _read_ledger(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return rows if isinstance(rows, list) else []


def _write_ledger(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


def record_alias(
    email: str,
    *,
    note: str = "",
    path: Path | None = None,
    **fields: Any,
) -> Path:
    """Add ``email`` to the local alias ledger (one row per address)."""
    target = Path(path) if path is not None else LEDGER_PATH
    rows = [r for r in _read_ledger(target) if r.get("email") != email]
    rows.append(
        {"email": email, "note": note, "created_at": time.time(), **fields}
    )
    _write_ledger(target, rows)
    return target


def update_alias(email: str, *, path: Path | None = None, **fields: Any) -> Path:
    """Merge fields into the ledger row for ``email`` (creates it if absent)."""
    target = Path(path) if path is not None else LEDGER_PATH
    rows = _read_ledger(target)
    for row in rows:
        if row.get("email") == email:
            row.update(fields)
            break
    else:
        rows.append(
            {"email": email, "note": "", "created_at": time.time(), **fields}
        )
    _write_ledger(target, rows)
    return target
