"""SimpleLogin alias helpers (permanent forwarding addresses).

SimpleLogin (Proton) hands out aliases that forward to a real mailbox, so a
Steam verification mail sent to an alias still lands in the destination
inbox.  The API is documented at
https://github.com/simple-login/app/blob/master/docs/api.md and works on the
free plan (10 aliases) and Premium (unlimited aliases / catch-all domains).

Auth header is ``Authentication: <api key>`` (not ``Authorization``).  The key
comes from https://app.simplelogin.io/dashboard (Settings -> API key) and is
read from ``SIMPLELOGIN_API_KEY`` or ``SIMPLELOGIN_API_KEY_FILE``.

This module never echoes the API key, and the ledger keeps only addresses.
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

API_ROOT = "https://app.simplelogin.io/api"
KEY_ENV = "SIMPLELOGIN_API_KEY"
KEY_FILE_ENV = "SIMPLELOGIN_API_KEY_FILE"
LEDGER_PATH = ARTIFACTS_DIR / "emails" / "simplelogin_aliases.json"

_LOCAL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")


class SimpleLoginError(RuntimeError):
    """Alias request failed.  The message never contains the API key."""


def key_from_env() -> str:
    value = (os.environ.get(KEY_ENV) or "").strip()
    if value:
        return value
    path = (os.environ.get(KEY_FILE_ENV) or "").strip()
    if not path:
        return ""
    try:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _key(key: str | None) -> str:
    value = (key or key_from_env()).strip()
    if not value:
        raise SimpleLoginError(
            f"no SimpleLogin API key: set {KEY_ENV} or {KEY_FILE_ENV}"
        )
    return value


def _request(
    method: str,
    path: str,
    *,
    key: str,
    timeout: float = 20.0,
    session: Any = None,
    **kwargs: Any,
) -> Any:
    verb = getattr(session, method.lower()) if session is not None else getattr(
        requests, method.lower()
    )
    headers = {"Authentication": key, "Accept": "application/json"}
    try:
        response = verb(
            f"{API_ROOT}{path}", headers=headers, timeout=timeout, **kwargs
        )
    except Exception as exc:  # noqa: BLE001 - never surface request details
        raise SimpleLoginError(
            f"request failed: {exc.__class__.__name__}: {exc}"
        ) from None
    status = int(getattr(response, "status_code", 0) or 0)
    if status == 401:
        raise SimpleLoginError("SimpleLogin rejected the API key (HTTP 401)")
    if status == 429:
        raise SimpleLoginError("SimpleLogin rate limit hit (HTTP 429)")
    if status and status >= 400:
        body = str(getattr(response, "text", "") or "")[:160]
        raise SimpleLoginError(f"request HTTP {status}: {body}")
    try:
        return response.json()
    except ValueError:
        raise SimpleLoginError("response was not JSON") from None


def can_create(key: str | None = None, *, session: Any = None) -> bool:
    """True when the account may still create aliases (free cap not hit)."""
    payload = _request("get", "/v5/alias/options", key=_key(key), session=session)
    return bool((payload or {}).get("can_create"))


def create_alias(
    key: str | None = None,
    *,
    prefix: str | None = None,
    mode: str = "uuid",
    timeout: float = 20.0,
    session: Any = None,
    avoid: set[str] | None = None,
    attempts: int = 3,
) -> str:
    """Create and return a fresh alias address.

    ``prefix`` creates a custom alias on the account's default suffix; without
    it a random alias is requested (``mode`` is ``uuid`` or ``word``).
    """
    bearer = _key(key)
    seen = avoid if avoid is not None else set()
    last = ""
    for _ in range(max(1, attempts)):
        if prefix:
            options = _request(
                "get", "/v5/alias/options", key=bearer, timeout=timeout,
                session=session,
            )
            suffixes = [
                s for s in (options or {}).get("suffixes") or []
                if not s.get("is_premium")
            ]
            if not suffixes:
                raise SimpleLoginError("account has no usable alias suffix")
            payload = _request(
                "post", "/v3/alias/custom/new", key=bearer, timeout=timeout,
                session=session,
                json={
                    "alias_prefix": prefix,
                    "signed_suffix": suffixes[0]["signed-suffix"],
                    "mailbox_ids": [
                        m["id"] for m in (options.get("mailboxes") or [])
                    ] or None,
                },
            )
        else:
            payload = _request(
                "post", "/alias/random/new", key=bearer, timeout=timeout,
                session=session, params={"mode": mode}, json={},
            )
        email = str((payload or {}).get("email") or "").strip()
        local, _, domain = email.partition("@")
        if not (_LOCAL_RE.fullmatch(local) and domain):
            raise SimpleLoginError(f"unexpected alias payload: {email!r}")
        last = email
        if last not in seen:
            return last
    return last


def list_aliases(key: str | None = None, *, session: Any = None) -> list[str]:
    bearer = _key(key)
    out: list[str] = []
    page = 0
    while True:
        payload = _request(
            "get", "/v2/aliases", key=bearer, session=session,
            params={"page_id": page},
        )
        batch = (payload or {}).get("aliases") or []
        out.extend(str(a.get("email")) for a in batch if a.get("email"))
        if not batch or len(batch) < 20:
            return out
        page += 1


def _read_ledger(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return rows if isinstance(rows, list) else []


def record_alias(
    email: str, *, note: str = "", path: Path | None = None, **fields: Any
) -> Path:
    """Add ``email`` to the local alias ledger (one row per address)."""
    target = Path(path) if path is not None else LEDGER_PATH
    rows = [r for r in _read_ledger(target) if r.get("email") != email]
    rows.append(
        {"email": email, "note": note, "created_at": time.time(), **fields}
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target
