"""Explicit egress proxy shared by the hidden browser and HTTP calls.

Set ``STEAMGEN_PROXY_URL`` to route the Steam/SmailPro browser and the plain
HTTP session through the same proxy.  The variable is intentionally separate
from the shell's ``HTTP(S)_PROXY`` variables: the isolated browser ignores
those and the HTTP session sets ``trust_env = False`` so direct runs stay
direct unless a proxy is explicitly configured.

When Steam refuses a submit because the egress IP is blocked (``success:105``
or the literal "Please disconnect from VPNs or proxies" detail), the caller can
call :func:`rotate_proxy` and restart the flow:

* With ``STEAMGEN_URNETWORK_JWT`` set (a URnetwork network session token from
  the ur.io app), it removes the network's existing hosted proxy(ies), creates
  a fresh shared HTTPS hosted proxy and updates ``STEAMGEN_PROXY_URL`` for the
  next browser/HTTP session.  It never requests a ``unique_exit`` proxy (that
  is UR Pro only) and never enables SOCKS/WireGuard/OpenVPN.
* Alternatively, ``STEAMGEN_PROXY_URLS`` may hold a list of proxy URLs to cycle
  through when no URnetwork token is configured.

The proxy URL may contain a credential (URnetwork puts its token in the proxy
hostname), so it is never logged.  Use :func:`redact` on any message that may
include an exception string; old rotated URLs stay redacted too.
"""
from __future__ import annotations

import json
import os
import time
from urllib.parse import urlsplit

import requests

ENV_PROXY_URL = "STEAMGEN_PROXY_URL"
ENV_PROXY_URLS = "STEAMGEN_PROXY_URLS"
ENV_URNETWORK_JWT = "STEAMGEN_URNETWORK_JWT"
ENV_URNETWORK_API_BASE = "STEAMGEN_URNETWORK_API_BASE"
DEFAULT_URNETWORK_API_BASE = "https://api.bringyour.com"

_ALLOWED_SCHEMES = ("http", "https")
_KNOWN_SECRETS: set[str] = set()

_IP_ERROR_MARKERS = (
    "disconnect from vpns or proxies",
    "vpn/proxy or datacenter ip blocked",
    "datacenter ip blocked",
)


def _raw_proxy_url() -> str:
    return os.environ.get(ENV_PROXY_URL, "").strip()


def _validate_proxy_url(raw: str) -> str:
    value = str(raw or "").strip()
    if not value:
        raise ValueError(f"{ENV_PROXY_URL} must not be empty")
    if any(ch in value for ch in "\r\n\t "):
        raise ValueError(f"{ENV_PROXY_URL} must not contain whitespace")
    parts = urlsplit(value)
    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"{ENV_PROXY_URL} must use http:// or https:// (got {parts.scheme or 'no scheme'!r})"
        )
    if not parts.hostname:
        raise ValueError(f"{ENV_PROXY_URL} must include a proxy host")
    return value


def _secrets_for_proxy_url(raw: str) -> set[str]:
    secrets: set[str] = {raw}
    try:
        parts = urlsplit(raw)
        if parts.netloc:
            secrets.add(parts.netloc)
        if parts.hostname:
            secrets.add(parts.hostname)
            first_label = parts.hostname.split(".", 1)[0]
            # URnetwork puts the bearer token in the first hostname label.
            if len(first_label) >= 8:
                secrets.add(first_label)
        if parts.username:
            secrets.add(parts.username)
        if parts.password:
            secrets.add(parts.password)
    except ValueError:
        pass
    return {s for s in secrets if s and len(s) >= 4}


def _remember_proxy_url(raw: str) -> None:
    if raw:
        _KNOWN_SECRETS.update(_secrets_for_proxy_url(raw))


def proxy_url() -> str | None:
    """Return the configured proxy URL, or ``None`` when direct."""
    raw = _raw_proxy_url()
    if not raw:
        return None
    url = _validate_proxy_url(raw)
    _remember_proxy_url(url)
    return url


def proxies() -> dict[str, str] | None:
    """Return a requests ``proxies`` mapping for the configured proxy."""
    url = proxy_url()
    if not url:
        return None
    return {"http": url, "https": url}


def apply_session_proxy(session, *, proxy: str | None = None) -> bool:
    """Attach the configured proxy to a ``requests.Session`` in place."""
    url = proxy or proxy_url()
    if not url:
        return False
    session.proxies.update({"http": url, "https": url})
    return True


def browser_proxy_args(*, proxy: str | None = None) -> list[str]:
    """Chromium/Edge switches that force browser traffic through the proxy.

    Loopback stays direct so the local CDP endpoint is still reachable.
    Disabling non-proxied UDP prevents WebRTC from leaking the host route.
    """
    url = proxy or proxy_url()
    if not url:
        return []
    return [
        f"--proxy-server={url}",
        "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
    ]


def redact(value: object) -> str:
    """Return ``value`` as text with known proxy URL/token secrets removed."""
    text = str(value)
    secrets: set[str] = set(_KNOWN_SECRETS)
    raw = _raw_proxy_url()
    if raw:
        _remember_proxy_url(raw)
        secrets.update(_secrets_for_proxy_url(raw))
    tokens: set[str] = set()
    for name in (ENV_URNETWORK_JWT, "URNETWORK_BY_JWT"):
        token = os.environ.get(name, "").strip()
        if len(token) >= 8:
            tokens.add(token)
    for secret in sorted(tokens, key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "<proxy>")
    return text


def is_ip_error(*, success: object = None, text: str | None = None) -> bool:
    """True when a Steam response is an egress-IP/VPN/proxy refusal."""
    if success is not None:
        try:
            if int(success) == 105:  # type: ignore[arg-type]
                return True
        except (TypeError, ValueError):
            pass
    haystack = (text or "").lower()
    return any(marker in haystack for marker in _IP_ERROR_MARKERS)


def is_ip_error_verdict(verdict: dict | None) -> bool:
    """Detect an IP-related refusal in a submit verdict/result payload."""
    if not isinstance(verdict, dict):
        return False
    if is_ip_error(success=verdict.get("success")):
        return True
    parts = [
        str(verdict.get(key) or "")
        for key in ("hint", "details", "error", "message")
    ]
    body = verdict.get("body")
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            if is_ip_error(success=parsed.get("success")):
                return True
            parts.extend(
                str(parsed.get(key) or "")
                for key in ("details", "error", "message")
            )
    return is_ip_error(text=" ".join(parts))


def _static_proxy_urls() -> list[str]:
    raw = os.environ.get(ENV_PROXY_URLS, "")
    if not raw.strip():
        return []
    separated = raw.replace("\r", "\n").replace(";", "\n").replace(",", "\n")
    urls: list[str] = []
    for chunk in separated.splitlines():
        item = chunk.strip()
        if item:
            urls.append(_validate_proxy_url(item))
    return urls


def _urnetwork_jwt() -> str | None:
    for name in (ENV_URNETWORK_JWT, "URNETWORK_BY_JWT"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _urnetwork_api_base() -> str:
    base = os.environ.get(ENV_URNETWORK_API_BASE, "").strip()
    return (base or DEFAULT_URNETWORK_API_BASE).rstrip("/")


def _urnetwork_request(
    method: str,
    path: str,
    *,
    jwt: str | None = None,
    body: dict | None = None,
    timeout: float = 45.0,
) -> dict:
    token = jwt or _urnetwork_jwt()
    if not token:
        raise RuntimeError(f"{ENV_URNETWORK_JWT} is not set")
    session = requests.Session()
    # Never send the control-plane API call through the proxy being rotated.
    session.trust_env = False
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        response = session.request(
            method,
            _urnetwork_api_base() + path,
            json=body,
            headers=headers,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"URnetwork {method} {path} failed: {redact(exc)}"
        ) from None
    finally:
        session.close()
    try:
        data = response.json()
    except ValueError:
        data = None
    if response.status_code >= 400:
        message = ""
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                message = str(err.get("message") or "")
            elif err:
                message = str(err)
        detail = f": {redact(message)[:200]}" if message else ""
        raise RuntimeError(
            f"URnetwork {method} {path} HTTP {response.status_code}{detail}"
        )
    if not isinstance(data, dict):
        raise RuntimeError(f"URnetwork {method} {path} returned non-JSON response")
    err = data.get("error")
    if isinstance(err, dict) and err.get("message"):
        raise RuntimeError(
            f"URnetwork {method} {path}: {redact(err.get('message'))[:200]}"
        )
    return data


def _proxy_clients(payload: dict) -> list[dict]:
    rows = payload.get("clients")
    if not isinstance(rows, list):
        rows = payload.get("proxies")
    return [
        row for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict) and isinstance(row.get("proxy_client"), dict)
    ]


def _client_matches_url(row: dict, current_url: str | None) -> bool:
    if not current_url:
        return False
    pc = row.get("proxy_client") or {}
    cur = current_url.rstrip("/")
    try:
        current_host = urlsplit(cur).hostname
    except ValueError:
        current_host = None
    for key in ("https_proxy_url", "http_proxy_url"):
        candidate = pc.get(key)
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        cand = candidate.strip().rstrip("/")
        if cand == cur:
            return True
        try:
            if current_host and urlsplit(cand).hostname == current_host:
                return True
        except ValueError:
            pass
    auth = pc.get("auth_token")
    if isinstance(auth, str) and auth and auth in current_url:
        return True
    return False


def _find_key_url(obj: object, key: str) -> str | None:
    if isinstance(obj, dict):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return _validate_proxy_url(value.strip())
        for child in obj.values():
            found = _find_key_url(child, key)
            if found:
                return found
    elif isinstance(obj, list):
        for child in obj:
            found = _find_key_url(child, key)
            if found:
                return found
    return None


def _extract_https_proxy_url(payload: dict) -> str | None:
    return (
        _find_key_url(payload, "https_proxy_url")
        or _find_key_url(payload, "http_proxy_url")
    )


def _set_proxy_url(url: str) -> str:
    validated = _validate_proxy_url(url)
    _remember_proxy_url(_raw_proxy_url())
    _remember_proxy_url(validated)
    os.environ[ENV_PROXY_URL] = validated
    return validated


def rotate_proxy(*, reason: str = "") -> str:
    """Switch to a fresh egress proxy and update ``STEAMGEN_PROXY_URL``.

    With URnetwork credentials this removes the existing hosted proxy(ies)
    from the network and creates a new shared HTTPS proxy.  With only
    ``STEAMGEN_PROXY_URLS`` configured it cycles to the next URL.
    Returns the new proxy URL; callers must not log it.
    """
    del reason  # accepted for call-site clarity; never needed in output
    static = _static_proxy_urls()
    if len(static) > 1 and not _urnetwork_jwt():
        current = proxy_url()
        try:
            index = static.index(current) if current else -1
        except ValueError:
            index = -1
        return _set_proxy_url(static[(index + 1) % len(static)])

    jwt = _urnetwork_jwt()
    if not jwt:
        raise RuntimeError(
            "proxy rotation is not configured: set "
            f"{ENV_URNETWORK_JWT} (URnetwork session token) or provide "
            f"multiple URLs in {ENV_PROXY_URLS}"
        )

    current = proxy_url()
    listing = _urnetwork_request("GET", "/network/proxies", jwt=jwt)
    clients = _proxy_clients(listing)
    matched = [row for row in clients if _client_matches_url(row, current)]
    targets = matched or clients
    for row in targets:
        cid = row.get("client_id") or (row.get("proxy_client") or {}).get("client_id")
        if not cid:
            continue
        _urnetwork_request(
            "POST",
            "/network/remove-client",
            jwt=jwt,
            body={"client_id": str(cid)},
        )

    payload = {
        "description": "steamgen-proxy",
        "locale": "en-US",
        "locales": ["en-US"],
        "proxy_config": {
            "enable_wg": False,
            "initial_device_state": {
                "location": {"connect_location_id": {"best_available": True}}
            },
        },
    }
    data: dict | None = None
    for attempt in range(3):
        try:
            data = _urnetwork_request(
                "POST", "/network/auth-client", jwt=jwt, body=payload
            )
            break
        except RuntimeError as exc:
            message = str(exc).lower()
            delay: float | None = None
            if "new proxies a minute" in message or "rate limit" in message:
                # Free plan allows a handful of new proxies per minute; wait
                # out the window instead of failing the rotation.
                delay = 22.0
            elif "active proxy" in message:
                # Removal can take a moment to release the free-plan cap.
                delay = 2.0
            if attempt < 2 and delay is not None:
                time.sleep(delay)
                try:
                    stale = _proxy_clients(
                        _urnetwork_request("GET", "/network/proxies", jwt=jwt)
                    )
                    for row in stale:
                        cid = (
                            row.get("client_id")
                            or (row.get("proxy_client") or {}).get("client_id")
                        )
                        if cid:
                            try:
                                _urnetwork_request(
                                    "POST",
                                    "/network/remove-client",
                                    jwt=jwt,
                                    body={"client_id": str(cid)},
                                )
                            except Exception:  # noqa: BLE001
                                pass
                except Exception:  # noqa: BLE001
                    pass
                continue
            raise
    if data is None:
        raise RuntimeError("URnetwork proxy create returned no response")
    url = _extract_https_proxy_url(data)
    if not url:
        raise RuntimeError("URnetwork proxy create response had no HTTPS proxy URL")
    return _set_proxy_url(url)


__all__ = [
    "ENV_PROXY_URL",
    "ENV_PROXY_URLS",
    "ENV_URNETWORK_JWT",
    "ENV_URNETWORK_API_BASE",
    "apply_session_proxy",
    "browser_proxy_args",
    "is_ip_error",
    "is_ip_error_verdict",
    "proxy_url",
    "proxies",
    "redact",
    "rotate_proxy",
]
