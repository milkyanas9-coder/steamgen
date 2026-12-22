"""Optional explicit egress proxy shared by the hidden browser and HTTP calls.

Set ``STEAMGEN_PROXY_URL`` to route the Steam/SmailPro browser and the plain
HTTP session through the same proxy.  The variable is intentionally separate
from the shell's ``HTTP(S)_PROXY`` variables: the isolated browser ignores
those and the HTTP session sets ``trust_env = False`` so direct runs stay
direct unless a proxy is explicitly configured.

The proxy URL may contain a credential (URnetwork puts its token in the proxy
hostname), so it is never logged.  Use :func:`redact` on any message that may
include an exception string.
"""
from __future__ import annotations

import os
from urllib.parse import urlsplit

ENV_PROXY_URL = "STEAMGEN_PROXY_URL"
_ALLOWED_SCHEMES = ("http", "https")


def _raw_proxy_url() -> str:
    return os.environ.get(ENV_PROXY_URL, "").strip()


def proxy_url() -> str | None:
    """Return the configured proxy URL, or ``None`` when direct."""
    raw = _raw_proxy_url()
    if not raw:
        return None
    if any(ch in raw for ch in "\r\n\t "):
        raise ValueError(f"{ENV_PROXY_URL} must not contain whitespace")
    parts = urlsplit(raw)
    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"{ENV_PROXY_URL} must use http:// or https:// (got {parts.scheme or 'no scheme'!r})"
        )
    if not parts.hostname:
        raise ValueError(f"{ENV_PROXY_URL} must include a proxy host")
    return raw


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
    """Return ``value`` as text with the configured proxy URL/token removed."""
    text = str(value)
    raw = _raw_proxy_url()
    if not raw:
        return text
    secrets: list[str] = [raw]
    try:
        parts = urlsplit(raw)
        if parts.netloc:
            secrets.append(parts.netloc)
        if parts.hostname:
            secrets.append(parts.hostname)
            first_label = parts.hostname.split(".", 1)[0]
            # URnetwork puts the bearer token in the first hostname label.
            if len(first_label) >= 8:
                secrets.append(first_label)
        if parts.username:
            secrets.append(parts.username)
        if parts.password:
            secrets.append(parts.password)
    except ValueError:
        pass
    for secret in sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True):
        text = text.replace(secret, "<proxy>")
    return text


__all__ = [
    "ENV_PROXY_URL",
    "apply_session_proxy",
    "browser_proxy_args",
    "proxy_url",
    "proxies",
    "redact",
]
