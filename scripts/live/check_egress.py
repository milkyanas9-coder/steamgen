#!/usr/bin/env python3
"""Verify direct vs explicit-proxy egress without printing the proxy URL.

The runner workflow uses this before a live signup: a working proxy must give
a different exit address from the runner's direct Azure egress while keeping
the same exit address across two consecutive requests (Steam checks that the
hCaptcha token browser and HTTP submit session share an IP).  Exit IPs
themselves are not printed so a residential provider address never lands in
public Actions logs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from steamgen import netproxy  # noqa: E402

TRACE_URL = "https://www.cloudflare.com/cdn-cgi/trace"


def _session(proxy: str | None = None) -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    if proxy:
        netproxy.apply_session_proxy(session, proxy=proxy)
    return session


def _trace(session: requests.Session) -> dict[str, str]:
    response = session.get(TRACE_URL, timeout=30)
    response.raise_for_status()
    fields: dict[str, str] = {}
    for line in response.text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key.strip()] = value.strip()
    return fields


def _describe(fields: dict[str, str], *, changed: bool | None = None) -> str:
    ip = fields.get("ip") or ""
    family = "ipv6" if ":" in ip else "ipv4" if ip else "none"
    parts = [
        f"ip_family={family}",
        f"loc={fields.get('loc') or '?'}",
        f"warp={fields.get('warp') or '?'}",
        f"colo={fields.get('colo') or '?'}",
    ]
    if changed is not None:
        parts.append(f"changed={str(changed).lower()}")
    return " ".join(parts)


def main() -> int:
    try:
        proxy = netproxy.proxy_url()
    except ValueError as exc:
        print(f"egress proxy config error: {exc}", file=sys.stderr)
        return 2
    if not proxy:
        print(f"egress proxy missing: set {netproxy.ENV_PROXY_URL}", file=sys.stderr)
        return 2

    try:
        before = _trace(_session())
    except Exception as exc:  # noqa: BLE001 - report without leaking proxy URL
        print(f"direct egress check failed: {netproxy.redact(exc)}", file=sys.stderr)
        return 3
    print("direct: " + _describe(before), flush=True)

    try:
        proxied = _trace(_session(proxy))
        proxied_again = _trace(_session(proxy))
    except Exception as exc:  # noqa: BLE001 - report without leaking proxy URL
        print(f"proxy egress check failed: {netproxy.redact(exc)}", file=sys.stderr)
        return 4

    direct_ip = before.get("ip") or ""
    proxy_ip = proxied.get("ip") or ""
    proxy_ip_again = proxied_again.get("ip") or ""
    if not proxy_ip or not proxy_ip_again:
        print("proxy egress check failed: trace response had no ip", file=sys.stderr)
        return 4

    changed = bool(direct_ip) and proxy_ip != direct_ip
    print("proxied: " + _describe(proxied, changed=changed), flush=True)
    print(
        f"proxied_consistent={str(proxy_ip == proxy_ip_again).lower()}",
        flush=True,
    )
    if not changed:
        print(
            "proxy egress check failed: proxy returned the direct runner IP",
            file=sys.stderr,
        )
        return 4
    if proxied.get("warp") == "on":
        print(
            "proxy egress check failed: WARP is already active; disable warp=true",
            file=sys.stderr,
        )
        return 4
    if proxy_ip != proxy_ip_again:
        print(
            "proxy egress warning: two consecutive requests used different exit IPs",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
