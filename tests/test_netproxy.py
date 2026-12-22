"""Offline tests for the explicit signup egress proxy helper."""

from __future__ import annotations

import pytest

from steamgen import netproxy
from steamgen.steam import http_signup as hs


def test_no_proxy_by_default_keeps_direct_session_and_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(netproxy.ENV_PROXY_URL, raising=False)
    assert netproxy.proxy_url() is None
    assert netproxy.proxies() is None
    assert netproxy.browser_proxy_args() == []
    session = hs.make_session()
    assert session.trust_env is False
    assert session.proxies == {}


def test_proxy_applied_to_http_session_and_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://tokentokentoken.example.net:8443"
    monkeypatch.setenv(netproxy.ENV_PROXY_URL, url)
    assert netproxy.proxy_url() == url
    session = hs.make_session()
    assert session.trust_env is False
    assert session.proxies["http"] == url
    assert session.proxies["https"] == url
    args = netproxy.browser_proxy_args()
    assert f"--proxy-server={url}" in args
    assert "--force-webrtc-ip-handling-policy=disable_non_proxied_udp" in args


@pytest.mark.parametrize(
    "bad",
    [
        "socks5://host:1080",
        "ftp://host:21",
        "https://",
        "https://host:8443\nInjected",
        "https://host:8443 extra",
    ],
)
def test_invalid_proxy_url_is_rejected(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv(netproxy.ENV_PROXY_URL, bad)
    with pytest.raises(ValueError):
        netproxy.proxy_url()


def test_redact_removes_proxy_url_host_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://abc123token.example.net:8443"
    monkeypatch.setenv(netproxy.ENV_PROXY_URL, url)
    message = f"request failed via {url} ({url.split('://', 1)[1]} token=abc123token)"
    redacted = netproxy.redact(message)
    assert "abc123token" not in redacted
    assert "example.net:8443" not in redacted
    assert "<proxy>" in redacted
