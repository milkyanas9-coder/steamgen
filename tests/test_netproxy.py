"""Offline tests for the explicit signup egress proxy helper."""

from __future__ import annotations

import json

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


@pytest.mark.parametrize(
    "verdict,expected",
    [
        ({"success": 105}, True),
        ({"success": 105, "details": "Please disconnect from VPNs or proxies and try again."}, True),
        ({"success": 1}, False),
        ({"success": 84, "hint": "k_EResultRateLimitExceeded"}, False),
        ({"success": 13, "hint": "invalid email address"}, False),
        ({"body": json.dumps({"success": 105, "details": "nope"})}, True),
        ({"body": json.dumps({"success": 84, "details": "try later"})}, False),
        (None, False),
    ],
)
def test_is_ip_error_verdict(verdict, expected) -> None:
    assert netproxy.is_ip_error_verdict(verdict) is expected


def test_static_proxy_list_rotation_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    first = "https://firsttoken12345.proxy.example:8443"
    second = "https://secondtoken67890.proxy.example:8443"
    monkeypatch.delenv(netproxy.ENV_URNETWORK_JWT, raising=False)
    monkeypatch.delenv("URNETWORK_BY_JWT", raising=False)
    monkeypatch.setenv(netproxy.ENV_PROXY_URL, first)
    monkeypatch.setenv(netproxy.ENV_PROXY_URLS, f"{first}, {second}")

    assert netproxy.rotate_proxy() == second
    assert netproxy.proxy_url() == second
    assert netproxy.rotate_proxy() == first
    assert netproxy.proxy_url() == first

    redacted = netproxy.redact(f"old={first} new={second}")
    assert first not in redacted
    assert second not in redacted
    assert "firsttoken12345" not in redacted
    assert "secondtoken67890" not in redacted


def test_urnetwork_rotation_removes_old_and_creates_https_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_url = "https://oldtoken12345.proxy.example:8443"
    new_url = "https://newtoken67890.proxy.example:8443"
    monkeypatch.setenv(netproxy.ENV_PROXY_URL, old_url)
    monkeypatch.delenv(netproxy.ENV_PROXY_URLS, raising=False)
    monkeypatch.setenv(netproxy.ENV_URNETWORK_JWT, "test.jwt.value")
    calls: list[tuple[str, str, dict | None]] = []

    def fake_request(method, path, *, jwt=None, body=None, timeout=45.0):
        calls.append((method, path, body))
        assert jwt == "test.jwt.value"
        if method == "GET" and path == "/network/proxies":
            return {
                "clients": [
                    {
                        "client_id": "old-client",
                        "proxy_client": {
                            "auth_token": "oldtoken12345",
                            "https_proxy_url": old_url,
                        },
                    }
                ],
                "plan": {"pro": False, "pro_features_enforced": True},
            }
        if method == "POST" and path == "/network/remove-client":
            assert body == {"client_id": "old-client"}
            return {}
        if method == "POST" and path == "/network/auth-client":
            return {
                "client_id": "new-client",
                "proxy_config_result": {
                    "https_proxy_url": new_url,
                    "http_proxy_url": "http://newtoken67890.proxy.example:8080",
                },
            }
        raise AssertionError(f"unexpected URnetwork call {method} {path}")

    monkeypatch.setattr(netproxy, "_urnetwork_request", fake_request)

    assert netproxy.rotate_proxy(reason="steam_ip_refusal") == new_url
    assert netproxy.proxy_url() == new_url
    assert [c[:2] for c in calls] == [
        ("GET", "/network/proxies"),
        ("POST", "/network/remove-client"),
        ("POST", "/network/auth-client"),
    ]
    create_body = calls[-1][2]
    assert create_body is not None
    cfg = create_body["proxy_config"]
    assert cfg["enable_wg"] is False
    assert not cfg.get("unique_exit")
    assert cfg["initial_device_state"]["location"]["connect_location_id"]["best_available"] is True

    redacted = netproxy.redact(f"old {old_url} new {new_url} jwt test.jwt.value")
    assert old_url not in redacted
    assert new_url not in redacted
    assert "oldtoken12345" not in redacted
    assert "newtoken67890" not in redacted
    assert "test.jwt.value" not in redacted


def test_rotation_without_backend_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(netproxy.ENV_URNETWORK_JWT, raising=False)
    monkeypatch.delenv("URNETWORK_BY_JWT", raising=False)
    monkeypatch.delenv(netproxy.ENV_PROXY_URLS, raising=False)
    with pytest.raises(RuntimeError, match="proxy rotation is not configured"):
        netproxy.rotate_proxy()
