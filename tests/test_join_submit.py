"""Contract tests for the join submission verdict mapping."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import steamgen.steam.join_flow as jf  # noqa: E402

TOKEN = "P1_" + "x" * 200


@pytest.mark.parametrize(
    "code,expect",
    [
        (1, "success"),
        (13, "invalid email"),
        (17, "disposable email"),
        (84, "k_EResultRateLimitExceeded"),
        (105, "VPN/proxy"),
        (None, "no success field"),
        (999, "unrecognised"),
    ],
)
def test_steam_result_hint(code, expect) -> None:
    assert expect in jf.steam_result_hint(code)


def _run(monkeypatch, tmp_path, body: dict, email: str = "") -> int:
    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "status", lambda **_k: None)
    monkeypatch.setattr(jf, "save_token", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "read_token", lambda *_a: (TOKEN, "gid-1"))
    monkeypatch.setattr(
        jf,
        "submit_join",
        lambda *_a: {"status": 200, "body": json.dumps(body)},
    )
    return jf.submit_or_save(
        object(), "sid",
        token=TOKEN, gid="gid-1", token_ts=time.time(),
        prompts="jigsaw", notes={}, submit=True, email=email,
    )


def test_accepted_submit_returns_zero(monkeypatch, tmp_path) -> None:
    rc = _run(monkeypatch, tmp_path, {"success": 1, "sessionid": "s1"})
    assert rc == 0
    verdict = json.loads((tmp_path / "submit_verdict.json").read_text("utf8"))
    assert verdict["success"] == 1
    assert verdict["hint"] == "success"


def test_error_84_submit_returns_ten(monkeypatch, tmp_path) -> None:
    rc = _run(monkeypatch, tmp_path, {"success": 84, "details": "try later"})
    assert rc == 10
    verdict = json.loads((tmp_path / "submit_verdict.json").read_text("utf8"))
    assert verdict["success"] == 84
    assert "k_EResultRateLimitExceeded" in verdict["hint"]
    assert "cooldown unproven" in verdict["hint"]


def test_error_105_submit_returns_ten(monkeypatch, tmp_path) -> None:
    rc = _run(
        monkeypatch, tmp_path,
        {
            "success": 105,
            "details": "Please disconnect from VPNs or proxies and try again.",
        },
    )
    assert rc == 10
    verdict = json.loads((tmp_path / "submit_verdict.json").read_text("utf8"))
    assert verdict["success"] == 105
    assert "VPN/proxy" in verdict["hint"]
    assert "disconnect from VPNs or proxies" in verdict["hint"]


def test_disposable_email_is_reported(monkeypatch, tmp_path) -> None:
    rc = _run(
        monkeypatch, tmp_path,
        {"success": 17, "details": "disposable"}, email="x@example.com",
    )
    assert rc == 10
    verdict = json.loads((tmp_path / "submit_verdict.json").read_text("utf8"))
    assert "disposable" in verdict["hint"]


def test_stale_token_is_not_submitted(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "status", lambda **_k: None)
    monkeypatch.setattr(jf, "save_token", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "read_token", lambda *_a: ("other", "gid-1"))
    monkeypatch.setattr(
        jf, "submit_join", lambda *_a: pytest.fail("must not submit")
    )
    rc = jf.submit_or_save(
        object(), "sid",
        token=TOKEN, gid="gid-1", token_ts=time.time(),
        prompts="jigsaw", notes={}, submit=True,
    )
    assert rc == 8


def test_http_submit_path_uses_http_function(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "status", lambda **_k: None)
    monkeypatch.setattr(jf, "save_token", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "read_token", lambda *_a: (TOKEN, "gid-1"))
    called: list[dict] = []

    def fake_http(*_a, **kwargs):
        called.append(kwargs)
        return {
            "mode": "http",
            "status": 200,
            "body": json.dumps({"success": 1, "sessionid": "s1"}),
        }

    monkeypatch.setattr(jf, "submit_join_http", fake_http)
    monkeypatch.setattr(jf, "submit_join", lambda *_a: pytest.fail("must not click"))
    rc = jf.submit_or_save(
        object(), "sid",
        token=TOKEN, gid="gid-1", token_ts=time.time(),
        prompts="jigsaw", notes={}, submit=True, email="a@b.com",
        http_submit=True,
    )
    assert rc == 0
    assert called and called[0]["token"] == TOKEN
    assert called[0]["gid"] == "gid-1"
    assert called[0]["email"] == "a@b.com"
