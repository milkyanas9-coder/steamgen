"""Offline tests for DuckDuckGo alias creation and join-flow wiring."""

from __future__ import annotations

import json

import pytest

import steamgen.mail.duck as duck
import steamgen.steam.join_flow as jf


class Resp:
    def __init__(self, status: int = 201, payload=None, text: str = "") -> None:
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: ANN001
        self.calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_create_alias_request_contract(monkeypatch) -> None:
    monkeypatch.setenv(duck.TOKEN_ENV, "secret-token")
    session = FakeSession(Resp(201, {"address": "bw7prt"}))

    email = duck.create_alias(session=session)

    assert email == "bw7prt@duck.com"
    call = session.calls[0]
    assert call["url"] == duck.API_URL
    assert call["headers"]["Authorization"] == "Bearer secret-token"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["json"] == {}
    assert call["timeout"] == 20.0


def test_bearer_prefix_is_accepted() -> None:
    session = FakeSession(Resp(200, {"address": "nn22"}))
    assert duck.create_alias("Bearer tok", session=session) == "nn22@duck.com"
    assert session.calls[0]["headers"]["Authorization"] == "Bearer tok"


def test_missing_token_fails_before_request(monkeypatch) -> None:
    monkeypatch.delenv(duck.TOKEN_ENV, raising=False)
    monkeypatch.delenv(duck.TOKEN_FILE_ENV, raising=False)
    session = FakeSession()
    with pytest.raises(duck.DuckAliasError) as exc:
        duck.create_alias(session=session)
    assert duck.TOKEN_ENV in str(exc.value)
    assert session.calls == []


def test_token_can_come_from_a_file(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(duck.TOKEN_ENV, raising=False)
    token_file = tmp_path / "ddg_token"
    token_file.write_text("  file-token\n", encoding="utf-8")
    monkeypatch.setenv(duck.TOKEN_FILE_ENV, str(token_file))
    session = FakeSession(Resp(200, {"address": "ff1"}))
    assert duck.create_alias(session=session) == "ff1@duck.com"
    assert session.calls[0]["headers"]["Authorization"] == "Bearer file-token"


def test_env_token_wins_over_file(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(duck.TOKEN_ENV, "env-token")
    token_file = tmp_path / "ddg_token"
    token_file.write_text("file-token", encoding="utf-8")
    monkeypatch.setenv(duck.TOKEN_FILE_ENV, str(token_file))
    session = FakeSession(Resp(200, {"address": "gg2"}))
    duck.create_alias(session=session)
    assert session.calls[0]["headers"]["Authorization"] == "Bearer env-token"


def test_rejected_token_does_not_leak(monkeypatch) -> None:
    monkeypatch.setenv(duck.TOKEN_ENV, "super-secret")
    session = FakeSession(Resp(401, {}, "unauthorized"))
    with pytest.raises(duck.DuckAliasError) as exc:
        duck.create_alias(session=session)
    assert "401" in str(exc.value)
    assert "super-secret" not in str(exc.value)


def test_bad_payload_is_rejected() -> None:
    session = FakeSession(Resp(200, {"address": "not an address"}))
    with pytest.raises(duck.DuckAliasError):
        duck.create_alias("tok", session=session)


def test_transport_error_is_wrapped() -> None:
    session = FakeSession(RuntimeError("connection reset"))
    with pytest.raises(duck.DuckAliasError) as exc:
        duck.create_alias("tok", session=session)
    assert "connection reset" in str(exc.value)


def test_duplicate_alias_is_retried() -> None:
    session = FakeSession(
        Resp(200, {"address": "same1"}), Resp(200, {"address": "fresh2"})
    )
    email = duck.create_alias(
        "tok", session=session, avoid={"same1@duck.com"}
    )
    assert email == "fresh2@duck.com"
    assert len(session.calls) == 2


def test_ledger_record_and_update(tmp_path) -> None:
    path = tmp_path / "duck.json"
    duck.record_alias("a@duck.com", note="first", path=path)
    duck.record_alias("b@duck.com", note="second", path=path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert [r["email"] for r in rows] == ["a@duck.com", "b@duck.com"]

    duck.update_alias("a@duck.com", sessionid="123", success=1, path=path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    row = next(r for r in rows if r["email"] == "a@duck.com")
    assert row["sessionid"] == "123" and row["success"] == 1
    assert row["note"] == "first"


def test_ledger_update_creates_missing_row(tmp_path) -> None:
    path = tmp_path / "duck.json"
    duck.update_alias("new@duck.com", success=1, path=path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert rows[0]["email"] == "new@duck.com"
    assert rows[0]["success"] == 1


def test_fill_js_embeds_alias_as_json_string() -> None:
    js = jf.fill_js("o'neil@duck.com")
    assert '"o\'neil@duck.com"' in js
    assert "'#email'" in js and "'#reenter_email'" in js


def test_resolve_email_explicit_wins(monkeypatch) -> None:
    monkeypatch.setenv(duck.TOKEN_ENV, "tok")
    email, is_alias = jf.resolve_email("fixed@example.com")
    assert (email, is_alias) == ("fixed@example.com", False)


def test_resolve_email_no_duck_uses_fixed(monkeypatch) -> None:
    monkeypatch.setenv(duck.TOKEN_ENV, "tok")
    email, is_alias = jf.resolve_email(None, no_duck=True)
    assert (email, is_alias) == (jf.EMAIL, False)


def test_resolve_email_generates_alias_with_token(monkeypatch) -> None:
    monkeypatch.setenv(duck.TOKEN_ENV, "tok")
    monkeypatch.setattr(duck, "create_alias", lambda: "abc@duck.com")
    seen: list[tuple] = []
    monkeypatch.setattr(
        duck, "record_alias", lambda *a, **k: seen.append((a, k))
    )
    email, is_alias = jf.resolve_email(None)
    assert (email, is_alias) == ("abc@duck.com", True)
    assert seen and seen[0][0] == ("abc@duck.com",)


def test_resolve_email_duck_flag_without_env(monkeypatch) -> None:
    monkeypatch.delenv(duck.TOKEN_ENV, raising=False)
    monkeypatch.setattr(duck, "create_alias", lambda: "forced@duck.com")
    monkeypatch.setattr(duck, "record_alias", lambda *a, **k: None)
    assert jf.resolve_email(None, duck=True) == ("forced@duck.com", True)
