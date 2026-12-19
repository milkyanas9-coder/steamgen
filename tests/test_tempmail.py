"""Offline tests for the mail.tm client (fake HTTP only)."""

from __future__ import annotations

import json

import pytest

import steamgen.mail.tempmail as tm


class Resp:
    def __init__(self, status: int = 200, payload=None, text: str = "") -> None:
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, routes: dict) -> None:
        self.routes = {key: list(value) for key, value in routes.items()}
        self.calls: list[dict] = []

    def _do(self, method, url, headers=None, timeout=None, json=None):  # noqa: ANN001
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": headers or {},
                "timeout": timeout,
                "json": json,
            }
        )
        queue = self.routes.get((method, url))
        if not queue:
            raise AssertionError(f"unexpected {method.upper()} {url}")
        return queue.pop(0)

    def get(self, url, headers=None, timeout=None, **kwargs):  # noqa: ANN001
        return self._do("get", url, headers, timeout)

    def post(self, url, headers=None, timeout=None, json=None, **kwargs):  # noqa: ANN001
        return self._do("post", url, headers, timeout, json)


def _domain_payload(*domains: str) -> dict:
    return {
        "hydra:member": [
            {
                "domain": name,
                "isActive": True,
                "isPrivate": False,
            }
            for name in domains
        ]
    }


def test_available_domains_filters_private_and_inactive() -> None:
    session = FakeSession(
        {
            ("get", f"{tm.API}/domains"): [
                Resp(
                    200,
                    {
                        "hydra:member": [
                            {"domain": "public.test", "isActive": True, "isPrivate": False},
                            {"domain": "hidden.test", "isActive": True, "isPrivate": True},
                            {"domain": "dead.test", "isActive": False, "isPrivate": False},
                        ]
                    },
                )
            ]
        }
    )
    assert tm.available_domains(session=session) == ["public.test"]


def test_create_inbox_request_contract() -> None:
    session = FakeSession(
        {
            ("get", f"{tm.API}/domains"): [Resp(200, _domain_payload("euploading.com"))],
            ("post", f"{tm.API}/accounts"): [Resp(201, {"address": "x@euploading.com"})],
            ("post", f"{tm.API}/token"): [Resp(200, {"token": "tok", "id": "acc-1"})],
        }
    )

    inbox = tm.create_inbox(prefix="steam", password="pw", session=session)

    assert inbox.domain == "euploading.com"
    assert inbox.address.endswith("@euploading.com")
    assert inbox.address.startswith("steam")
    assert (inbox.token, inbox.id, inbox.password) == ("tok", "acc-1", "pw")
    assert [call["method"] for call in session.calls] == ["get", "post", "post"]
    account = session.calls[1]["json"]
    assert account == {"address": inbox.address, "password": "pw"}
    token = session.calls[2]["json"]
    assert token == {"address": inbox.address, "password": "pw"}


def test_create_inbox_retries_reserved_local_part() -> None:
    rejected = {
        "violations": [
            {"propertyPath": "address", "message": 'The username "steam1234" is not valid.'}
        ]
    }
    session = FakeSession(
        {
            ("get", f"{tm.API}/domains"): [Resp(200, _domain_payload("euploading.com"))],
            ("post", f"{tm.API}/accounts"): [
                Resp(422, rejected, "username is not valid"),
                Resp(201, {"address": "ok@euploading.com"}),
            ],
            ("post", f"{tm.API}/token"): [Resp(200, {"token": "t", "id": "i"})],
        }
    )

    inbox = tm.create_inbox(prefix="steam", password="pw", session=session)

    first = session.calls[1]["json"]["address"]
    second = session.calls[2]["json"]["address"]
    assert first.startswith("steam")
    assert not second.startswith("steam")
    assert second == inbox.address


def test_create_inbox_without_domains_fails() -> None:
    session = FakeSession({("get", f"{tm.API}/domains"): [Resp(200, {"hydra:member": []})]})
    with pytest.raises(tm.TempMailError, match="no active public domains"):
        tm.create_inbox(session=session)


def test_http_error_is_wrapped() -> None:
    session = FakeSession(
        {("get", f"{tm.API}/domains"): [Resp(429, {}, "Too Many Requests")]}
    )
    with pytest.raises(tm.TempMailError) as exc:
        tm.available_domains(session=session)
    assert "429" in str(exc.value)


def test_login_returns_token_and_domain() -> None:
    session = FakeSession(
        {("post", f"{tm.API}/token"): [Resp(200, {"token": "t2", "id": "i2"})]}
    )
    inbox = tm.login("x@y.test", "pw", session=session)
    assert (inbox.token, inbox.id, inbox.domain) == ("t2", "i2", "y.test")
    assert session.calls[0]["json"] == {"address": "x@y.test", "password": "pw"}


def test_messages_and_message_use_bearer_token() -> None:
    session = FakeSession(
        {
            ("get", f"{tm.API}/messages"): [
                Resp(200, {"hydra:member": [{"id": "m1", "subject": "hi"}]})
            ],
            ("get", f"{tm.API}/messages/m1"): [Resp(200, {"subject": "hi", "text": "body"})],
        }
    )
    rows = tm.messages("tok", session=session)
    full = tm.message("tok", "m1", session=session)
    assert rows == [{"id": "m1", "subject": "hi"}]
    assert full["text"] == "body"
    assert session.calls[0]["headers"]["Authorization"] == "Bearer tok"
    assert session.calls[1]["headers"]["Authorization"] == "Bearer tok"


def test_extract_links_unescapes_html_entities() -> None:
    msg = {
        "html": [
            '<a href="https://store.steampowered.com/join/completesignup'
            '?creationid=1&amp;token=abc">go</a>'
        ]
    }
    assert tm.extract_links(msg) == [
        "https://store.steampowered.com/join/completesignup?creationid=1&token=abc"
    ]


def test_steam_link_prefers_completesignup() -> None:
    msg = {
        "text": "unsubscribe https://steamcommunity.com/x "
        "verify https://store.steampowered.com/join/completesignup?creationid=9"
    }
    assert (
        tm.steam_verification_link(msg)
        == "https://store.steampowered.com/join/completesignup?creationid=9"
    )


def test_wait_for_steam_link_finds_message() -> None:
    session = FakeSession(
        {
            ("get", f"{tm.API}/messages"): [
                Resp(200, {"hydra:member": [{"id": "m1", "subject": "Steam"}]})
            ],
            ("get", f"{tm.API}/messages/m1"): [
                Resp(
                    200,
                    {
                        "subject": "New Steam Account Email Verification",
                        "from": {"address": "noreply@steampowered.com"},
                        "text": "https://store.steampowered.com/join/completesignup?creationid=9",
                    },
                )
            ],
        }
    )
    link, seen = tm.wait_for_steam_link("tok", timeout=0, session=session)
    assert link == "https://store.steampowered.com/join/completesignup?creationid=9"
    assert seen[0]["id"] == "m1"
    assert seen[0]["subject"] == "New Steam Account Email Verification"


def test_wait_for_steam_link_empty_inbox_times_out() -> None:
    session = FakeSession(
        {("get", f"{tm.API}/messages"): [Resp(200, {"hydra:member": []})]}
    )
    link, seen = tm.wait_for_steam_link("tok", timeout=0, session=session)
    assert link is None
    assert seen == []


def test_record_inbox_upserts(tmp_path) -> None:
    path = tmp_path / "inboxes.json"
    first = tm.Inbox(address="a@duck.test", password="p1", domain="duck.test")
    second = tm.Inbox(address="b@duck.test", password="p2", domain="duck.test")
    tm.record_inbox(first, path=path, note="one")
    tm.record_inbox(second, path=path)
    tm.record_inbox(first, path=path, note="one-updated")

    rows = json.loads(path.read_text(encoding="utf-8"))
    assert [row["address"] for row in rows] == ["b@duck.test", "a@duck.test"]
    assert rows[-1]["note"] == "one-updated"


def test_inbox_from_ledger_missing_raises(tmp_path) -> None:
    with pytest.raises(tm.TempMailError):
        tm.inbox_from_ledger("nope@x.test", path=tmp_path / "missing.json")
