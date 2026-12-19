"""SimpleLogin alias client: request shapes, errors, and ledger hygiene."""

from __future__ import annotations

import json

import pytest

from steamgen.mail import simplelogin as sl


class Resp:
    def __init__(self, status: int, payload) -> None:
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload) if not isinstance(payload, str) else payload

    def json(self):
        if isinstance(self._payload, str):
            raise ValueError("not json")
        return self._payload


class Session:
    def __init__(self, replies: list[Resp]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str, dict]] = []

    def _take(self, method: str, url: str, **kw) -> Resp:
        self.calls.append((method, url, kw))
        return self.replies.pop(0)

    def get(self, url, **kw):
        return self._take("GET", url, **kw)

    def post(self, url, **kw):
        return self._take("POST", url, **kw)


def test_random_alias_uses_authentication_header() -> None:
    sess = Session([Resp(200, {"email": "abc@slmail.me"})])
    email = sl.create_alias("KEY", session=sess, mode="uuid")
    assert email == "abc@slmail.me"
    method, url, kw = sess.calls[0]
    assert method == "POST" and url.endswith("/alias/random/new")
    assert kw["headers"]["Authentication"] == "KEY"
    assert kw["params"] == {"mode": "uuid"}


def test_custom_alias_uses_signed_suffix_and_mailboxes() -> None:
    sess = Session(
        [
            Resp(
                200,
                {
                    "can_create": True,
                    "suffixes": [
                        {"suffix": "@simplelogin.com", "signed-suffix": "sig", "is_premium": False},
                    ],
                    "mailboxes": [{"id": 7, "email": "me@realbox.tld"}],
                },
            ),
            Resp(200, {"email": "steam1@simplelogin.com"}),
        ]
    )
    email = sl.create_alias("KEY", prefix="steam1", session=sess)
    assert email == "steam1@simplelogin.com"
    body = sess.calls[1][2]["json"]
    assert body["alias_prefix"] == "steam1"
    assert body["signed_suffix"] == "sig"
    assert body["mailbox_ids"] == [7]


def test_free_cap_reports_cannot_create() -> None:
    sess = Session([Resp(200, {"can_create": False, "suffixes": []})])
    assert sl.can_create("KEY", session=sess) is False


def test_key_rejected_and_rate_limit_are_clear() -> None:
    with pytest.raises(sl.SimpleLoginError, match="401"):
        sl.create_alias("KEY", session=Session([Resp(401, "no")]))
    with pytest.raises(sl.SimpleLoginError, match="429"):
        sl.create_alias("KEY", session=Session([Resp(429, "slow down")]))


def test_unexpected_payload_is_rejected() -> None:
    with pytest.raises(sl.SimpleLoginError, match="unexpected"):
        sl.create_alias("KEY", session=Session([Resp(200, {"email": "nope"})]))


def test_record_alias_dedupes(tmp_path) -> None:
    ledger = tmp_path / "sl.json"
    sl.record_alias("a@slmail.me", note="first", path=ledger)
    sl.record_alias("a@slmail.me", note="second", path=ledger)
    rows = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(rows) == 1 and rows[0]["note"] == "second"
