"""SmailPro / Sonjj API client: auth header, endpoints, Steam-link polling."""

from __future__ import annotations

import pytest

from steamgen.mail import smailpro as sp


class Resp:
    def __init__(self, status, payload) -> None:
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


class Session:
    """routes: list of (url-substring, Resp) or a callable(url) -> Resp."""

    def __init__(self, routes) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kw):
        self.calls.append((url, kw))
        if callable(self.routes):
            return self.routes(url)
        for part, reply in self.routes:
            if part in url:
                return reply
        return Resp(404, {"error": "not found"})


def test_config_resolution(monkeypatch, tmp_path) -> None:
    for name in (sp.KEY_ENV, *sp.KEY_ENV_ALIASES, sp.KEY_FILE_ENV):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(sp.SmailProError, match="no API key"):
        sp.config()
    monkeypatch.setenv(sp.KEY_ENV, "env-key")
    assert sp.config() == "env-key"
    assert sp.config("explicit") == "explicit"
    monkeypatch.delenv(sp.KEY_ENV, raising=False)
    monkeypatch.setenv(sp.KEY_ENV_ALIASES[0], "alias-key")
    assert sp.config() == "alias-key"
    monkeypatch.delenv(sp.KEY_ENV_ALIASES[0], raising=False)
    f = tmp_path / "smailpro.key"
    f.write_text("file-key\n", encoding="utf-8")
    monkeypatch.setenv(sp.KEY_FILE_ENV, str(f))
    assert sp.config() == "file-key"


def test_create_gmail_sends_key_and_type() -> None:
    sess = Session(
        [("/v1/temp_gmail/random", Resp(200, {"email": "a@gmail.com", "timestamp": 5, "type": "alias"}))]
    )
    out = sp.create_email("gmail", kind="alias", key="K", session=sess)
    assert out["email"] == "a@gmail.com"
    url, kw = sess.calls[0]
    assert url.startswith("https://app.sonjj.com/v1/temp_gmail/random?")
    assert "type=alias" in url
    assert kw["headers"]["X-Api-Key"] == "K"


def test_create_outlook_and_invalid_provider() -> None:
    sess = Session(
        [("/v1/temp_outlook/random", Resp(200, {"email": "a@outlook.com", "timestamp": 5, "type": "real"}))]
    )
    out = sp.create_email("outlook", kind="real", key="K", session=sess)
    assert out["email"] == "a@outlook.com"
    assert "type=real" in sess.calls[0][0]
    with pytest.raises(sp.SmailProError, match="unknown provider"):
        sp.create_email("yahoo", key="K", session=sess)


def test_create_rejects_unusable_payload() -> None:
    sess = Session([("/random", Resp(200, {"ok": False}))])
    with pytest.raises(sp.SmailProError, match="unexpected create"):
        sp.create_email("gmail", key="K", session=sess)


def test_list_inbox_accepts_dict_and_list() -> None:
    sess = Session(
        [("/inbox", Resp(200, {"messages": [{"mid": "1", "textSubject": "Hi"}]}))]
    )
    rows = sp.list_inbox("a@gmail.com", since=42, key="K", session=sess)
    assert rows == [{"mid": "1", "textSubject": "Hi"}]
    url, kw = sess.calls[0]
    assert "email=a%40gmail.com" in url and "timestamp=42" in url
    assert kw["headers"]["X-Api-Key"] == "K"

    sess2 = Session([("/inbox", Resp(200, [{"mid": "2"}]))])
    assert sp.list_inbox("a@gmail.com", key="K", session=sess2) == [{"mid": "2"}]


def test_get_message_endpoint() -> None:
    sess = Session([("/message", Resp(200, {"body": "<p>hello</p>"}))])
    msg = sp.get_message("a@gmail.com", "mid-1", key="K", session=sess)
    assert msg["body"] == "<p>hello</p>"
    url, _ = sess.calls[0]
    assert "/v1/temp_gmail/message?" in url and "mid=mid-1" in url


def test_http_error_raises() -> None:
    sess = Session([("/inbox", Resp(401, {"error": "unauthorized"}))])
    with pytest.raises(sp.SmailProError, match="401"):
        sp.list_inbox("a@gmail.com", key="bad", session=sess)


def test_steam_link_extracted_from_html_entities() -> None:
    msg = {
        "body": '<a href="https://store.steampowered.com/account/newaccountverification?stoken=abc&amp;creationid=9">go</a>'
    }
    assert (
        sp.steam_verification_link(msg)
        == "https://store.steampowered.com/account/newaccountverification?stoken=abc&creationid=9"
    )


def test_wait_finds_link_and_polls_until_message() -> None:
    state = {"polls": 0}

    def route(url: str):
        if "/inbox" in url:
            state["polls"] += 1
            if state["polls"] == 1:
                return Resp(200, {"messages": []})
            return Resp(
                200,
                {"messages": [{"mid": "m1", "textFrom": "Steam", "textSubject": "Verify"}]},
            )
        return Resp(
            200,
            {
                "body": "https://store.steampowered.com/account/newaccountverification?stoken=xyz&creationid=1"
            },
        )

    sess = Session(route)
    slept: list[float] = []
    link, seen = sp.wait_for_steam_link(
        "a@gmail.com", since=10, timeout=10, poll=3, key="K",
        session=sess, sleep=slept.append,
    )
    assert link == "https://store.steampowered.com/account/newaccountverification?stoken=xyz&creationid=1"
    assert [s["mid"] for s in seen] == ["m1"]
    assert len(slept) == 1 and slept[0] == 3
    # message body fetched once, inbox polled twice
    assert sum("/message?" in u for u, _ in sess.calls) == 1
    assert sum("/inbox?" in u for u, _ in sess.calls) == 2


def test_wait_timeout_without_link() -> None:
    sess = Session(
        [
            ("/inbox", Resp(200, {"messages": [{"mid": "m1", "textSubject": "Noise"}]})),
            ("/message", Resp(200, {"body": "<p>nothing</p>"})),
        ]
    )
    slept: list[float] = []
    link, seen = sp.wait_for_steam_link(
        "a@gmail.com", timeout=0, key="K", session=sess, sleep=slept.append
    )
    assert link is None and len(seen) == 1 and slept == []
