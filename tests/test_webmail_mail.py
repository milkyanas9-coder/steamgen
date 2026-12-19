"""Cloudflare Worker webmail client: auth, filters, Steam-link polling."""

from __future__ import annotations

import pytest

from steamgen.mail import webmail as wm


class Resp:
    def __init__(self, status, payload) -> None:
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


class Session:
    """routes: list of (METHOD, url-substring, Resp); first match wins."""

    def __init__(self, routes) -> None:
        self.routes = list(routes)
        self.calls: list[tuple[str, str, dict]] = []

    def request(self, method: str, url: str, **kw):
        self.calls.append((method, url, kw))
        for m, part, reply in self.routes:
            if m == method and part in url:
                return reply
        return Resp(404, {"error": "not found"})

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post(self, url, **kw):
        return self.request("POST", url, **kw)


def _msg(mid, *, to="a@x.tld", subject="Verify", text="", html=""):
    return {
        "id": mid,
        "message": {
            "id": mid,
            "to_addr": to,
            "from_addr": "noreply@steampowered.com",
            "subject": subject,
            "text_body": text,
            "html_body": html,
        },
    }


def test_config_requires_base_and_token(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(wm.BASE_ENV, raising=False)
    monkeypatch.delenv(wm.TOKEN_ENV, raising=False)
    monkeypatch.setattr(wm, "_LOCAL_VARS", tmp_path / "missing.vars")
    with pytest.raises(wm.WebmailError, match="no webmail URL"):
        wm.config()
    with pytest.raises(wm.WebmailError, match="no webmail token"):
        wm.config("https://w.example")


def test_config_reads_dev_vars_fallback(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(wm.BASE_ENV, raising=False)
    monkeypatch.delenv(wm.TOKEN_ENV, raising=False)
    f = tmp_path / ".dev.vars"
    f.write_text("API_TOKEN=secret\nWEBMAIL_BASE=https://w.example/\n", encoding="utf-8")
    monkeypatch.setattr(wm, "_LOCAL_VARS", f)
    assert wm.config() == ("https://w.example", "secret")


def test_list_messages_sends_auth_and_filters() -> None:
    sess = Session([("GET", "/api/messages?", Resp(200, {"messages": [{"id": 1}]}))])
    rows = wm.list_messages(
        base="https://w.example/", token="Bearer T", q="steam", limit=999, before=5, session=sess
    )
    assert rows == [{"id": 1}]
    method, url, kw = sess.calls[0]
    assert method == "GET" and kw["headers"]["Authorization"] == "Bearer T"
    assert "folder=inbox" in url and "limit=200" in url and "q=steam" in url and "before=5" in url


def test_health_is_unauthenticated() -> None:
    sess = Session([("GET", "/health", Resp(200, {"ok": True}))])
    assert wm.health("https://w.example", session=sess) == {"ok": True}
    assert "Authorization" not in sess.calls[0][2].get("headers", {})


def test_http_error_raises() -> None:
    sess = Session([("GET", "/api/messages", Resp(401, {"error": "unauthorized"}))])
    with pytest.raises(wm.WebmailError, match="401"):
        wm.list_messages(base="https://w.example", token="bad", session=sess)


def test_steam_link_extracted_from_html_with_entities() -> None:
    msg = _msg(
        1,
        html='<a href="https://store.steampowered.com/join/completesignup/?a=1&amp;b=2">go</a>',
    )["message"]
    link = wm.steam_verification_link(msg)
    assert link == "https://store.steampowered.com/join/completesignup/?a=1&b=2"


def test_wait_filters_to_addr_and_finds_link() -> None:
    sess = Session(
        [
            ("POST", "/api/sync", Resp(200, {"ok": True})),
            (
                "GET",
                "/api/messages?",
                Resp(
                    200,
                    {
                        "messages": [
                            {"id": 1, "to_addr": "other@x.tld", "subject": "noise"},
                            {"id": 2, "to_addr": "ours@x.tld", "subject": "Verify"},
                        ]
                    },
                ),
            ),
            ("GET", "/api/messages/1", Resp(200, _msg(1, to="other@x.tld", text="https://evil.example/verify"))),
            (
                "GET",
                "/api/messages/2",
                Resp(
                    200,
                    _msg(
                        2,
                        to="ours@x.tld",
                        text="https://store.steampowered.com/join/completesignup/?stoken=abc",
                    ),
                ),
            ),
        ]
    )
    link, seen = wm.wait_for_steam_link(
        base="https://w.example", token="T", to_addr="ours@x.tld", timeout=0, session=sess
    )
    assert link == "https://store.steampowered.com/join/completesignup/?stoken=abc"
    assert [s["id"] for s in seen] == ["2"]
    assert any(c[0] == "POST" and "/api/sync" in c[1] for c in sess.calls)


def test_wait_times_out_without_link() -> None:
    sess = Session(
        [
            ("POST", "/api/sync", Resp(200, {"ok": True})),
            ("GET", "/api/messages?", Resp(200, {"messages": [{"id": 1, "to_addr": "a@x.tld"}]})),
            ("GET", "/api/messages/1", Resp(200, _msg(1, text="nothing here"))),
        ]
    )
    slept: list[float] = []
    link, seen = wm.wait_for_steam_link(
        base="https://w.example", token="T", timeout=0, session=sess, sleep=slept.append
    )
    assert link is None and len(seen) == 1 and slept == []
