"""SmailPro web automation: address parsing, DB entry choice, link polling."""

from __future__ import annotations

import json

import steamgen.mail.smailpro_web as spw
from steamgen.mail.smailpro_web import (
    SmailProWebInbox,
    parse_addresses,
    select_email_entry,
    steam_link_from_html,
)


def test_parse_addresses_skips_site_placeholder() -> None:
    text = "random@gmail.com e.g., random@gmail.com-2 isobelhamilto.n7.093.4@gmail.com RANDOM@gmail.com"
    assert parse_addresses(text) == ["isobelhamilto.n7.093.4@gmail.com"]


def test_select_email_entry_prefers_newest_and_matches_address() -> None:
    rows = [
        {"address": "old@gmail.com", "timestamp": 10, "key": "k1"},
        {"address": "new@gmail.com", "timestamp": 20, "key": "k2"},
        {"address": "nokey@gmail.com", "timestamp": 30, "key": ""},
    ]
    picked = select_email_entry(rows)
    assert picked and picked["address"] == "new@gmail.com"
    assert select_email_entry(rows)["key"] == "k2"
    assert select_email_entry(rows, "old@gmail.com")["key"] == "k1"
    assert select_email_entry(rows, "missing@gmail.com") is None


def test_steam_link_from_html_including_entities_and_redirect() -> None:
    html = (
        '<p>Verify</p><a href="https://store.steampowered.com/account/'
        'newaccountverification?stoken=abc&amp;creationid=42">link</a>'
    )
    assert steam_link_from_html(html) == (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=abc&creationid=42"
    )
    assert steam_link_from_html("<p>nothing here</p>") is None


def _turnstile_snapshot(src: str | None = None) -> dict:
    src = src or (
        "https://challenges.cloudflare.com/cdn-cgi/challenge-platform/h/g/"
        "turnstile/f/av0/rch/abc/auto/fbE/api/normal?lang=auto"
    )
    strings = [
        "IFRAME",
        "src",
        src,
        "title",
        "Widget containing a Cloudflare security challenge",
        "style",
        "width: 300px; height: 65px;",
    ]
    return {
        "strings": strings,
        "documents": [
            {
                "nodes": {
                    "nodeName": [0],
                    "attributes": [[1, 2, 3, 4, 5, 6]],
                },
                "layout": {
                    "nodeIndex": [0],
                    "bounds": [[16.0, 248.21875, 300.0, 65.0]],
                },
            }
        ],
    }


def test_turnstile_iframe_rect_parses_dom_snapshot() -> None:
    assert spw._turnstile_iframe_rect(_turnstile_snapshot()) == [
        16.0, 248.21875, 300.0, 65.0
    ]
    assert spw._turnstile_iframe_rect(
        _turnstile_snapshot("https://example.com/not-a-widget")
    ) is None
    assert spw._turnstile_iframe_rect({"strings": [], "documents": []}) is None


def test_click_turnstile_checkbox_uses_cdp_input_only() -> None:
    class FakeCDP:
        events: list[dict] = []

        def __init__(self, snapshot: dict) -> None:
            self.snapshot = snapshot
            self.calls: list[tuple[str, dict, dict]] = []

        def send(self, method: str, params: dict | None = None, **kwargs: object) -> dict:
            self.calls.append((method, params or {}, dict(kwargs)))
            if method == "DOMSnapshot.captureSnapshot":
                return self.snapshot
            return {}

    inbox = SmailProWebInbox(log=lambda _m: None)
    fake = FakeCDP(_turnstile_snapshot())
    inbox.cdp = fake  # type: ignore[assignment]
    assert inbox._click_turnstile_checkbox() is True
    input_calls = [c for c in fake.calls if c[0] == "Input.dispatchMouseEvent"]
    assert [c[1]["type"] for c in input_calls] == [
        "mouseMoved", "mousePressed", "mouseReleased"
    ]
    assert input_calls[1][1]["x"] == 36.0
    assert abs(input_calls[1][1]["y"] - 280.71875) < 1e-6
    assert all(c[1]["button"] == "left" for c in input_calls)

    fake_missing = FakeCDP(
        _turnstile_snapshot("https://example.com/not-a-widget")
    )
    inbox.cdp = fake_missing  # type: ignore[assignment]
    assert inbox._click_turnstile_checkbox() is False
    assert not [
        c for c in fake_missing.calls if c[0] == "Input.dispatchMouseEvent"
    ]


def test_wait_for_steam_link_opens_only_new_messages() -> None:
    class FakeInbox(SmailProWebInbox):
        def __init__(self) -> None:
            super().__init__(log=lambda _m: None)
            self.bodies: list[str] = []
            self.polls = 0

        def inbox_snapshot(self) -> dict:
            self.polls += 1
            msgs = [{"mid": "m1", "textFrom": "noise", "textSubject": "hello"}]
            if self.polls >= 2:
                msgs.append({"mid": "m2", "textFrom": "Steam", "textSubject": "Verify"})
            return {"address": "a@gmail.com", "messages": msgs}

        def _read_message_body(self, mid: str) -> str:
            self.bodies.append(mid)
            if mid == "m2":
                return ('<a href="https://store.steampowered.com/account/'
                        'newaccountverification?stoken=t&creationid=7">v</a>')
            return "<p>no link</p>"

    now = {"t": 0.0}
    def sleep(s: float) -> None:
        now["t"] += s

    inbox = FakeInbox()
    link, seen = inbox.wait_for_steam_link(
        timeout=30, poll=5, sleep=sleep, clock=lambda: now["t"]
    )
    assert link == (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=t&creationid=7"
    )
    assert [s["mid"] for s in seen] == ["m1", "m2"]
    assert inbox.bodies == ["m1", "m2"]
    assert inbox.polls == 2
    assert now["t"] == 5


def test_inbox_snapshot_http_uses_plain_http() -> None:
    calls: list[tuple[str, str, dict]] = []

    class Resp:
        def __init__(self, payload: object, status: int = 200) -> None:
            self._payload = payload
            self.status_code = status
            self.ok = status < 400
            self.text = json.dumps(payload)

        def json(self) -> object:
            return self._payload

    class Sess:
        def post(self, url: str, **kwargs: object) -> Resp:
            calls.append(("POST", url, kwargs))
            return Resp([{"payload": "p1"}])

        def get(self, url: str, **kwargs: object) -> Resp:
            calls.append(("GET", url, kwargs))
            return Resp({"messages": [{"mid": "m1", "textFrom": "Steam"}]})

        def close(self) -> None:
            pass

    inbox = SmailProWebInbox(
        address="a@gmail.com", timestamp=12, key="k", log=lambda _m: None
    )
    inbox._http_poll_session = lambda: Sess()  # type: ignore[method-assign]
    snap = inbox.inbox_snapshot_http()
    assert snap["messages"][0]["mid"] == "m1"
    assert calls[0][1] == "https://smailpro.com/app/inbox"
    assert calls[0][2]["json"] == [
        {"address": "a@gmail.com", "timestamp": 12, "key": "k"}
    ]
    assert calls[1][1].startswith("https://api.sonjj.com/v1/temp_gmail/inbox")
    assert calls[1][2]["params"] == {"payload": "p1"}


def test_wait_for_steam_link_can_poll_over_http() -> None:
    class FakeInbox(SmailProWebInbox):
        def __init__(self) -> None:
            super().__init__(log=lambda _m: None)
            self.http_polls = 0

        def inbox_snapshot_http(self) -> dict:
            self.http_polls += 1
            msgs = [{"mid": "m1"}]
            if self.http_polls >= 2:
                msgs.append({"mid": "m2", "textFrom": "Steam"})
            return {"messages": msgs}

        def inbox_snapshot(self) -> dict:
            raise AssertionError("page snapshot should not be used in http mode")

        def _read_message_body(self, mid: str) -> str:
            if mid == "m1":
                return "<p>no link</p>"
            return (
                '<a href="https://store.steampowered.com/account/'
                'newaccountverification?stoken=t&creationid=8">v</a>'
            )

    now = {"t": 0.0}

    def sleep(seconds: float) -> None:
        now["t"] += seconds

    inbox = FakeInbox()
    link, seen = inbox.wait_for_steam_link(
        timeout=30,
        poll=5,
        use_http_poll=True,
        sleep=sleep,
        clock=lambda: now["t"],
    )
    assert link is not None and "creationid=8" in link
    assert inbox.http_polls == 2
    assert [s["mid"] for s in seen] == ["m1", "m2"]
    assert now["t"] == 5


def test_wait_for_steam_link_timeout() -> None:
    class EmptyInbox(SmailProWebInbox):
        def __init__(self) -> None:
            super().__init__(log=lambda _m: None)

        def inbox_snapshot(self) -> dict:
            return {"address": "a@gmail.com", "messages": []}

    link, seen = SmailProWebInbox.wait_for_steam_link(
        EmptyInbox(), timeout=0, clock=lambda: 0.0, sleep=lambda _s: None
    )
    assert link is None and seen == []


def test_wait_for_steam_link_reconnects_after_snapshot_error() -> None:
    class FlakyInbox(SmailProWebInbox):
        def __init__(self) -> None:
            super().__init__(log=lambda _m: None)
            self.polls = 0
            self.reconnects = 0

        def inbox_snapshot(self) -> dict:
            self.polls += 1
            if self.polls == 1:
                raise ConnectionError("keepalive ping timeout")
            return {"address": "a@gmail.com",
                    "messages": [{"mid": "m1", "textFrom": "Steam"}]}

        def _read_message_body(self, mid: str) -> str:
            return ('<a href="https://store.steampowered.com/account/'
                    'newaccountverification?stoken=t&creationid=7">v</a>')

        def _reconnect(self) -> bool:
            self.reconnects += 1
            return True

    now = {"t": 0.0}

    def sleep(s: float) -> None:
        now["t"] += s

    inbox = FlakyInbox()
    link, seen = inbox.wait_for_steam_link(
        timeout=30, poll=2, sleep=sleep, clock=lambda: now["t"]
    )
    assert link and "creationid=7" in link
    assert inbox.reconnects == 1 and inbox.polls == 2
    assert [s["mid"] for s in seen] == ["m1"]


def test_wait_for_steam_link_retries_message_after_read_failure() -> None:
    class RetryInbox(SmailProWebInbox):
        def __init__(self) -> None:
            super().__init__(log=lambda _m: None)
            self.reads = 0

        def inbox_snapshot(self) -> dict:
            return {"address": "a@gmail.com",
                    "messages": [{"mid": "m1", "textFrom": "Steam"}]}

        def _read_message_body(self, mid: str) -> str:
            self.reads += 1
            if self.reads == 1:
                raise RuntimeError("captcha timeout")
            return ('<a href="https://store.steampowered.com/account/'
                    'newaccountverification?stoken=t&creationid=9">v</a>')

    now = {"t": 0.0}

    def sleep(s: float) -> None:
        now["t"] += s

    inbox = RetryInbox()
    link, seen = inbox.wait_for_steam_link(
        timeout=30, poll=1, sleep=sleep, clock=lambda: now["t"]
    )
    assert link and "creationid=9" in link
    assert inbox.reads == 2
    assert len(seen) == 1


def test_steam_link_from_html_handles_escaped_and_redirected_bodies() -> None:
    escaped = (
        '{"body":"<a href=\\"https:\\/\\/store.steampowered.com\\/account\\/'
        'newaccountverification?stoken=abc\\u0026creationid=5\\">v</a>"}'
    )
    assert steam_link_from_html(escaped) == (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=abc&creationid=5"
    )
    wrapped = (
        "https://click.example.com/r?url=https%3A%2F%2Fstore.steampowered.com"
        "%2Faccount%2Fnewaccountverification%3Fstoken%3Dz%26creationid%3D9"
    )
    assert steam_link_from_html(wrapped) == (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=z&creationid=9"
    )


def test_wait_for_steam_link_retries_steam_message_without_link() -> None:
    class RetrySteamInbox(SmailProWebInbox):
        def __init__(self) -> None:
            super().__init__(log=lambda _m: None)
            self.reads = 0

        def inbox_snapshot(self) -> dict:
            return {
                "address": "a@gmail.com",
                "messages": [
                    {
                        "mid": "m1",
                        "textFrom": "Steam ",
                        "textSubject": "New Steam Account Email Verification",
                    }
                ],
            }

        def _read_message_body(self, mid: str) -> str:
            self.reads += 1
            if self.reads == 1:
                return "<p>message body not ready</p>"
            return (
                '<a href="https://store.steampowered.com/account/'
                'newaccountverification?stoken=t&creationid=11">v</a>'
            )

    now = {"t": 0.0}

    def sleep(seconds: float) -> None:
        now["t"] += seconds

    inbox = RetrySteamInbox()
    link, seen = inbox.wait_for_steam_link(
        timeout=30, poll=5, sleep=sleep, clock=lambda: now["t"]
    )
    assert link and "creationid=11" in link
    assert inbox.reads == 2
    assert len(seen) == 1 and seen[0]["mid"] == "m1"


def test_message_captcha_clicks_interactive_widget(monkeypatch) -> None:
    logs: list[str] = []
    inbox = SmailProWebInbox(log=logs.append)
    inbox.cdp = object()  # type: ignore[assignment]
    states = [
        json.dumps({"pending": True}),
        json.dumps({"pending": True}),
        json.dumps({"token": "tok-123"}),
    ]
    clicks: list[int] = []
    inbox._eval = lambda expr, timeout=40.0: states.pop(0)  # type: ignore[method-assign]
    inbox._click_turnstile_checkbox = (  # type: ignore[method-assign]
        lambda: clicks.append(1) or True
    )
    ticks = iter([0.0, 0.0, 0.5, 1.5, 1.6])
    monkeypatch.setattr(spw.time, "sleep", lambda _s: None)
    monkeypatch.setattr(spw.time, "monotonic", lambda: next(ticks, 9.0))
    assert inbox._message_captcha_token(timeout=5.0) == "tok-123"
    assert clicks == [1]
    assert any("clicked Turnstile checkbox for message" in m for m in logs)


def test_ledger_persists_and_dedupes_by_email(monkeypatch, tmp_path) -> None:
    ledger = tmp_path / "mailboxes.json"
    monkeypatch.setattr(spw, "LEDGER", ledger)

    spw._save_ledger({"email": "a@gmail.com", "timestamp": 1, "key": "k1"})
    spw._save_ledger({"email": "b@gmail.com", "timestamp": 2, "key": "k2"})
    spw._save_ledger({"email": "a@gmail.com", "timestamp": 1, "key": "k1-new"})

    import json
    rows = json.loads(ledger.read_text(encoding="utf8"))
    assert [r["email"] for r in rows] == ["b@gmail.com", "a@gmail.com"]
    assert next(r for r in rows if r["email"] == "a@gmail.com")["key"] == "k1-new"


def test_ledger_concurrent_writes_keep_all_rows(monkeypatch, tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    ledger = tmp_path / "mailboxes.json"
    monkeypatch.setattr(spw, "LEDGER", ledger)

    def save(i: int) -> None:
        spw._save_ledger({"email": f"u{i}@gmail.com", "timestamp": i, "key": f"k{i}"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(save, range(24)))

    rows = json.loads(ledger.read_text(encoding="utf8"))
    assert len(rows) == 24
    assert {r["email"] for r in rows} == {f"u{i}@gmail.com" for i in range(24)}


def test_free_port_is_unique_across_parallel_callers() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from steamgen.netports import free_port, release_port

    with ThreadPoolExecutor(max_workers=8) as pool:
        ports = list(pool.map(lambda _i: free_port(), range(16)))
    assert len(set(ports)) == 16
    for port in ports:
        release_port(port)
