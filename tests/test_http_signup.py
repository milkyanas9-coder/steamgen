"""Offline tests for the hybrid HTTP Steam signup helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from steamgen.steam import http_signup as hs


class FakeResponse:
    def __init__(self, status: int = 200, text: str = "", payload: Any = None) -> None:
        self.status_code = status
        self.text = text if payload is None else json.dumps(payload)
        self._payload = payload
        self.url = hs.JOIN_URL
        self.ok = status < 400

    def json(self) -> Any:
        if self._payload is not None:
            return self._payload
        return json.loads(self.text)


class FakeSession:
    """Minimal requests.Session stand-in with per-path responses."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []

    def _answer(self, method: str, url: str) -> FakeResponse:
        for key, value in self.routes.items():
            if key in url:
                return value(pop=None) if callable(value) else value
        return FakeResponse(404, "missing")

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self._answer("GET", url)

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self._answer("POST", url)


def test_extract_input_value_handles_attribute_order_and_entities() -> None:
    html = (
        '<form><input type="hidden" value="0" name="lt" id="lt">'
        '<input id="x" value="a&amp;b"></form>'
    )
    assert hs.extract_input_value(html, "lt") == "0"
    assert hs.extract_input_value(html, "x") == "a&b"
    assert hs.extract_input_value(html, "missing") is None


def test_creationid_from_link() -> None:
    link = (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=abc&creationid=12345"
    )
    assert hs.creationid_from_link(link) == "12345"
    assert hs.creationid_from_link("https://x/y") == ""


def test_session_copies_only_steam_cookies_and_sends_them() -> None:
    cookies = [
        {
            "name": "sessionid",
            "value": "sess",
            "domain": "store.steampowered.com",
            "path": "/",
            "secure": True,
            "httpOnly": False,
            "expires": -1,
        },
        {
            "name": "steamCountry",
            "value": "US%7Cabc",
            "domain": "store.steampowered.com",
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "expires": -1,
        },
        {
            "name": "__cf_bm",
            "value": "nope",
            "domain": ".hcaptcha.com",
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "expires": 2000000000,
        },
    ]
    session = hs.session_from_browser_cookies(
        cookies, user_agent="TestUA/1.0", languages=["en-US", "en"]
    )
    assert session.headers["User-Agent"] == "TestUA/1.0"
    assert session.headers["Accept-Language"] == "en-US, en"
    # Must ignore shell HTTP(S)_PROXY env vars so the HTTP egress IP matches the
    # isolated browser that generated the hCaptcha token.
    assert session.trust_env is False
    assert len(session.cookies) == 2
    prep = session.prepare_request(
        requests.Request("POST", hs.STORE + "/join/ajaxverifyemail")
    )
    cookie_header = prep.headers.get("Cookie", "")
    assert "sessionid=sess" in cookie_header
    assert "steamCountry=US%7Cabc" in cookie_header
    assert "__cf_bm" not in cookie_header
    prep_other = session.prepare_request(
        requests.Request("GET", "https://hcaptcha.com/")
    )
    assert "sessionid" not in prep_other.headers.get("Cookie", "")


def test_submit_ajaxverifyemail_posts_expected_form() -> None:
    session = FakeSession(
        {
            "/join/ajaxverifyemail": FakeResponse(
                200, payload={"success": 1, "sessionid": "creation-abc"}
            )
        }
    )
    result = hs.submit_ajaxverifyemail(
        session,
        email="a@example.com",
        token="P1_token",
        gid="gid-1",
        init_id="init-1",
        guest=0,
    )
    assert result["status"] == 200
    assert json.loads(result["body"])["success"] == 1
    call = session.calls[0]
    assert call["url"] == hs.STORE + "/join/ajaxverifyemail"
    assert call["data"] == {
        "email": "a@example.com",
        "captchagid": "gid-1",
        "captcha_text": "P1_token",
        "elang": "0",
        "init_id": "init-1",
        "guest": "0",
    }
    assert call["headers"]["X-Requested-With"] == "XMLHttpRequest"


def test_complete_signup_http_success_writes_credentials(tmp_path: Path) -> None:
    login_url = "https://store.steampowered.com/join/completesignup?l=english&creationid=cid-9"
    created_inputs: list[dict] = []
    checks = iter(
        [
            {"bAvailable": False, "rgSuggestions": ["taken_1", "taken_2"]},
            {"bAvailable": True},
        ]
    )

    class Session(FakeSession):
        def _answer(self, method: str, url: str) -> FakeResponse:
            if "newaccountverification" in url:
                return FakeResponse(200, "<p>verified</p>")
            if "completesignup" in url:
                return FakeResponse(
                    200,
                    '<form><input type="hidden" name="lt" id="lt" value="4"/>'
                    '<input id="accountname"></form>',
                )
            if "checkavail" in url:
                return FakeResponse(200, payload=next(checks))
            if "createaccount" in url:
                created_inputs.append(self.calls[-1]["data"])
                return FakeResponse(
                    200,
                    payload={
                        "bSuccess": True,
                        "steamid": "76561190000000042",
                        "refresh_token": "secret.jwt.token",
                    },
                )
            return FakeResponse(404, "missing")

    session = Session({})
    logs: list[str] = []
    link = (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=st&creationid=cid-9"
    )
    rc = hs.complete_signup_http(
        session,
        link=link,
        email="person@example.com",
        names=["taken_name", "free_name"],
        run_dir=tmp_path / "run",
        log=logs.append,
    )
    assert rc == 0
    creds = json.loads((tmp_path / "run" / "account_credentials.json").read_text("utf8"))
    assert creds["account_name"] == "free_name"
    assert creds["steamid"] == "76561190000000042"
    assert creds["account_created"] is True
    assert len(creds["password"]) == 20
    assert all(creds["password"] not in line for line in logs)

    result = json.loads((tmp_path / "run" / "account_result.json").read_text("utf8"))
    assert result["account"] == "free_name"
    assert result["steamid"] == "76561190000000042"
    assert "refresh_token" not in result["body"]

    assert len(created_inputs) == 1
    sent = created_inputs[0]
    assert sent["accountname"] == "free_name"
    assert sent["password"] == creds["password"]
    assert sent["lt"] == "4"
    assert sent["creation_sessionid"] == "cid-9"
    assert sent["count"] == "3"
    # The completed signup URL must have been requested with the creationid.
    assert any(login_url in c["url"] for c in session.calls if c["method"] == "GET")


def test_complete_signup_http_missing_form_returns_8(tmp_path: Path) -> None:
    session = FakeSession(
        {
            "newaccountverification": FakeResponse(200, "<p>ok</p>"),
            "completesignup": FakeResponse(200, "<p>not a form</p>"),
        }
    )
    link = (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=st&creationid=cid-1"
    )
    rc = hs.complete_signup_http(
        session,
        link=link,
        email="a@example.com",
        names=["free_name"],
        run_dir=tmp_path / "run",
        log=lambda _m: None,
    )
    assert rc == 8


def test_complete_signup_http_no_name_returns_3(tmp_path: Path) -> None:
    session = FakeSession(
        {
            "newaccountverification": FakeResponse(200, "<p>ok</p>"),
            "completesignup?": FakeResponse(
                200,
                '<input type="hidden" name="lt" id="lt" value="0">'
                '<input type="text" id="accountname">',
            ),
            "checkavail": FakeResponse(200, payload={"bAvailable": False}),
        }
    )
    link = (
        "https://store.steampowered.com/account/newaccountverification"
        "?stoken=st&creationid=cid-1"
    )
    rc = hs.complete_signup_http(
        session,
        link=link,
        email="a@example.com",
        names=["taken_name"],
        run_dir=tmp_path / "run",
        log=lambda _m: None,
    )
    assert rc == 3
    assert not (tmp_path / "run" / "account_credentials.json").exists()


def test_complete_signup_http_uses_server_name_suggestions(tmp_path: Path) -> None:
    checks = iter(
        [
            {"bAvailable": False, "rgSuggestions": ["suggested_free"]},
            {"bAvailable": True},
        ]
    )
    asked: list[str] = []

    class Session(FakeSession):
        def _answer(self, method: str, url: str) -> FakeResponse:
            if "newaccountverification" in url:
                return FakeResponse(200, "<p>verified</p>")
            if "completesignup" in url:
                return FakeResponse(
                    200,
                    '<input type="hidden" name="lt" id="lt" value="0">'
                    '<input id="accountname">',
                )
            if "checkavail" in url:
                asked.append(self.calls[-1]["data"]["accountname"])
                return FakeResponse(200, payload=next(checks))
            if "createaccount" in url:
                return FakeResponse(200, payload={"bSuccess": True, "steamid": "1"})
            return FakeResponse(404, "missing")

    rc = hs.complete_signup_http(
        Session({}),
        link=(
            "https://store.steampowered.com/account/newaccountverification"
            "?stoken=st&creationid=cid-2"
        ),
        email="a@example.com",
        names=["taken_name"],
        run_dir=tmp_path / "run",
        log=lambda _m: None,
    )
    assert rc == 0
    assert asked == ["taken_name", "suggested_free"]
    creds = json.loads((tmp_path / "run" / "account_credentials.json").read_text("utf8"))
    assert creds["account_name"] == "suggested_free"
