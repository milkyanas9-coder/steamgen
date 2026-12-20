"""Tests for the portable Chrome for Testing bootstrap."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from steamgen.riot import browser


def _make_chrome_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("chrome-win64/chrome.exe", b"MZ fake chrome")
        archive.writestr("chrome-win64/resources.pak", b"fake resources")
    return buffer.getvalue()


def test_chrome_for_testing_download_parses_stable_win64():
    payload = {
        "channels": {
            "Stable": {
                "version": "159.0.8154.59",
                "downloads": {
                    "chrome": [
                        {
                            "platform": "linux64",
                            "url": "https://storage.googleapis.com/linux.zip",
                        },
                        {
                            "platform": "win64",
                            "url": "https://storage.googleapis.com/chrome-win64.zip",
                        },
                    ]
                },
            }
        }
    }
    version, url = browser.chrome_for_testing_download(payload)
    assert version == "159.0.8154.59"
    assert url == "https://storage.googleapis.com/chrome-win64.zip"


def test_chrome_for_testing_download_rejects_untrusted_url():
    payload = {
        "channels": {
            "Stable": {
                "version": "1",
                "downloads": {
                    "chrome": [
                        {"platform": "win64", "url": "https://evil.example/chrome.zip"}
                    ]
                },
            }
        }
    }
    with pytest.raises(browser.BrowserBootstrapError):
        browser.chrome_for_testing_download(payload)


def test_safe_extract_zip_rejects_path_traversal(tmp_path):
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../evil.txt", b"bad")
    with pytest.raises(browser.BrowserBootstrapError):
        browser._safe_extract_zip(archive_path, tmp_path / "extract")
    assert not (tmp_path / "evil.txt").exists()


def test_install_portable_browser_downloads_extracts_and_marks(
    tmp_path, monkeypatch
):
    zip_bytes = _make_chrome_zip()
    payload = {
        "channels": {
            "Stable": {
                "version": "159.0.8154.59",
                "downloads": {
                    "chrome": [
                        {
                            "platform": "win64",
                            "url": "https://storage.googleapis.com/chrome-win64.zip",
                        }
                    ]
                },
            }
        }
    }

    monkeypatch.setattr(
        browser, "_read_url", lambda url, timeout=60.0: json.dumps(payload).encode()
    )

    def fake_download(url, destination, timeout=300.0):
        destination.write_bytes(zip_bytes)

    monkeypatch.setattr(browser, "_download_file", fake_download)
    logs = []
    exe = browser.install_portable_browser(tmp_path / "browser", log=logs.append)
    assert exe == tmp_path / "browser" / "chrome-win64" / "chrome.exe"
    assert exe.read_bytes() == b"MZ fake chrome"
    assert (exe.parent / "resources.pak").read_bytes() == b"fake resources"
    marker = json.loads((tmp_path / "browser" / "browser.json").read_text())
    assert marker["version"] == "159.0.8154.59"
    assert not list((tmp_path / "browser").glob(".install-*"))
    assert any("Installing portable Chrome" in line for line in logs)
    assert any("installed" in line for line in logs)


def test_configure_profile_merges_settings_and_preserves_state(tmp_path):
    profile = tmp_path / "profile"
    default = profile / "Default"
    default.mkdir(parents=True)
    (default / "Preferences").write_text(
        json.dumps(
            {
                "profile": {"info_cache": {"Default": {"name": "Person 1"}}},
                "custom_keep": True,
            }
        ),
        encoding="utf-8",
    )
    (profile / "Local State").write_text(
        json.dumps({"os_crypt": {"encrypted_key": "keep-me"}}),
        encoding="utf-8",
    )
    cookie = default / "Network" / "Cookies"
    cookie.parent.mkdir(parents=True)
    cookie.write_bytes(b"cookie-db")

    browser.configure_profile(profile)

    prefs = json.loads((default / "Preferences").read_text(encoding="utf-8"))
    assert prefs["custom_keep"] is True
    assert prefs["profile"]["info_cache"]["Default"]["name"] == "Person 1"
    assert prefs["profile"]["password_manager_enabled"] is False
    assert prefs["translate"]["enabled"] is False
    assert prefs["credentials_enable_service"] is False
    local_state = json.loads((profile / "Local State").read_text(encoding="utf-8"))
    assert local_state["os_crypt"]["encrypted_key"] == "keep-me"
    assert local_state["user_experience_metrics"]["reporting_enabled"] is False
    assert cookie.read_bytes() == b"cookie-db"


def test_configure_profile_recovers_from_invalid_json(tmp_path):
    profile = tmp_path / "profile"
    default = profile / "Default"
    default.mkdir(parents=True)
    (default / "Preferences").write_text("not json", encoding="utf-8")
    browser.configure_profile(profile)
    prefs = json.loads((default / "Preferences").read_text(encoding="utf-8"))
    assert prefs["translate"]["enabled"] is False


def test_resolve_chrome_path_prefers_existing_portable(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("STEAMGEN_CHROME_PATH", raising=False)
    root = tmp_path / "browser"
    exe = root / "chrome-win64" / "chrome.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"exe")
    assert browser.resolve_chrome_path(root=root, log=None) == str(exe)


def test_resolve_chrome_path_honors_env_override(tmp_path, monkeypatch):
    override = tmp_path / "custom.exe"
    override.write_bytes(b"exe")
    monkeypatch.setenv("STEAMGEN_CHROME_PATH", str(override))
    assert browser.resolve_chrome_path(root=tmp_path / "unused", log=None) == str(
        override
    )


def test_resolve_chrome_path_falls_back_to_system_chrome(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("STEAMGEN_CHROME_PATH", raising=False)
    system = tmp_path / "system-chrome.exe"
    system.write_bytes(b"exe")

    def fail_install(*args, **kwargs):
        raise browser.BrowserBootstrapError("offline")

    monkeypatch.setattr(browser, "install_portable_browser", fail_install)
    monkeypatch.setattr(browser, "find_system_chrome", lambda: system)
    logs = []
    assert browser.resolve_chrome_path(root=tmp_path / "browser", log=logs.append) == str(
        system
    )
    assert any("falling back" in line.lower() for line in logs)


def test_resolve_chrome_path_raises_when_no_browser(tmp_path, monkeypatch):
    monkeypatch.delenv("STEAMGEN_CHROME_PATH", raising=False)

    def fail_install(*args, **kwargs):
        raise browser.BrowserBootstrapError("offline")

    monkeypatch.setattr(browser, "install_portable_browser", fail_install)
    monkeypatch.setattr(browser, "find_system_chrome", lambda: None)
    with pytest.raises(browser.BrowserBootstrapError):
        browser.resolve_chrome_path(root=tmp_path / "browser", log=None)
