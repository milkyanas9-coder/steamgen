"""Tests for the credentials-file CLI launcher (no file picker/Chrome needed)."""

from __future__ import annotations

import io
import os

from steamgen.riot import launcher as cli


def test_parse_credentials_keyed_formats():
    assert cli.parse_credentials_text(
        "RIOT_USER=alice@example.com\nRIOT_PASS=s3cret!\n"
    ) == ("alice@example.com", "s3cret!")
    assert cli.parse_credentials_text(
        "# comment\n\nusername: bob\npassword: hunter2\n"
    ) == ("bob", "hunter2")
    assert cli.parse_credentials_text(
        "  RIOT_PASS = pass word  \nRIOT_USER = carol\n"
    ) == ("carol", "pass word")


def test_parse_credentials_plain_two_line_format():
    assert cli.parse_credentials_text("dave\np@ss=word:with:colons\n") == (
        "dave",
        "p@ss=word:with:colons",
    )
    assert cli.parse_credentials_text("\n# my account\nerin\nplainpass\n\n") == (
        "erin",
        "plainpass",
    )


def test_parse_credentials_rejects_bad_files_without_echoing_values():
    cases = [
        "",
        "\n# only comment\n",
        "only-one-line",
        "a\nb\nc\n",
        "RIOT_USER=someone-only\n",
        "RIOT_PASS=secret-only\n",
        "RIOT_USER=\nRIOT_PASS=secret-only\n",
    ]
    for text in cases:
        try:
            cli.parse_credentials_text(text)
        except ValueError as exc:
            message = str(exc)
            assert "secret-only" not in message
            assert "someone-only" not in message
        else:  # pragma: no cover - defensive
            raise AssertionError(f"accepted invalid credentials text: {text!r}")


def test_load_credentials_file_handles_utf16_and_size_limit(tmp_path):
    utf16 = tmp_path / "creds-utf16.txt"
    utf16.write_text("RIOT_USER=frank\nRIOT_PASS=letmein\n", encoding="utf-16")
    assert cli.load_credentials_file(utf16) == ("frank", "letmein")

    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    try:
        cli.load_credentials_file(empty)
    except ValueError as exc:
        assert "empty" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("accepted empty file")

    huge = tmp_path / "huge.txt"
    huge.write_bytes(b"x" * (cli._MAX_CREDENTIALS_BYTES + 1))
    try:
        cli.load_credentials_file(huge)
    except ValueError as exc:
        assert "too large" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("accepted oversized file")

    try:
        cli.load_credentials_file(tmp_path / "missing.txt")
    except ValueError as exc:
        assert "existing" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("accepted missing file")


def test_sanitize_output_scrubs_both_secrets():
    text = "user=dummy-user pass=dummy-pass-123 ok"
    cleaned = cli.sanitize_output(text, ("dummy-user", "dummy-pass-123"))
    assert cleaned == "user=*** pass=*** ok"


def test_run_login_uses_env_only_and_clears_it(tmp_path, monkeypatch):
    from steamgen.riot import runner

    seen = {}

    def fake_main(argv):
        seen["argv"] = list(argv)
        seen["user"] = os.environ.get("RIOT_USER")
        seen["pass"] = os.environ.get("RIOT_PASS")
        print("output mentions dummy-user and dummy-pass-123")
        return 0

    monkeypatch.setattr(runner, "main", fake_main)
    monkeypatch.delenv("RIOT_USER", raising=False)
    monkeypatch.delenv("RIOT_PASS", raising=False)
    out = tmp_path / "run"
    code, text = cli.run_login("dummy-user", "dummy-pass-123", out)
    assert code == 0
    assert seen["user"] == "dummy-user"
    assert seen["pass"] == "dummy-pass-123"
    assert seen["argv"][:5] == [
        "--native",
        "--background",
        "--submit",
        "--timeout",
        "30",
    ]
    assert str(out) in seen["argv"]
    assert "dummy-user" not in text
    assert "dummy-pass-123" not in text
    assert "***" in text
    assert "RIOT_USER" not in os.environ
    assert "RIOT_PASS" not in os.environ


def test_make_run_dir_uses_expected_root(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "default_runs_root", lambda: tmp_path / "runs")
    out = cli.make_run_dir()
    assert out.parent == tmp_path / "runs"
    assert out.is_dir()


def test_main_uses_picker_with_no_arguments(tmp_path, monkeypatch):
    creds = tmp_path / "account.txt"
    creds.write_text("RIOT_USER=dummy-user\nRIOT_PASS=dummy-pass-123\n", encoding="utf-8")
    out = tmp_path / "run"
    called = {}

    def fake_pick(initial_dir=None):
        called["picker"] = True
        return str(creds)

    def fake_run(user, password, out_dir):
        called["run"] = (user, password, out_dir)
        return 0, "login ok"

    monkeypatch.setattr(cli, "choose_credentials_file", fake_pick)
    monkeypatch.setattr(cli, "make_run_dir", lambda: out)
    monkeypatch.setattr(cli, "run_login", fake_run)
    monkeypatch.setattr(cli, "_pause", lambda: None)
    buf = io.StringIO()
    old = cli.sys.stdout
    cli.sys.stdout = buf
    try:
        code = cli.main([])
    finally:
        cli.sys.stdout = old
    output = buf.getvalue()
    assert code == 0
    assert called["picker"] is True
    assert called["run"] == ("dummy-user", "dummy-pass-123", out)
    assert "choose your riot account credentials" in output.lower()
    assert "login succeeded" in output.lower()
    assert "dummy-pass-123" not in output
    assert "dummy-user" not in output


def test_main_cancel_picker_exits_cleanly(monkeypatch):
    monkeypatch.setattr(cli, "choose_credentials_file", lambda initial_dir=None: "")
    buf = io.StringIO()
    old = cli.sys.stdout
    cli.sys.stdout = buf
    try:
        code = cli.main([])
    finally:
        cli.sys.stdout = old
    assert code == 2
    assert "no credentials file selected" in buf.getvalue().lower()


def test_main_accepts_credentials_path_without_picker(tmp_path, monkeypatch):
    creds = tmp_path / "account.txt"
    creds.write_text("RIOT_USER=dummy-user\nRIOT_PASS=dummy-pass-123\n", encoding="utf-8")
    out = tmp_path / "run"

    def fail_pick(initial_dir=None):  # pragma: no cover
        raise AssertionError("picker must not open when a path is supplied")

    monkeypatch.setattr(cli, "choose_credentials_file", fail_pick)
    monkeypatch.setattr(cli, "make_run_dir", lambda: out)
    monkeypatch.setattr(cli, "run_login", lambda u, p, o: (0, "ok"))
    buf = io.StringIO()
    old = cli.sys.stdout
    cli.sys.stdout = buf
    try:
        code = cli.main([str(creds)])
    finally:
        cli.sys.stdout = old
    assert code == 0
    assert "login succeeded" in buf.getvalue().lower()


def test_self_check_passes_with_valid_credentials(tmp_path):
    creds = tmp_path / "account.txt"
    creds.write_text("RIOT_USER=dummy-user\nRIOT_PASS=dummy-pass-123\n", encoding="utf-8")
    assert cli.main(["--check", str(creds)]) == 0
    assert cli.main(["--check", str(tmp_path / "missing.txt")]) == 1
