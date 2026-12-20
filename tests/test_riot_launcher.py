"""Tests for the credentials-file CLI launcher (no file picker/Chrome needed)."""

from __future__ import annotations

import io
import os

from steamgen.riot import launcher as cli


def test_parse_credentials_user_pass_lines():
    text = (
        "# accounts\n\n"
        "alice@example.com:s3cret!\n"
        "bob:p@ss:with:colons\n"
        "  carol  :  pass word  \n"
    )
    assert cli.parse_credentials_text(text) == [
        ("alice@example.com", "s3cret!"),
        ("bob", "p@ss:with:colons"),
        ("carol", "pass word"),
    ]


def test_parse_credentials_rejects_bad_lines_without_echoing_values():
    cases = [
        ("", "empty"),
        ("\n# only comment\n", "empty"),
        ("only-one-value", "line 1"),
        ("good:pass\nbadline\n", "line 2"),
        (":secret-only\n", "line 1"),
        ("someone-only:\n", "line 1"),
    ]
    for text, expected in cases:
        try:
            cli.parse_credentials_text(text)
        except ValueError as exc:
            message = str(exc).lower()
            assert expected in message
            assert "secret-only" not in message
            assert "someone-only" not in message
        else:  # pragma: no cover - defensive
            raise AssertionError(f"accepted invalid credentials text: {text!r}")


def test_load_credentials_file_handles_utf16_and_size_limit(tmp_path):
    utf16 = tmp_path / "creds-utf16.txt"
    utf16.write_text(
        "frank:letmein\ngrace:second-pass\n", encoding="utf-16"
    )
    assert cli.load_credentials_file(utf16) == [
        ("frank", "letmein"),
        ("grace", "second-pass"),
    ]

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


def test_mask_user_hides_most_of_account_name():
    assert cli.mask_user("alice@example.com") == "al***@example.com"
    assert cli.mask_user("ab@example.com") == "a***@example.com"
    assert cli.mask_user("dummy-user") == "du***"
    assert cli.mask_user("x") == "***"


def test_stats_line_and_outcome_counting():
    stats = cli._empty_stats()
    assert cli._stats_line(stats) == (
        "Stats: Working:0  2FA:0  Bad credentials:0  Other:0"
    )
    for code in (0, 0, 8, 7, 1):
        cli._record_stat(stats, code)
    assert stats == {"working": 2, "twofa": 1, "bad": 1, "other": 1}
    assert cli._stats_line(stats) == (
        "Stats: Working:2  2FA:1  Bad credentials:1  Other:1"
    )


def test_profile_dir_for_is_deterministic_and_not_raw_username(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    first = cli.profile_dir_for("Alice@Example.com")
    second = cli.profile_dir_for(" alice@example.com ")
    other = cli.profile_dir_for("bob@example.com")
    assert first == second
    assert first != other
    assert first.parent == tmp_path / "steamgen" / "riot-profiles-native"
    assert "alice" not in first.name.lower()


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
    profile = tmp_path / "profile"
    code, text = cli.run_login(
        "dummy-user", "dummy-pass-123", out, profile_dir=profile
    )
    assert code == 0
    assert seen["user"] == "dummy-user"
    assert seen["pass"] == "dummy-pass-123"
    assert cli.LOGIN_TIMEOUT_SECONDS == 10
    assert seen["argv"][:5] == [
        "--native",
        "--background",
        "--submit",
        "--timeout",
        str(cli.LOGIN_TIMEOUT_SECONDS),
    ]
    assert seen["argv"][seen["argv"].index("--out") + 1] == str(out)
    assert seen["argv"][seen["argv"].index("--profile-dir") + 1] == str(profile)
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


def test_main_picker_processes_multiple_accounts(tmp_path, monkeypatch):
    creds = tmp_path / "accounts.txt"
    creds.write_text(
        "dummy-user:dummy-pass-123\n"
        "second-user:second-pass-456\n"
        "third-user:third-pass-789\n"
        "fourth-user:fourth-pass-111\n"
        "# trailing comment\n",
        encoding="utf-8",
    )
    out_root = tmp_path / "run"
    calls = []

    def fake_pick(initial_dir=None):
        return str(creds)

    def fake_run(user, password, out_dir, profile_dir=None):
        calls.append((user, password, out_dir, profile_dir))
        return {
            "dummy-user": (0, "ok"),
            "second-user": (7, "rejected"),
            "third-user": (8, "verification required"),
            "fourth-user": (1, "error"),
        }[user]

    monkeypatch.setattr(cli, "choose_credentials_file", fake_pick)
    monkeypatch.setattr(cli, "make_run_dir", lambda: out_root)
    monkeypatch.setattr(cli, "run_login", fake_run)
    monkeypatch.setattr(cli, "_pause", lambda: None)
    from steamgen.riot import browser

    monkeypatch.setattr(browser, "prepare_browser", lambda **kw: "chrome.exe")
    buf = io.StringIO()
    old = cli.sys.stdout
    cli.sys.stdout = buf
    try:
        code = cli.main([])
    finally:
        cli.sys.stdout = old
    output = buf.getvalue()
    assert code == 7
    assert len(calls) == 4
    assert calls[0][0] == "dummy-user"
    assert calls[0][1] == "dummy-pass-123"
    assert calls[0][2] == out_root / "account_01"
    assert calls[1][0] == "second-user"
    assert calls[1][1] == "second-pass-456"
    assert calls[1][2] == out_root / "account_02"
    assert calls[2][2] == out_root / "account_03"
    assert calls[3][2] == out_root / "account_04"
    assert calls[0][3] != calls[1][3]
    assert "choose your riot account credentials" in output.lower()
    assert "account 1/4" in output.lower()
    assert "account 4/4" in output.lower()
    assert "summary" in output.lower()
    assert output.count(
        "Stats: Working:1  2FA:1  Bad credentials:1  Other:1"
    ) == 2
    assert "Stats: Working:0  2FA:0  Bad credentials:0  Other:0" in output
    assert "Stats: Working:1  2FA:0  Bad credentials:0  Other:0" in output
    assert "Stats: Working:1  2FA:0  Bad credentials:1  Other:0" in output
    assert "Stats: Working:1  2FA:1  Bad credentials:1  Other:0" in output
    assert "processed 4 account(s): 1 succeeded" in output.lower()
    assert "dummy-pass-123" not in output
    assert "second-pass-456" not in output
    assert "third-pass-789" not in output
    assert "fourth-pass-111" not in output
    assert "dummy-user" not in output
    assert "second-user" not in output
    assert "third-user" not in output
    assert "fourth-user" not in output


def test_main_cancel_picker_exits_cleanly(monkeypatch):
    monkeypatch.setattr(cli, "choose_credentials_file", lambda initial_dir=None: "")
    monkeypatch.setattr(cli, "_pause", lambda: None)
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
    creds.write_text(
        "dummy-user:dummy-pass-123\nsecond-user:second-pass-456\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"

    def fail_pick(initial_dir=None):  # pragma: no cover
        raise AssertionError("picker must not open when a path is supplied")

    runs = []

    def fake_run(user, password, out_dir, profile_dir=None):
        runs.append((user, out_dir))
        return 0, "ok"

    monkeypatch.setattr(cli, "choose_credentials_file", fail_pick)
    monkeypatch.setattr(cli, "make_run_dir", lambda: out)
    monkeypatch.setattr(cli, "run_login", fake_run)
    from steamgen.riot import browser

    monkeypatch.setattr(browser, "prepare_browser", lambda **kw: "chrome.exe")
    buf = io.StringIO()
    old = cli.sys.stdout
    cli.sys.stdout = buf
    try:
        code = cli.main([str(creds)])
    finally:
        cli.sys.stdout = old
    assert code == 0
    assert len(runs) == 2
    assert "login succeeded" in buf.getvalue().lower()


def test_self_check_passes_with_valid_credentials(tmp_path):
    creds = tmp_path / "account.txt"
    creds.write_text("dummy-user:dummy-pass-123\n", encoding="utf-8")
    assert cli.main(["--check", str(creds)]) == 0
    assert cli.main(["--check", str(tmp_path / "missing.txt")]) == 1
