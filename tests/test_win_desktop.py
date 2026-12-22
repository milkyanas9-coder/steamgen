"""Hidden-desktop launcher: browser discovery and process/desktop cleanup."""

from __future__ import annotations

import sys

import pytest

import steamgen.win_desktop as wd
from steamgen.win_desktop import HiddenDesktopError, HiddenDesktopProcess, find_edge


def test_find_edge_rejects_missing_override(monkeypatch, tmp_path) -> None:
    missing = tmp_path / "no-such-browser.exe"
    monkeypatch.setenv("SMAILPRO_BROWSER", str(missing))
    monkeypatch.delenv("STEAMGEN_BROWSER", raising=False)
    with pytest.raises(HiddenDesktopError, match="does not exist"):
        find_edge()


def test_find_edge_uses_existing_override(monkeypatch, tmp_path) -> None:
    exe = tmp_path / "browser.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("SMAILPRO_BROWSER", str(exe))
    assert find_edge() == str(exe)


def test_launch_missing_executable_raises(tmp_path) -> None:
    missing = tmp_path / "nope.exe"
    with pytest.raises(HiddenDesktopError):
        wd.launch_on_hidden_desktop(str(missing), [])


def test_launch_non_windows_raises(monkeypatch) -> None:
    monkeypatch.setattr(wd, "WINDOWS", False)
    with pytest.raises(HiddenDesktopError, match="only available on Windows"):
        wd.launch_on_hidden_desktop(sys.executable, [])


def test_process_terminate_kills_tree_and_closes_desktop_once(monkeypatch) -> None:
    calls: list[list[str]] = []
    closed: list[int] = []

    class FakeUser32:
        def CloseDesktop(self, handle: int) -> int:
            closed.append(handle)
            return 1

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return None

    monkeypatch.setattr(wd.subprocess, "run", fake_run)
    monkeypatch.setattr(wd, "WINDOWS", True)
    monkeypatch.setattr(wd, "_user32", FakeUser32(), raising=False)

    proc = HiddenDesktopProcess(pid=4321, desktop_handle=99, desktop_name="steamgen-test")
    proc.terminate()
    proc.terminate()

    assert calls == [["taskkill", "/PID", "4321", "/T", "/F"]]
    assert closed == [99]
    assert proc.desktop_handle is None
