"""Run a Windows process on its own invisible desktop (no taskbar, no focus).

``CreateDesktopW`` creates a private desktop that is never switched to, and
``CreateProcessW`` with ``STARTUPINFO.lpDesktop`` puts every top-level window
of the child there.  Windows on an inactive desktop are not drawn to the
user's screen, do not appear in Alt-Tab/taskbar, and cannot take the
foreground from the interactive desktop.  Chromium still renders normally on
such a desktop (with occlusion/backgrounding flags disabled), so the page
reports ``visibilityState == "visible"`` and Turnstile / hCaptcha pass while
the user sees nothing at all.
"""

from __future__ import annotations

import ctypes
import os
import secrets
import shutil
import subprocess
import sys
import time
from ctypes import wintypes

WINDOWS = sys.platform == "win32"


class HiddenDesktopError(RuntimeError):
    """Could not create or start a process on a private desktop."""


if WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    _user32.CreateDesktopW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    _user32.CreateDesktopW.restype = wintypes.HANDLE
    _user32.CloseDesktop.argtypes = [wintypes.HANDLE]
    _user32.CloseDesktop.restype = wintypes.BOOL
    _kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.POINTER(_STARTUPINFOW),
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    _kernel32.CreateProcessW.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD

_CREATE_NEW_PROCESS_GROUP = 0x00000200
_STARTF_USESHOWWINDOW = 0x00000001
_SW_SHOWNOACTIVATE = 4
_GENERIC_ALL = 0x10000000


class HiddenDesktopProcess:
    """Handle for a process launched on its own hidden Windows desktop."""

    def __init__(self, pid: int, desktop_handle: int | None, desktop_name: str | None) -> None:
        self.pid = int(pid)
        self.desktop_handle = desktop_handle
        self.desktop_name = desktop_name
        self._closed = False

    def poll(self) -> int | None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        if timeout is None:
            timeout = 60.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.is_alive():
                return 0
            time.sleep(0.2)
        return 1

    def is_alive(self) -> bool:
        if not WINDOWS:
            return False
        try:
            import subprocess as _sp

            out = _sp.run(
                ["tasklist", "/FI", f"PID eq {self.pid}", "/NH"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            return str(self.pid) in out
        except Exception:  # noqa: BLE001
            return False

    def terminate(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["taskkill", "/PID", str(self.pid), "/T", "/F"],
                capture_output=True, timeout=15, creationflags=flags,
            )
        except Exception:  # noqa: BLE001
            pass
        if WINDOWS and self.desktop_handle:
            try:
                _user32.CloseDesktop(self.desktop_handle)
            except Exception:  # noqa: BLE001
                pass
            self.desktop_handle = None


def launch_on_hidden_desktop(
    executable: str,
    args: list[str],
    *,
    show_window: int = _SW_SHOWNOACTIVATE,
) -> HiddenDesktopProcess:
    """Start ``executable`` with ``args`` on a brand-new invisible desktop."""
    if not WINDOWS:
        raise HiddenDesktopError("hidden desktops are only available on Windows")
    if not Path(executable).exists():
        raise HiddenDesktopError(f"executable not found: {executable}")
    name = f"steamgen-{os.getpid()}-{secrets.token_hex(4)}"
    hdesk = _user32.CreateDesktopW(name, None, None, 0, _GENERIC_ALL, None)
    if not hdesk:
        raise HiddenDesktopError(
            f"CreateDesktopW failed (winerror {ctypes.get_last_error()})"
        )
    cmdline = subprocess.list2cmdline([executable, *args])
    startup = _STARTUPINFOW()
    startup.cb = ctypes.sizeof(startup)
    startup.lpDesktop = "winsta0\\" + name
    startup.dwFlags = _STARTF_USESHOWWINDOW
    startup.wShowWindow = show_window
    info = _PROCESS_INFORMATION()
    ok = _kernel32.CreateProcessW(
        executable,
        ctypes.create_unicode_buffer(cmdline),
        None,
        None,
        False,
        _CREATE_NEW_PROCESS_GROUP,
        None,
        None,
        ctypes.byref(startup),
        ctypes.byref(info),
    )
    if not ok:
        err = ctypes.get_last_error()
        _user32.CloseDesktop(hdesk)
        raise HiddenDesktopError(f"CreateProcessW failed (winerror {err})")
    pid = int(info.dwProcessId)
    for handle in (info.hThread, info.hProcess):
        if handle:
            try:
                _kernel32.CloseHandle(handle)
            except Exception:  # noqa: BLE001
                pass
    return HiddenDesktopProcess(pid, int(hdesk), name)


from pathlib import Path  # noqa: E402  (used in launch_on_hidden_desktop)


def find_edge() -> str:
    """Locate a Chromium browser for hidden-desktop automation."""
    override = (os.environ.get("SMAILPRO_BROWSER") or os.environ.get("STEAMGEN_BROWSER") or "").strip()
    if override:
        if Path(override).exists():
            return override
        raise HiddenDesktopError(f"browser override does not exist: {override}")
    candidates: list[str] = []
    if WINDOWS:
        candidates += [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        ]
    for name in ("msedge", "microsoft-edge", "chrome", "google-chrome", "chromium", "brave-browser", "brave"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise HiddenDesktopError("no Chromium browser found (set SMAILPRO_BROWSER)")


__all__ = [
    "HiddenDesktopError",
    "HiddenDesktopProcess",
    "find_edge",
    "launch_on_hidden_desktop",
]
