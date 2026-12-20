"""Native Chrome login helper (Windows): no Playwright/CDP, OS-level input only.

Riot's anti-automation / hCaptcha risk check rejects logins coming from a
CDP-controlled browser: the visible challenge appears and even a solved token
is answered with ``auth_failure``.  A plain Chrome process launched with a
dedicated ``--user-data-dir`` and driven with real OS keyboard/mouse events
passes the invisible hCaptcha and reaches Riot's emailed-code verification
screen, exactly like a normal browser.

This module only provides the low-level window/input primitives:

* find the Chrome top-level window belonging to the launched process,
* verify it is the foreground window before every single input event
  (abort instead of typing into another window),
* click / type using Win32 ``SendInput``,
* capture masked screenshots for safe artifact diagnostics.

Credential values are never printed, logged or persisted here; callers pass
them in and the snapshot helper redacts the credential field band.
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"

# Reference geometry of the maximized system-Chrome window on the validated
# 1936x1048 capture (physical pixels, per-monitor DPI aware).  The Riot sign-in
# card is fixed-width; coordinates are scaled from this reference.
REF_SIZE = (1936, 1048)
COORD_USERNAME = (960.0, 365.0)
COORD_PASSWORD = (960.0, 424.0)
COORD_REMEMBER = (709.0, 530.0)
COORD_SUBMIT = (960.0, 772.0)

# Redaction rectangles in reference coordinates.
# - credential band: username/password fields (+ remember row) before submit
# - session popup: Chrome's "Save password?" bubble on the verification screen
REDACT_FORM_BOX = (630, 315, 1310, 625)
REDACT_POPUP_BOX = (1365, 60, 1850, 470)

SIGNIN_TITLE = "Sign in"
VERIFICATION_TITLE = "Verification Required"

if WINDOWS:
    import ctypes.wintypes as wt

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    # Must be set before any window geometry calls so coordinates are physical
    # pixels (matches ImageGrab and SendInput).
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE
    except Exception:  # noqa: BLE001
        try:
            user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass

    ULONG_PTR = ctypes.c_size_t

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wt.WORD),
            ("wScan", wt.WORD),
            ("dwFlags", wt.DWORD),
            ("time", wt.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wt.LONG),
            ("dy", wt.LONG),
            ("mouseData", wt.DWORD),
            ("dwFlags", wt.DWORD),
            ("time", wt.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [
            ("ki", _KEYBDINPUT),
            ("mi", _MOUSEINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]

    _KEYEVENTF_KEYUP = 0x0002
    _KEYEVENTF_UNICODE = 0x0004

    user32.EnumWindows.argtypes = [
        ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM),
        wt.LPARAM,
    ]


def available() -> bool:
    """True when the native Windows input path can be used."""
    return WINDOWS


def _find_chrome_window(pid: int) -> int | None:
    if not WINDOWS:
        return None
    wins: list[tuple[int, int]] = []
    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def cb(hwnd, lparam):  # noqa: ANN001
        owner = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value != pid:
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        if not (title.endswith(" - Google Chrome") or title == "Google Chrome"):
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        rect = wt.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        area = (rect.right - rect.left) * (rect.bottom - rect.top)
        wins.append((area, int(hwnd)))
        return True

    user32.EnumWindows(enum_proc(cb), 0)
    if not wins:
        return None
    wins.sort(reverse=True)
    return wins[0][1]


def window_title(hwnd: int) -> str:
    if not WINDOWS or not hwnd:
        return ""
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Return ``(left, top, width, height)`` in physical pixels."""
    rect = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def is_foreground(hwnd: int) -> bool:
    return bool(WINDOWS and hwnd and user32.GetForegroundWindow() == hwnd)


def ensure_foreground(hwnd: int) -> bool:
    """Bring the window to the foreground and verify it took focus."""
    if not WINDOWS or not hwnd:
        return False
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        time.sleep(0.8)
    if not is_foreground(hwnd):
        fg = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg, None)
        cur_tid = kernel32.GetCurrentThreadId()
        user32.AttachThreadInput(cur_tid, fg_tid, True)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
        time.sleep(0.4)
    return is_foreground(hwnd)


def maximize_and_focus(hwnd: int) -> bool:
    """Maximize the window and require it to be foreground."""
    if not WINDOWS or not hwnd:
        return False
    user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
    time.sleep(0.9)
    if not ensure_foreground(hwnd):
        return False
    _, _, w, h = window_rect(hwnd)
    return w >= 800 and h >= 500 and is_foreground(hwnd)


def to_screen(
    img_x: float,
    img_y: float,
    rect: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Scale a reference-capture coordinate into the live window rectangle."""
    left, top, w, h = rect
    sx = img_x * (w / REF_SIZE[0])
    sy = img_y * (h / REF_SIZE[1])
    x, y = int(round(left + sx)), int(round(top + sy))
    if not (left + 2 <= x < left + w - 2 and top + 2 <= y < top + h - 2):
        raise ValueError(f"click outside window: {(x, y)} not in {(left, top, w, h)}")
    return x, y


def _send_input(inp) -> int:  # noqa: ANN001
    return user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _key_vk(vk: int, up: bool = False) -> None:
    inp = _INPUT(type=1)
    inp.ki = _KEYBDINPUT(
        wVk=vk,
        wScan=0,
        dwFlags=_KEYEVENTF_KEYUP if up else 0,
        time=0,
        dwExtraInfo=0,
    )
    _send_input(inp)
    time.sleep(0.03)


def _key_unicode(ch: str, up: bool = False) -> None:
    flags = _KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if up else 0)
    inp = _INPUT(type=1)
    inp.ki = _KEYBDINPUT(
        wVk=0,
        wScan=ord(ch),
        dwFlags=flags,
        time=0,
        dwExtraInfo=0,
    )
    _send_input(inp)
    time.sleep(0.015)


def click_checked(hwnd: int, x: int, y: int) -> bool:
    """Left-click at screen ``(x, y)`` only while ``hwnd`` is foreground."""
    if not is_foreground(hwnd):
        if not ensure_foreground(hwnd):
            return False
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.12)
    user32.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
    time.sleep(0.06)
    user32.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
    time.sleep(0.25)
    return is_foreground(hwnd)


def type_text_checked(hwnd: int, text: str) -> bool:
    """Send Unicode keystrokes; abort immediately if focus leaves the window."""
    if not is_foreground(hwnd):
        return False
    for ch in text:
        if not is_foreground(hwnd):
            return False
        _key_unicode(ch, up=False)
        _key_unicode(ch, up=True)
    return is_foreground(hwnd)


class NativeChrome:
    """A plain Chrome window launched on a dedicated profile (no CDP)."""

    def __init__(self, pid: int, hwnd: int, profile_dir: Path, out_dir: Path):
        self.pid = pid
        self.hwnd = hwnd
        self.profile_dir = profile_dir
        self.out_dir = out_dir
        self._closed = False

    @classmethod
    def launch(
        cls,
        profile_dir: Path,
        url: str,
        out_dir: Path,
        *,
        chrome_path: str,
        window_timeout: float = 30.0,
    ) -> "NativeChrome":
        """Start a plain Chrome process on ``profile_dir`` and find its window."""
        import subprocess  # noqa: PLC0415

        if not WINDOWS:
            raise RuntimeError("native Chrome login is only available on Windows")
        profile_dir = Path(profile_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(  # noqa: S603 - fixed executable + fixed flags
            [
                chrome_path,
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                "--start-maximized",
                url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + max(5.0, window_timeout)
        hwnd = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    "Chrome exited immediately; is the dedicated profile already open?"
                )
            hwnd = _find_chrome_window(proc.pid)
            if hwnd:
                break
            time.sleep(0.4)
        if not hwnd:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError("Chrome window did not appear")
        return cls(proc.pid, hwnd, profile_dir, out_dir)

    def title(self) -> str:
        return window_title(self.hwnd)

    def wait_for_title(self, prefix: str, *, timeout: float = 30.0) -> bool:
        """Wait until the window title starts with ``prefix`` (case-insensitive)."""
        needle = prefix.lower()
        deadline = time.time() + max(0.0, timeout)
        while True:
            if self.title().lower().startswith(needle):
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.25)

    def focus(self) -> bool:
        return maximize_and_focus(self.hwnd)

    def click_ref(self, ix: float, iy: float) -> bool:
        x, y = to_screen(ix, iy, window_rect(self.hwnd))
        return click_checked(self.hwnd, x, y)

    def type_text(self, text: str) -> bool:
        return type_text_checked(self.hwnd, text)

    def snapshot(self, name: str, *, redact: tuple[tuple[int, int, int, int], ...] = ()) -> Path | None:
        """Save a window screenshot with optional reference-coordinate redactions."""
        if not WINDOWS:
            return None
        try:
            from PIL import Image, ImageDraw, ImageGrab  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return None
        left, top, w, h = window_rect(self.hwnd)
        if w <= 0 or h <= 0:
            return None
        try:
            img = ImageGrab.grab(bbox=(left, top, left + w, top + h))
        except Exception:  # noqa: BLE001
            return None
        if redact:
            draw = ImageDraw.Draw(img)
            for box in redact:
                x1 = int(box[0] * (w / REF_SIZE[0]))
                y1 = int(box[1] * (h / REF_SIZE[1]))
                x2 = int(box[2] * (w / REF_SIZE[0]))
                y2 = int(box[3] * (h / REF_SIZE[1]))
                draw.rectangle([x1, y1, x2, y2], fill=(60, 60, 60))
        out = self.out_dir / name
        try:
            img.save(out)
        except Exception:  # noqa: BLE001
            return None
        return out

    def close(self) -> None:
        """Ask the window to close, then force-stop the process tree."""
        if self._closed:
            return
        self._closed = True
        if not WINDOWS:
            return
        import subprocess  # noqa: PLC0415

        try:
            user32.PostMessageW(self.hwnd, 0x0010, 0, 0)  # WM_CLOSE
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
        try:
            subprocess.run(  # noqa: S603,S607
                ["taskkill", "/PID", str(self.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
            )
        except Exception:  # noqa: BLE001
            pass
