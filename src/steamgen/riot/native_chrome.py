"""Native Chrome login helper (Windows): no Playwright/CDP, OS-level input only.

Riot's anti-automation / hCaptcha risk check rejects logins coming from a
CDP-controlled browser: the visible challenge appears and even a solved token
is answered with ``auth_failure``.  A plain Chrome process launched with a
dedicated ``--user-data-dir`` and driven through Windows input passes the
invisible hCaptcha and reaches Riot's homepage logged in via its main-site
sign-in flow.

Two window modes are supported:

* foreground (default): the maximized Chrome window is activated and driven
  with Win32 ``SendInput``.  Every input event verifies focus first.
* background (``background=True``): Chrome runs on a private Windows desktop,
  off the user's screen.  Clicks and Unicode text are delivered to Chrome's
  render widget with posted window messages, which Chromium exposes as trusted
  page events; the user's foreground window is never activated.  Screenshots
  use ``PrintWindow`` because the private desktop is not the active screen.

Credential values are never printed, logged or persisted here; callers pass
them in and the snapshot helper redacts the credential field band.
"""

from __future__ import annotations

import ctypes
import os
import secrets
import sys
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"

# Reference geometry of the maximized system-Chrome window on the validated
# 1936x1048 capture (physical pixels, per-monitor DPI aware).  The Riot sign-in
# card is fixed-width; coordinates are scaled from this reference.
REF_SIZE = (1936, 1048)
COORD_SIGNIN = (1825.0, 131.0)  # riotgames.com/en header SIGN IN button
COORD_USERNAME = (960.0, 365.0)
COORD_PASSWORD = (960.0, 424.0)
COORD_REMEMBER = (709.0, 530.0)
COORD_SUBMIT = (960.0, 772.0)

# Red rectangle of the homepage SIGN IN button used to wait until the page has
# painted before clicking it.
SIGNIN_BUTTON_BOX = (1777, 112, 1881, 152)

# Redaction rectangles in reference coordinates.
# - credential band: username/password fields (+ remember row) before submit
# - session popup: Chrome's "Save password?" bubble on the verification screen
REDACT_FORM_BOX = (630, 315, 1310, 625)
REDACT_POPUP_BOX = (1365, 60, 1850, 470)

RIOT_HOME_TITLE = "Riot Games"
SIGNIN_TITLE = "Sign in"
VERIFICATION_TITLE = "Verification Required"

# Chrome switches that keep the dedicated login browser lean without changing
# page rendering or the network path Riot/hCaptcha sees.  Avoid headless,
# CDP/automation, fingerprint, and proxy switches: those change the browser's
# behaviour and can trigger extra verification.
LEAN_CHROME_FLAGS = (
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-default-apps",
    "--disable-extensions",
    "--disable-component-extensions-with-background-pages",
    "--disable-sync",
    "--disable-translate",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-client-side-phishing-detection",
    "--disable-domain-reliability",
    "--disable-breakpad",
    "--disable-crash-reporter",
    "--no-pings",
    "--no-service-autorun",
    "--disable-search-engine-choice-screen",
    "--disable-features=Translate,MediaRouter,OptimizationHints,"
    "InterestFeedContentSuggestions,AutofillServerCommunication,"
    "PasswordLeakDetection,PrivacySandboxSettings4,NetworkServiceSandbox",
)

BACKGROUND_CHROME_FLAGS = (
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
)

# Disposable Chrome data.  Never include Cookies, Local Storage, IndexedDB,
# Network, Sessions, Login Data or Preferences here: those carry the Riot
# session/device trust and the profile's normal settings.
PROFILE_BLOAT_DIRS = (
    "Default/Cache",
    "Default/Code Cache",
    "Default/GPUCache",
    "Default/DawnGraphiteCache",
    "Default/DawnWebGPUCache",
    "Default/AutofillAiModelCache",
    "Default/optimization_guide_hint_cache_store",
    "GPUPersistentCache",
    "ShaderCache",
    "GrShaderCache",
    "GraphiteDawnCache",
    "component_crx_cache",
    "extensions_crx_cache",
    "optimization_guide_model_store",
    "OnDeviceHeadSuggestModel",
    "OptimizationHints",
    "OptimizationGuideModelsManifest",
    "Crashpad",
    "BrowserMetrics",
)


def chrome_launch_flags(*, background: bool = False) -> list[str]:
    """Return the lean Chrome switches for the dedicated login profile."""
    flags = ["--start-maximized", *LEAN_CHROME_FLAGS]
    if background:
        flags.extend(BACKGROUND_CHROME_FLAGS)
    return flags


def prune_profile_bloat(profile_dir: Path) -> None:
    """Delete disposable Chrome caches from the dedicated profile.

    Called only after Chrome has been closed.  Cookie/local-storage/session
    data is deliberately left untouched so the Riot login remains valid.
    """
    import shutil  # noqa: PLC0415

    profile_dir = Path(profile_dir)
    for rel in PROFILE_BLOAT_DIRS:
        path = profile_dir / rel
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            elif path.is_file():
                path.unlink(missing_ok=True)
        except OSError:
            # Cache cleanup is best-effort; never fail a login over it.
            pass


# Cookies Riot's web SSO flow stores in the dedicated profile on a completed
# sign-in.  Only their names/domains/expiry are inspected, never their values.
AUTH_COOKIE_NAMES = (
    "__Secure-access_token",
    "__Secure-id_token",
    "__Secure-session_state",
)

# Windows UI Automation exposes Chrome's rendered page text through the same
# accessibility tree screen readers use.  It is not CDP and it does not touch
# TLS/network traffic.  Only Text controls are read, never edit-field values.
UIA_TREE_SCOPE_DESCENDANTS = 4

# UIA control type ids used to locate visible page controls by name instead of
# relying on reference-window pixel coordinates.
UIA_BUTTON = 50000
UIA_CHECKBOX = 50002
UIA_EDIT = 50004
UIA_HYPERLINK = 50005
UIA_IMAGE = 50006
UIA_TEXT = 50020
UIA_GROUP = 50026

# Riot's inline rejection message.  Keep this specific: a generic page error
# must not be reported as bad credentials.
BAD_CREDENTIAL_MARKERS = (
    "username or password may be incorrect",
    "username or password is incorrect",
    "incorrect username or password",
    "invalid username or password",
    "check your details and try again",
)
LOGIN_ERROR_BAD_CREDENTIALS = "bad_credentials"
LOGIN_ERROR_CAPTCHA_CHALLENGE = "captcha_challenge"

# Visible hCaptcha challenge prompts.  The sign-in page itself always mentions
# hCaptcha in its footer, so only an actual challenge instruction or its Skip
# button counts.  Native mode never solves challenges and never clicks Skip.
CAPTCHA_CHALLENGE_TEXT_MARKERS = (
    "click the object",
    "click on the two",
    "click on the ",
    "select the item",
    "select all",
    "identify everything",
    "please click on",
    "move the ",
    "drag the ",
)


def _normalized_visible_text(text: str) -> str:
    return " ".join(str(text).split()).lower()


def looks_like_bad_credentials(text: str) -> bool:
    """True when visible page text contains Riot's bad-credentials message."""
    normalized = _normalized_visible_text(text)
    if not normalized:
        return False
    if any(marker in normalized for marker in BAD_CREDENTIAL_MARKERS):
        return True
    return "password" in normalized and (
        "incorrect" in normalized or "invalid" in normalized
    )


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

    _GENERIC_ALL = 0x10000000
    _CREATE_NEW_PROCESS_GROUP = 0x00000200
    _STARTF_USESHOWWINDOW = 0x00000001
    _SW_SHOWMAXIMIZED = 3
    _WM_MOUSEMOVE = 0x0200
    _WM_LBUTTONDOWN = 0x0201
    _WM_LBUTTONUP = 0x0202
    _WM_MOUSEWHEEL = 0x020A
    _WM_CHAR = 0x0102
    _WM_CLOSE = 0x0010
    _MK_LBUTTON = 0x0001

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("lpReserved", wt.LPWSTR),
            ("lpDesktop", wt.LPWSTR),
            ("lpTitle", wt.LPWSTR),
            ("dwX", wt.DWORD),
            ("dwY", wt.DWORD),
            ("dwXSize", wt.DWORD),
            ("dwYSize", wt.DWORD),
            ("dwXCountChars", wt.DWORD),
            ("dwYCountChars", wt.DWORD),
            ("dwFillAttribute", wt.DWORD),
            ("dwFlags", wt.DWORD),
            ("wShowWindow", wt.WORD),
            ("cbReserved2", wt.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wt.HANDLE),
            ("hStdOutput", wt.HANDLE),
            ("hStdError", wt.HANDLE),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wt.HANDLE),
            ("hThread", wt.HANDLE),
            ("dwProcessId", wt.DWORD),
            ("dwThreadId", wt.DWORD),
        ]

    user32.EnumWindows.argtypes = [
        ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM),
        wt.LPARAM,
    ]
    user32.EnumChildWindows.argtypes = [
        wt.HWND,
        ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM),
        wt.LPARAM,
    ]
    user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    user32.PostMessageW.restype = wt.BOOL
    user32.CloseDesktop.argtypes = [wt.HANDLE]
    user32.CloseDesktop.restype = wt.BOOL
    user32.CreateDesktopW.argtypes = [
        wt.LPCWSTR,
        wt.LPCWSTR,
        ctypes.c_void_p,
        wt.DWORD,
        wt.DWORD,
        ctypes.c_void_p,
    ]
    user32.CreateDesktopW.restype = wt.HANDLE
    kernel32.CreateProcessW.argtypes = [
        wt.LPCWSTR,
        wt.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.BOOL,
        wt.DWORD,
        ctypes.c_void_p,
        wt.LPCWSTR,
        ctypes.POINTER(_STARTUPINFOW),
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    kernel32.CreateProcessW.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = [wt.HANDLE]
    kernel32.CloseHandle.restype = wt.BOOL
    kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    kernel32.WaitForSingleObject.restype = wt.DWORD


def available() -> bool:
    """True when the native Windows input path can be used."""
    return WINDOWS


def profile_has_auth_session(profile_dir: Path) -> bool:
    """True when the profile holds an unexpired Riot web SSO auth cookie.

    Only cookie names, domains and expiry timestamps are queried from Chrome's
    cookie database; cookie values are never read, logged or persisted.
    """
    import shutil  # noqa: PLC0415
    import sqlite3  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    profile_dir = Path(profile_dir)
    now_us = int((time.time() + 11644473600) * 1_000_000)  # Chrome epoch (1601)
    placeholders = ",".join("?" for _ in AUTH_COOKIE_NAMES)
    query = (
        "select host_key, expires_utc from cookies "
        f"where name in ({placeholders})"
    )
    for rel in ("Default/Network/Cookies", "Default/Cookies"):
        path = profile_dir / rel
        if not path.is_file():
            continue
        rows = None
        try:
            con = sqlite3.connect(
                path.as_uri() + "?mode=ro", uri=True, timeout=1.0
            )
            try:
                rows = con.execute(query, AUTH_COOKIE_NAMES).fetchall()
            finally:
                con.close()
        except Exception:  # noqa: BLE001
            rows = None
        if rows is None:
            # Chrome can hold an exclusive lock while running; query a temporary
            # copy (deleted immediately) instead.
            try:
                with tempfile.TemporaryDirectory(prefix="steamgen-cookie-") as td:
                    tmp = Path(td) / path.name
                    shutil.copy2(path, tmp)
                    for suffix in ("-journal", "-wal"):
                        sidecar = path.with_name(path.name + suffix)
                        if sidecar.is_file() and sidecar.stat().st_size:
                            shutil.copy2(sidecar, tmp.with_name(tmp.name + suffix))
                    con = sqlite3.connect(
                        tmp.as_uri() + "?mode=ro", uri=True, timeout=1.0
                    )
                    try:
                        rows = con.execute(query, AUTH_COOKIE_NAMES).fetchall()
                    finally:
                        con.close()
            except Exception:  # noqa: BLE001
                rows = []
        for host, expires in rows:
            if not str(host).endswith("riotgames.com"):
                continue
            if not expires or int(expires) >= now_us:
                return True
    return False


CHROME_WINDOW_TITLE_SUFFIXES = (
    " - Google Chrome",
    " - Google Chrome for Testing",
)


def _is_chrome_window_title(title: str) -> bool:
    """Return True for a top-level Chrome / Chrome for Testing window title."""
    return title in ("Google Chrome", "Google Chrome for Testing") or title.endswith(
        CHROME_WINDOW_TITLE_SUFFIXES
    )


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
        if not _is_chrome_window_title(title):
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


def _find_render_widget(hwnd: int) -> int | None:
    """Return the largest ``Chrome_RenderWidgetHostHWND`` child of ``hwnd``."""
    if not WINDOWS or not hwnd:
        return None
    found: list[tuple[int, int]] = []
    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def cb(child, lparam):  # noqa: ANN001
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(child, cls, 256)
        if cls.value == "Chrome_RenderWidgetHostHWND":
            rect = wt.RECT()
            user32.GetWindowRect(child, ctypes.byref(rect))
            area = (rect.right - rect.left) * (rect.bottom - rect.top)
            found.append((area, int(child)))
        return True

    user32.EnumChildWindows(hwnd, enum_proc(cb), 0)
    if not found:
        return None
    found.sort(reverse=True)
    return found[0][1]


def _capture_printwindow(hwnd: int):
    """Capture a window off-screen with ``PrintWindow`` (works on hidden desktops)."""
    if not WINDOWS or not hwnd:
        return None
    try:
        from PIL import Image  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return None
    rect = wt.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None

    gdi32 = ctypes.windll.gdi32

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 1)]

    gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
    gdi32.CreateCompatibleDC.restype = wt.HDC
    gdi32.CreateDIBSection.argtypes = [
        wt.HDC,
        ctypes.c_void_p,
        wt.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wt.HANDLE,
        wt.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wt.HBITMAP
    gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
    gdi32.SelectObject.restype = wt.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
    gdi32.DeleteObject.restype = wt.BOOL
    gdi32.DeleteDC.argtypes = [wt.HDC]
    gdi32.DeleteDC.restype = wt.BOOL
    user32.GetDC.argtypes = [wt.HWND]
    user32.GetDC.restype = wt.HDC
    user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
    user32.PrintWindow.restype = wt.BOOL

    screen_dc = user32.GetDC(0)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bmp = None
    old = None
    try:
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bits = ctypes.c_void_p()
        bmp = gdi32.CreateDIBSection(
            screen_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0
        )
        if not bmp or not bits.value:
            return None
        old = gdi32.SelectObject(mem_dc, bmp)
        if not user32.PrintWindow(hwnd, mem_dc, 2):  # PW_RENDERFULLCONTENT
            return None
        raw = ctypes.string_at(bits, width * height * 4)
        return Image.frombuffer("RGB", (width, height), raw, "raw", "BGRX", 0, 1).copy()
    except Exception:  # noqa: BLE001
        return None
    finally:
        if old:
            gdi32.SelectObject(mem_dc, old)
        if bmp:
            gdi32.DeleteObject(bmp)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        if screen_dc:
            user32.ReleaseDC(0, screen_dc)


def _post_click_message(target: int, x: int, y: int) -> bool:
    """Post a trusted left click to Chrome's render widget (client coords)."""
    if not WINDOWS or not target:
        return False
    lp = ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)
    ok = user32.PostMessageW(target, _WM_MOUSEMOVE, 0, lp)
    time.sleep(0.005)
    ok = user32.PostMessageW(target, _WM_LBUTTONDOWN, _MK_LBUTTON, lp) and ok
    time.sleep(0.01)
    ok = user32.PostMessageW(target, _WM_LBUTTONUP, 0, lp) and ok
    time.sleep(0.03)
    return bool(ok)


def _post_wheel_message(target: int, screen_x: int, screen_y: int, delta: int) -> bool:
    """Post a trusted mouse-wheel event to Chrome's render widget."""
    if not WINDOWS or not target:
        return False
    lp = ((int(screen_y) & 0xFFFF) << 16) | (int(screen_x) & 0xFFFF)
    wp = (int(delta) & 0xFFFF) << 16
    ok = user32.PostMessageW(target, _WM_MOUSEWHEEL, wp, lp)
    time.sleep(0.05)
    return bool(ok)


def _post_text_messages(target: int, text: str) -> bool:
    """Post exact Unicode character messages to Chrome's render widget."""
    if not WINDOWS or not target:
        return False
    try:
        units = text.encode("utf-16-le")
    except UnicodeEncodeError:
        return False
    for i in range(0, len(units), 2):
        code_unit = units[i] | (units[i + 1] << 8)
        if not user32.PostMessageW(target, _WM_CHAR, code_unit, 1):
            return False
    return True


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
        time.sleep(0.2)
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
        time.sleep(0.1)
    return is_foreground(hwnd)


def maximize_and_focus(hwnd: int) -> bool:
    """Maximize the window and require it to be foreground."""
    if not WINDOWS or not hwnd:
        return False
    user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
    time.sleep(0.2)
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
    time.sleep(0.005)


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
    time.sleep(0.002)


def click_checked(hwnd: int, x: int, y: int) -> bool:
    """Left-click at screen ``(x, y)`` only while ``hwnd`` is foreground."""
    if not is_foreground(hwnd):
        if not ensure_foreground(hwnd):
            return False
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.02)
    user32.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
    time.sleep(0.01)
    user32.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
    time.sleep(0.05)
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

    def __init__(
        self,
        pid: int,
        hwnd: int,
        profile_dir: Path,
        out_dir: Path,
        *,
        background: bool = False,
        render_hwnd: int | None = None,
        desktop_handle: int | None = None,
        desktop_name: str | None = None,
    ):
        self.pid = pid
        self.hwnd = hwnd
        self.profile_dir = profile_dir
        self.out_dir = out_dir
        self.background = bool(background)
        self.render_hwnd = int(render_hwnd) if render_hwnd else None
        self.desktop_handle = desktop_handle
        self.desktop_name = desktop_name
        self._closed = False
        self._uia = None
        self._uia_module = None
        self._uia_condition = None
        self._uia_edit_condition = None
        self._uia_disabled = False

    @classmethod
    def launch(
        cls,
        profile_dir: Path,
        url: str,
        out_dir: Path,
        *,
        chrome_path: str,
        window_timeout: float = 30.0,
        background: bool = False,
    ) -> "NativeChrome":
        """Start a plain Chrome process on ``profile_dir`` and find its window."""
        import subprocess  # noqa: PLC0415

        if not WINDOWS:
            raise RuntimeError("native Chrome login is only available on Windows")
        profile_dir = Path(profile_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if background:
            import threading  # noqa: PLC0415

            name = f"steamgen-riot-{os.getpid()}-{secrets.token_hex(4)}"
            hdesk = user32.CreateDesktopW(name, None, None, 0, _GENERIC_ALL, None)
            if not hdesk:
                raise RuntimeError("could not create an isolated Windows desktop")

            def _cleanup(pid: int | None = None) -> None:
                if pid:
                    try:
                        subprocess.run(  # noqa: S603,S607
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            capture_output=True,
                            timeout=15,
                        )
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    user32.CloseDesktop(hdesk)
                except Exception:  # noqa: BLE001
                    pass

            cmdline = subprocess.list2cmdline(
                [
                    chrome_path,
                    f"--user-data-dir={profile_dir}",
                    *chrome_launch_flags(background=True),
                    url,
                ]
            )
            startup = _STARTUPINFOW()
            startup.cb = ctypes.sizeof(startup)
            startup.lpDesktop = "winsta0\\" + name
            startup.dwFlags = _STARTF_USESHOWWINDOW
            startup.wShowWindow = _SW_SHOWMAXIMIZED
            info = _PROCESS_INFORMATION()
            ok = kernel32.CreateProcessW(
                chrome_path,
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
                _cleanup()
                raise RuntimeError("could not start Chrome on the isolated desktop")
            pid = int(info.dwProcessId)
            if info.hThread:
                kernel32.CloseHandle(info.hThread)
            process_handle = info.hProcess
            found: dict = {}

            def worker() -> None:  # runs on the private desktop for EnumWindows
                if not user32.SetThreadDesktop(hdesk):
                    found["error"] = "could not attach helper to private desktop"
                    return
                deadline = time.time() + max(5.0, window_timeout)
                while time.time() < deadline:
                    if kernel32.WaitForSingleObject(process_handle, 0) == 0:
                        found["exited"] = True
                        return
                    hwnd = _find_chrome_window(pid)
                    if hwnd:
                        render_hwnd = _find_render_widget(hwnd)
                        if render_hwnd:
                            found["hwnd"] = hwnd
                            found["render_hwnd"] = render_hwnd
                            return
                    time.sleep(0.1)

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            thread.join(timeout=max(5.0, window_timeout) + 2.0)
            if process_handle:
                kernel32.CloseHandle(process_handle)
            if not found.get("hwnd"):
                _cleanup(pid)
                if found.get("exited"):
                    raise RuntimeError(
                        "Chrome exited immediately; is the dedicated profile already open?"
                    )
                if found.get("error"):
                    raise RuntimeError(found["error"])
                raise RuntimeError("Chrome window did not appear")
            return cls(
                pid,
                found["hwnd"],
                profile_dir,
                out_dir,
                background=True,
                render_hwnd=found["render_hwnd"],
                desktop_handle=hdesk,
                desktop_name=name,
            )

        proc = subprocess.Popen(  # noqa: S603 - fixed executable + fixed flags
            [
                chrome_path,
                f"--user-data-dir={profile_dir}",
                *chrome_launch_flags(background=False),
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
            time.sleep(0.15)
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
            time.sleep(0.05)

    def wait_for_any_title(
        self,
        prefixes: tuple[str, ...] | list[str],
        *,
        timeout: float = 30.0,
        poll: float = 0.05,
    ) -> str | None:
        """Return the first prefix that matches the window title, or ``None``."""
        items = list(prefixes)
        needles = [str(p).lower() for p in items]
        deadline = time.time() + max(0.0, timeout)
        while True:
            title = self.title().lower()
            for prefix, needle in zip(items, needles):
                if title.startswith(needle):
                    return prefix
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            time.sleep(max(0.05, min(poll, remaining)))

    def _init_uia(self):
        """Create the Windows UI Automation client on first use."""
        if self._uia is not None or self._uia_disabled:
            return self._uia
        if not WINDOWS:
            self._uia_disabled = True
            return None
        try:
            import comtypes  # noqa: PLC0415
            import comtypes.client  # noqa: PLC0415

            try:
                comtypes.CoInitialize()
            except Exception:  # noqa: BLE001
                pass
            module = comtypes.client.GetModule("UIAutomationCore.dll")
            self._uia_module = module
            self._uia = comtypes.client.CreateObject(module.CUIAutomation)
            self._uia_condition = self._uia.CreatePropertyCondition(
                module.UIA_ControlTypePropertyId,
                module.UIA_TextControlTypeId,
            )
            self._uia_edit_condition = self._uia.CreatePropertyCondition(
                module.UIA_ControlTypePropertyId,
                module.UIA_EditControlTypeId,
            )
        except Exception:  # noqa: BLE001
            # Accessibility is an optimization; the title wait still works.
            self._uia_disabled = True
            self._uia = None
            self._uia_module = None
            self._uia_condition = None
            self._uia_edit_condition = None
        return self._uia

    def _uia_render_root(self):
        """Return the render widget's UIA element, or ``None``."""
        if not (WINDOWS and self.hwnd):
            return None
        uia = self._init_uia()
        if uia is None or self._uia_module is None:
            return None
        try:
            # Asking the top-level window first makes Chrome turn on renderer
            # accessibility; the render widget then exposes the page.
            if uia.ElementFromHandle(self.hwnd) is None:
                return None
            target = self._render_target()
            if not target:
                return None
            return uia.ElementFromHandle(target)
        except Exception:  # noqa: BLE001
            return None

    def page_texts(self) -> list[str]:
        """Return visible Text control names from Chrome's accessibility tree."""
        root = self._uia_render_root()
        if root is None or self._uia_condition is None:
            return []
        try:
            found = root.FindAll(
                UIA_TREE_SCOPE_DESCENDANTS, self._uia_condition
            )
            if found is None:
                return []
            texts: list[str] = []
            for index in range(found.Length):
                try:
                    element = found.GetElement(index)
                    if element is None:
                        continue
                    name = element.CurrentName
                except Exception:  # noqa: BLE001
                    continue
                if name:
                    texts.append(" ".join(str(name).split()))
            return texts
        except Exception:  # noqa: BLE001
            return []

    def _uia_controls(self, control_types=None) -> list[tuple]:
        """Return ``(control_type, normalized_name, screen_rect, element)``."""
        if not (WINDOWS and self.hwnd):
            return []
        uia = self._init_uia()
        if uia is None or self._uia_module is None:
            return []
        root = self._uia_render_root()
        if root is None:
            return []
        try:
            found = root.FindAll(
                UIA_TREE_SCOPE_DESCENDANTS, uia.CreateTrueCondition()
            )
        except Exception:  # noqa: BLE001
            return []
        if found is None:
            return []
        allowed = set(control_types) if control_types else None
        controls: list[tuple] = []
        for index in range(found.Length):
            try:
                element = found.GetElement(index)
                if element is None:
                    continue
                ctype = int(element.CurrentControlType)
                if allowed is not None and ctype not in allowed:
                    continue
                name = " ".join(str(element.CurrentName or "").split()).lower()
                br = element.CurrentBoundingRectangle
                rect = (
                    int(br.left),
                    int(br.top),
                    int(br.right),
                    int(br.bottom),
                )
            except Exception:  # noqa: BLE001
                continue
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue
            controls.append((ctype, name, rect, element))
        return controls

    def _find_visible_control(self, names, control_types=None):
        """Find a named UIA control whose center is inside the render widget."""
        wanted = {str(name).strip().lower() for name in names}
        target = self._render_target()
        if not target:
            return None
        try:
            rleft, rtop, rw, rh = window_rect(target)
        except Exception:  # noqa: BLE001
            return None
        for _ctype, name, rect, element in self._uia_controls(control_types):
            if name not in wanted:
                continue
            cx = (rect[0] + rect[2]) // 2
            cy = (rect[1] + rect[3]) // 2
            if rleft <= cx < rleft + rw and rtop <= cy < rtop + rh:
                return element, rect
        return None

    def _wait_for_visible_control(
        self,
        names,
        control_types=None,
        *,
        timeout: float = 5.0,
        poll: float = 0.12,
    ):
        deadline = time.time() + max(0.0, timeout)
        while True:
            found = self._find_visible_control(names, control_types)
            if found is not None:
                return found
            if self._uia_disabled:
                return None
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            time.sleep(max(0.05, min(poll, remaining)))

    def _consent_banner_rect(self):
        """Return the cookie-consent banner rectangle, if one is visible."""
        if not (WINDOWS and self.hwnd):
            return None
        for _ct, name, rect, _el in self._uia_controls():
            if "consent" in name and "banner" in name:
                return rect
        return None

    def _find_safe_click_point(self, rect) -> tuple[int, int] | None:
        """Pick an uncovered point inside ``rect`` and the render viewport.

        Responsive layouts can place a fixed cookie-consent banner over the
        Sign In button.  Returns ``None`` when the whole target is covered or
        outside the viewport, so the caller can scroll it into view.
        """
        left, top, right, bottom = (
            int(rect[0]),
            int(rect[1]),
            int(rect[2]),
            int(rect[3]),
        )
        cx, cy = (left + right) // 2, (top + bottom) // 2
        candidates = [(cx, cy)]
        for fy in (0.25, 0.75, 0.15, 0.85):
            for fx in (0.5, 0.25, 0.75):
                candidates.append(
                    (left + int((right - left) * fx), top + int((bottom - top) * fy))
                )
        others = []
        for _ct, _name, orect, _el in self._uia_controls(
            (UIA_BUTTON, UIA_HYPERLINK, UIA_CHECKBOX, UIA_EDIT)
        ):
            if tuple(orect) == (left, top, right, bottom):
                continue
            others.append(orect)
        banner = self._consent_banner_rect()
        if banner is not None and tuple(banner) != (left, top, right, bottom):
            others.append(banner)
        viewport = None
        target = self._render_target()
        if target:
            try:
                rleft, rtop, rw, rh = window_rect(target)
                if rw > 0 and rh > 0:
                    viewport = (rleft, rtop, rleft + rw, rtop + rh)
            except Exception:  # noqa: BLE001
                viewport = None
        for px, py in candidates:
            if viewport is not None and not (
                viewport[0] <= px < viewport[2]
                and viewport[1] <= py < viewport[3]
            ):
                continue
            if not any(o[0] <= px < o[2] and o[1] <= py < o[3] for o in others):
                return px, py
        return None

    def _safe_click_point(self, rect) -> tuple[int, int]:
        """Pick a point inside ``rect`` not covered by another control."""
        point = self._find_safe_click_point(rect)
        if point is not None:
            return point
        left, top, right, bottom = (
            int(rect[0]),
            int(rect[1]),
            int(rect[2]),
            int(rect[3]),
        )
        return (left + right) // 2, (top + bottom) // 2

    def scroll_page(self, delta: int) -> bool:
        """Scroll the page by ``delta`` wheel units (negative scrolls down)."""
        if not (WINDOWS and self.hwnd):
            return False
        target = self._render_target()
        if not target:
            return False
        try:
            rleft, rtop, rw, rh = window_rect(target)
        except Exception:  # noqa: BLE001
            return False
        if rw <= 0 or rh <= 0:
            return False
        sx = rleft + rw // 2
        sy = rtop + rh // 2
        if self.background:
            ok = _post_wheel_message(target, sx, sy, delta)
            time.sleep(0.15)
            return bool(ok and user32.IsWindow(self.hwnd))
        if not is_foreground(self.hwnd):
            if not ensure_foreground(self.hwnd):
                return False
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(0.02)
        user32.mouse_event(0x0800, 0, 0, int(delta) & 0xFFFFFFFF, 0)
        time.sleep(0.15)
        return is_foreground(self.hwnd)

    def dismiss_consent_banner(self, *, timeout: float = 1.0) -> bool:
        """Close Riot's cookie-consent banner if it is visible."""
        if not (WINDOWS and self.hwnd):
            return False
        deadline = time.time() + max(0.0, timeout)
        debug = os.environ.get("STEAMGEN_DEBUG") == "1"
        if debug:
            banner_controls = [
                (ctype, name, rect)
                for ctype, name, rect, _el in self._uia_controls()
                if any(
                    key in name
                    for key in (
                        "consent",
                        "cookie",
                        "privacy",
                        "close",
                        "manage preferences",
                    )
                )
            ]
            print(f"[debug] banner controls={banner_controls}", flush=True)
        while True:
            for _ct, name, rect, _el in self._uia_controls((UIA_BUTTON,)):
                if "close this consent banner" in name or (
                    "close" in name and ("cookie" in name or "consent" in name)
                ):
                    ok = self._click_control_rect(rect)
                    if ok:
                        time.sleep(0.15)
                    return ok
            if self._uia_disabled:
                return False
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            time.sleep(max(0.05, min(0.1, remaining)))

    def _click_control_rect(self, rect, *, safe: bool = False) -> bool:
        """Click the center (or a safe point) of a screen-space control."""
        if not (WINDOWS and rect):
            return False
        if safe:
            sx, sy = self._safe_click_point(rect)
        else:
            sx = (int(rect[0]) + int(rect[2])) // 2
            sy = (int(rect[1]) + int(rect[3])) // 2
        if os.environ.get("STEAMGEN_DEBUG") == "1":
            print(
                f"[debug] click rect={tuple(rect)} screen=({sx},{sy}) "
                f"background={self.background}",
                flush=True,
            )
        if self.background:
            target = self._render_target()
            if not target:
                return False
            rleft, rtop, rw, rh = window_rect(target)
            cx, cy = sx - rleft, sy - rtop
            if os.environ.get("STEAMGEN_DEBUG") == "1":
                print(
                    f"[debug] render=({rleft},{rtop},{rw},{rh}) "
                    f"client=({cx},{cy})",
                    flush=True,
                )
            if not (0 <= cx < rw and 0 <= cy < rh):
                return False
            ok = _post_click_message(target, cx, cy)
            return bool(ok and user32.IsWindow(self.hwnd))
        return click_checked(self.hwnd, sx, sy)

    def click_home_signin(self, *, timeout: float = 10.0) -> bool:
        """Open Riot's Sign In page, using the header link or mobile menu."""
        sign_names = ("sign in", "signin", "log in")
        sign_types = (UIA_BUTTON, UIA_HYPERLINK)
        burger_names = ("burgernav", "burgernavclose")
        burger_types = (UIA_IMAGE, UIA_GROUP, UIA_BUTTON)
        deadline = time.time() + max(0.5, timeout)
        while True:
            found = self._find_visible_control(sign_names, sign_types)
            if found is not None:
                return self._click_control_rect(found[1])
            burger = self._find_visible_control(burger_names, burger_types)
            if burger is not None:
                if not self._click_control_rect(burger[1]):
                    return False
                menu_sign = self._wait_for_visible_control(
                    sign_names,
                    sign_types,
                    timeout=max(1.0, deadline - time.time()),
                    poll=0.1,
                )
                if menu_sign is None:
                    return False
                return self._click_control_rect(menu_sign[1])
            if self._uia_disabled:
                return self.click_ref(*COORD_SIGNIN)
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            time.sleep(max(0.05, min(0.12, remaining)))

    def _edit_choices(self):
        """Return UIA edit controls with their screen rectangles."""
        if not (WINDOWS and self.hwnd):
            return None
        uia = self._init_uia()
        if (
            uia is None
            or self._uia_module is None
            or self._uia_edit_condition is None
        ):
            return None
        root = self._uia_render_root()
        if root is None:
            return []
        try:
            found = root.FindAll(
                UIA_TREE_SCOPE_DESCENDANTS, self._uia_edit_condition
            )
            if found is None:
                return []
            edits: list[tuple] = []
            for index in range(found.Length):
                try:
                    element = found.GetElement(index)
                    if element is None:
                        continue
                    is_password = bool(element.CurrentIsPassword)
                    name = str(element.CurrentName or "").lower()
                    br = element.CurrentBoundingRectangle
                    rect = (
                        int(br.left),
                        int(br.top),
                        int(br.right),
                        int(br.bottom),
                    )
                except Exception:  # noqa: BLE001
                    continue
                edits.append((element, is_password, name, rect))
            return edits
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _choose_edit(edits, label: str):
        want_password = str(label).lower() == "password"
        for element, is_password, name, rect in edits:
            if want_password and (is_password or "password" in name):
                return element, is_password, name, rect
            if (
                not want_password
                and not is_password
                and ("username" in name or "email" in name)
            ):
                return element, is_password, name, rect
        if len(edits) >= 2:
            return edits[1 if want_password else 0]
        return None

    def click_field(self, label: str, *, timeout: float = 5.0) -> bool:
        """Click the username/password field using its live UIA rectangle."""
        deadline = time.time() + max(0.0, timeout)
        while True:
            edits = self._edit_choices()
            if edits is None:
                coord = (
                    COORD_PASSWORD
                    if str(label).lower() == "password"
                    else COORD_USERNAME
                )
                return self.click_ref(*coord)
            chosen = self._choose_edit(edits, label)
            if chosen is not None:
                return self._click_control_rect(chosen[3])
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            time.sleep(max(0.05, min(0.12, remaining)))

    def click_remember(self, *, timeout: float = 5.0) -> bool:
        """Toggle 'Stay signed in' using its live UIA rectangle."""
        found = self._wait_for_visible_control(
            ("stay signed in",), (UIA_CHECKBOX,), timeout=timeout
        )
        if found is None:
            if self._uia_disabled:
                return self.click_ref(*COORD_REMEMBER)
            return False
        return self._click_control_rect(found[1])

    def submit_button_enabled(self) -> bool | None:
        """Return True when the Sign In button is present and enabled.

        Riot's sign-in page renders the form before its client-side app has
        finished hydrating.  Filling too early leaves the submit button
        disabled (and the values may be reset), so the runner waits for this
        to become True before submitting.  Returns ``None`` when UIA is
        unavailable.
        """
        if not (WINDOWS and self.hwnd):
            return None
        found = self._find_visible_control(
            ("sign in", "signin", "log in"), (UIA_BUTTON,)
        )
        if found is None:
            return None
        element = found[0]
        if element is None:
            return None
        try:
            return bool(element.CurrentIsEnabled)
        except Exception:  # noqa: BLE001
            return None

    def click_submit(self, *, timeout: float = 5.0) -> bool:
        """Submit the Sign In form using the live UIA button.

        Prefers UI Automation's Invoke pattern when the button is enabled so
        a responsive cookie-consent banner cannot steal the click.  Falls
        back to dismissing the banner and clicking an uncovered point inside
        the Sign In button rectangle.
        """
        found = self._wait_for_visible_control(
            ("sign in", "signin", "log in"), (UIA_BUTTON,), timeout=timeout
        )
        if found is None:
            if self._uia_disabled:
                return self.click_ref(*COORD_SUBMIT)
            return False
        element, rect = found
        if element is not None and self._uia_module is not None:
            try:
                enabled = bool(element.CurrentIsEnabled)
            except Exception:  # noqa: BLE001
                enabled = False
            if os.environ.get("STEAMGEN_DEBUG") == "1":
                print(f"[debug] submit_enabled={enabled}", flush=True)
            if enabled:
                try:
                    pattern = element.GetCurrentPattern(
                        self._uia_module.UIA_InvokePatternId
                    )
                    invoke = pattern.QueryInterface(
                        self._uia_module.IUIAutomationInvokePattern
                    )
                    invoke.Invoke()
                    return True
                except Exception:  # noqa: BLE001
                    pass
        dismissed = self.dismiss_consent_banner(timeout=min(1.0, timeout))
        if os.environ.get("STEAMGEN_DEBUG") == "1":
            print(f"[debug] dismissed_consent={dismissed}", flush=True)
        if self._find_safe_click_point(rect) is None:
            # The consent banner has no close control on some layouts and
            # covers the Sign In button at the bottom of small viewports.
            # Scroll the page down so the button clears the fixed banner.
            for _ in range(3):
                if not self.scroll_page(-360):
                    break
                time.sleep(0.25)
                updated = self._find_visible_control(
                    ("sign in", "signin", "log in"), (UIA_BUTTON,)
                )
                if updated is None:
                    break
                rect = updated[1]
                if self._find_safe_click_point(rect) is not None:
                    break
            if os.environ.get("STEAMGEN_DEBUG") == "1":
                print(
                    f"[debug] scrolled_submit_rect={tuple(rect)} "
                    f"banner={self._consent_banner_rect()}",
                    flush=True,
                )
        return self._click_control_rect(rect, safe=True)

    def fill_text_field(self, label: str, text: str) -> bool | None:
        """Set the username/password field atomically via UI Automation.

        Returns ``True`` when the field was filled and verified, ``False`` when
        UIA was available but the field could not be set, and ``None`` when UIA
        is unavailable (caller may fall back to keystrokes).
        """
        if not (WINDOWS and self.hwnd):
            return None
        uia = self._init_uia()
        if (
            uia is None
            or self._uia_module is None
            or self._uia_edit_condition is None
        ):
            return None
        edits = self._edit_choices()
        if edits is None:
            return None
        if not edits:
            return False
        chosen = self._choose_edit(edits, label)
        if chosen is None:
            return False
        element = chosen[0]
        try:
            pattern = element.GetCurrentPattern(
                self._uia_module.UIA_ValuePatternId
            )
            value_pattern = pattern.QueryInterface(
                self._uia_module.IUIAutomationValuePattern
            )
            value_pattern.SetValue(text)
            deadline = time.time() + 0.5
            while time.time() < deadline:
                try:
                    current = str(value_pattern.CurrentValue)
                except Exception:  # noqa: BLE001
                    current = ""
                if str(label).lower() == "password":
                    if len(current) == len(str(text)):
                        return True
                elif current == str(text):
                    return True
                time.sleep(0.01)
            return False
        except Exception:  # noqa: BLE001
            return False

    def has_bad_credentials_error(self) -> bool:
        """True when Riot's inline bad-credentials message is on screen."""
        texts = self.page_texts()
        if not texts:
            return False
        return looks_like_bad_credentials(" ".join(texts))

    def warm_uia(self, *, timeout: float = 1.0, poll: float = 0.1) -> bool:
        """Initialize accessibility before submit; best-effort and silent.

        Chrome can take a few hundred ms after navigation to expose the
        renderer's accessibility tree, so retry briefly until text is visible.
        """
        deadline = time.time() + max(0.0, timeout)
        while True:
            try:
                if self.page_texts():
                    return True
            except Exception:  # noqa: BLE001
                pass
            if self._uia_disabled:
                return False
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            time.sleep(max(0.05, min(poll, remaining)))

    def captcha_challenge_prompt(self) -> str | None:
        """Return the visible hCaptcha challenge prompt, if one is showing.

        Detects the challenge either from its Skip button (the sign-in form
        has no Skip control) or from the instruction text.  Only visible
        controls inside the render widget are considered.
        """
        if not (WINDOWS and self.hwnd):
            return None
        target = self._render_target()
        if not target:
            return None
        try:
            rleft, rtop, rw, rh = window_rect(target)
        except Exception:  # noqa: BLE001
            return None
        controls = self._uia_controls((UIA_BUTTON, UIA_TEXT))
        for ctype, name, rect, _element in controls:
            if not name:
                continue
            cx = (rect[0] + rect[2]) // 2
            cy = (rect[1] + rect[3]) // 2
            if not (rleft <= cx < rleft + rw and rtop <= cy < rtop + rh):
                continue
            if ctype == UIA_BUTTON and (
                name == "skip"
                or name.startswith("skip ")
                or "skip challenge" in name
            ):
                return name
            if ctype == UIA_TEXT and any(
                marker in name for marker in CAPTCHA_CHALLENGE_TEXT_MARKERS
            ):
                return name
        return None

    def has_captcha_challenge(self) -> bool:
        """True when Riot's hCaptcha widget is showing a visible challenge."""
        if self.captcha_challenge_prompt():
            return True
        try:
            texts = self.page_texts()
        except Exception:  # noqa: BLE001
            return False
        for text in texts:
            lowered = text.lower()
            if any(
                marker in lowered for marker in CAPTCHA_CHALLENGE_TEXT_MARKERS
            ):
                return True
        return False

    def save_challenge_image(self, path) -> bool:
        """Save only the hCaptcha challenge card for offline solver work.

        The crop is derived from the Skip button rectangle and stays strictly
        inside the challenge card, so credential fields behind the overlay are
        never included.  Never called for uploads in normal runs.
        """
        if not (WINDOWS and self.hwnd):
            return False
        skip_rect = None
        for _ctype, name, rect, _element in self._uia_controls((UIA_BUTTON,)):
            if (
                name == "skip"
                or name.startswith("skip ")
                or "skip challenge" in name
            ):
                skip_rect = rect
                break
        if skip_rect is None:
            return False
        img = self._capture_image()
        if img is None:
            return False
        w, h = img.size
        left, top, _ww, _hh = window_rect(self.hwnd)
        skip_right = int(skip_rect[2]) - left
        skip_bottom = int(skip_rect[3]) - top
        x1 = max(0, skip_right - 502)
        x2 = min(w, skip_right + 4)
        y2 = min(h, skip_bottom + 8)
        y1 = max(0, y2 - 564)
        if x2 <= x1 or y2 <= y1:
            return False
        try:
            from pathlib import Path  # noqa: PLC0415

            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            img.crop((x1, y1, x2, y2)).save(target)
            return True
        except Exception:  # noqa: BLE001
            return False

    def wait_for_login_outcome(
        self,
        prefixes: tuple[str, ...] | list[str],
        *,
        timeout: float = 30.0,
        poll: float = 0.05,
        uia_poll: float = 0.15,
    ) -> tuple[str | None, str | None]:
        """Wait for a title outcome or Riot's visible rejection message.

        Returns ``(title_prefix, None)`` on a title match, ``(None,
        LOGIN_ERROR_BAD_CREDENTIALS)`` when the inline rejection text appears,
        or ``(None, None)`` on timeout.  The title is checked first so a
        successful redirect always wins.
        """
        items = list(prefixes)
        needles = [str(p).lower() for p in items]
        started = time.time()
        deadline = started + max(0.0, timeout)
        next_uia = 0.0
        debug = os.environ.get("STEAMGEN_DEBUG") == "1"
        next_debug = 0.0
        last_debug_title = None
        while True:
            raw_title = self.title()
            if debug and raw_title != last_debug_title:
                print(f"[debug] outcome title={raw_title!r}", flush=True)
                last_debug_title = raw_title
            title = raw_title.lower()
            for prefix, needle in zip(items, needles):
                if title.startswith(needle):
                    return prefix, None
            now = time.time()
            if debug and now >= next_debug:
                texts = self.page_texts()
                lowered = " ".join(texts).lower()
                hits = [
                    word
                    for word in (
                        "captcha",
                        "human",
                        "verify",
                        "challenge",
                        "skip",
                        "accept",
                        "reject",
                        "incorrect",
                        "error",
                        "try again",
                        "too many",
                        "locked",
                        "suspended",
                    )
                    if word in lowered
                ]
                try:
                    enabled = self.submit_button_enabled()
                except Exception:  # noqa: BLE001
                    enabled = "err"
                print(
                    f"[debug] wait t={now - started:.2f}s enabled={enabled} "
                    f"texts={len(texts)} hits={hits}",
                    flush=True,
                )
                next_debug = now + 0.5
            if now >= next_uia:
                if self.has_bad_credentials_error():
                    return None, LOGIN_ERROR_BAD_CREDENTIALS
                try:
                    if self.has_captcha_challenge():
                        return None, LOGIN_ERROR_CAPTCHA_CHALLENGE
                except Exception:  # noqa: BLE001
                    pass
                next_uia = now + max(0.05, uia_poll)
            remaining = deadline - time.time()
            if remaining <= 0:
                return None, None
            time.sleep(max(0.05, min(poll, remaining)))

    def _capture_image(self):
        """Capture the window: PrintWindow off-screen, ImageGrab when visible."""
        if self.background:
            return _capture_printwindow(self.hwnd)
        try:
            from PIL import ImageGrab  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return None
        left, top, w, h = window_rect(self.hwnd)
        if w <= 0 or h <= 0:
            return None
        try:
            return ImageGrab.grab(bbox=(left, top, left + w, top + h))
        except Exception:  # noqa: BLE001
            return None

    def _signin_button_visible(self) -> bool:
        """True when the red homepage SIGN IN button has painted."""
        if not WINDOWS:
            return False
        img = self._capture_image()
        if img is None:
            return False
        w, h = img.size
        if w <= 0 or h <= 0:
            return False
        x1 = max(0, int(SIGNIN_BUTTON_BOX[0] * (w / REF_SIZE[0])))
        y1 = max(0, int(SIGNIN_BUTTON_BOX[1] * (h / REF_SIZE[1])))
        x2 = min(w, int(SIGNIN_BUTTON_BOX[2] * (w / REF_SIZE[0])))
        y2 = min(h, int(SIGNIN_BUTTON_BOX[3] * (h / REF_SIZE[1])))
        if x2 <= x1 or y2 <= y1:
            return False
        try:
            data = img.crop((x1, y1, x2, y2)).convert("RGB").tobytes()
        except Exception:  # noqa: BLE001
            return False
        red = total = 0
        for i in range(0, len(data) - 2, 12):  # sample every 4th pixel
            r, g, b = data[i], data[i + 1], data[i + 2]
            total += 1
            if r > 150 and r > g * 1.4 and r > b * 1.4:
                red += 1
        return total > 0 and (red / total) >= 0.25

    def wait_for_signin_button(self, *, timeout: float = 25.0, poll: float = 0.15) -> bool:
        """Wait until the Riot homepage exposes its Sign In entry point.

        On wide layouts that is the red header link; on narrow layouts (such as
        a 1024px runner desktop) it is the hamburger menu that opens the link.
        """
        deadline = time.time() + max(0.0, timeout)
        names = ("sign in", "signin", "log in", "burgernav")
        types = (UIA_BUTTON, UIA_HYPERLINK, UIA_IMAGE, UIA_GROUP)
        while True:
            if self._find_visible_control(names, types) is not None:
                return True
            if self._uia_disabled and self._signin_button_visible():
                return True
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            time.sleep(max(0.05, min(poll, remaining)))

    def _render_target(self) -> int | None:
        """Resolve the live render widget; Chrome recreates it on navigation."""
        if not (WINDOWS and self.hwnd and user32.IsWindow(self.hwnd)):
            return None
        target = _find_render_widget(self.hwnd)
        if not target and self.render_hwnd and user32.IsWindow(self.render_hwnd):
            target = self.render_hwnd
        self.render_hwnd = target
        return target

    def focus(self) -> bool:
        if self.background:
            ready = bool(WINDOWS and user32.IsWindow(self.hwnd) and self._render_target())
            if ready:
                # Let the newly painted page settle before the first click.
                time.sleep(0.08)
            return ready
        return maximize_and_focus(self.hwnd)

    def click_ref(self, ix: float, iy: float) -> bool:
        if self.background:
            target = self._render_target()
            if not target:
                return False
            sx, sy = to_screen(ix, iy, window_rect(self.hwnd))
            cleft, ctop, cw, ch = window_rect(target)
            cx, cy = sx - cleft, sy - ctop
            if not (0 <= cx < cw and 0 <= cy < ch):
                raise ValueError(
                    f"background click outside render widget: {(cx, cy)} not in {(cw, ch)}"
                )
            ok = _post_click_message(target, cx, cy)
            return bool(ok and user32.IsWindow(self.hwnd))
        x, y = to_screen(ix, iy, window_rect(self.hwnd))
        return click_checked(self.hwnd, x, y)

    def type_text(self, text: str) -> bool:
        if self.background:
            target = self._render_target()
            return bool(
                target
                and _post_text_messages(target, text)
                and user32.IsWindow(self.hwnd)
            )
        return type_text_checked(self.hwnd, text)

    def has_auth_session(self) -> bool:
        """True when the dedicated profile has a stored Riot login session."""
        return profile_has_auth_session(self.profile_dir)

    def wait_for_auth_session(
        self, *, timeout: float = 3.0, poll: float = 0.05
    ) -> bool:
        """Wait until the Riot session cookie is visible, usually <1s."""
        deadline = time.time() + max(0.0, timeout)
        while True:
            if self.has_auth_session():
                return True
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            time.sleep(max(0.05, min(poll, remaining)))

    def snapshot(self, name: str, *, redact: tuple[tuple[int, int, int, int], ...] = ()) -> Path | None:
        """Save a window screenshot with optional reference-coordinate redactions."""
        if not WINDOWS:
            return None
        try:
            from PIL import ImageDraw  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return None
        img = self._capture_image()
        if img is None:
            return None
        w, h = img.size
        if w <= 0 or h <= 0:
            return None
        if redact:
            draw = ImageDraw.Draw(img)
            for box in redact:
                x1 = int(box[0] * (w / REF_SIZE[0]))
                y1 = int(box[1] * (h / REF_SIZE[1]))
                x2 = int(box[2] * (w / REF_SIZE[0]))
                y2 = int(box[3] * (h / REF_SIZE[1]))
                draw.rectangle([x1, y1, x2, y2], fill=(60, 60, 60))
            _, win_top, win_w, win_h = window_rect(self.hwnd)
            reference_geometry = (
                abs(win_w - REF_SIZE[0]) <= 32
                and abs(win_h - REF_SIZE[1]) <= 32
            )
            if not reference_geometry:
                # Small/responsive layouts move the form outside the reference
                # band.  Redact the live edit-field rectangles (and a
                # full-width band around them) so credentials can never leak
                # into a saved snapshot.
                edits = self._edit_choices() or []
                rects = [edit[3] for edit in edits if edit and edit[3]]
                if rects:
                    top = min(rect[1] for rect in rects)
                    bottom = max(rect[3] for rect in rects)
                    band_y1 = max(0, top - win_top - 24)
                    band_y2 = min(h, bottom - win_top + 24)
                    draw.rectangle([0, band_y1, w, band_y2], fill=(60, 60, 60))
                else:
                    draw.rectangle(
                        [0, int(h * 0.15), w, int(h * 0.85)],
                        fill=(60, 60, 60),
                    )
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
            user32.PostMessageW(self.hwnd, _WM_CLOSE, 0, 0)
        except Exception:  # noqa: BLE001
            pass
        # Give Chrome time to close gracefully so cookies are flushed.
        deadline = time.time() + 1.5
        while time.time() < deadline:
            try:
                if not user32.IsWindow(self.hwnd):
                    break
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.05)
        time.sleep(0.05)
        try:
            subprocess.run(  # noqa: S603,S607
                ["taskkill", "/PID", str(self.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
            )
        except Exception:  # noqa: BLE001
            pass
        prune_profile_bloat(self.profile_dir)
        if self.desktop_handle:
            try:
                time.sleep(0.02)
                user32.CloseDesktop(self.desktop_handle)
            except Exception:  # noqa: BLE001
                pass
            self.desktop_handle = None
