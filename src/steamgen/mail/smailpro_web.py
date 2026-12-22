"""SmailPro web inbox automation (no API key, no visible browser window).

Opening ``https://smailpro.com/temporary-email`` in a brand-new browser
profile auto-creates a pooled Gmail address a few seconds after load: the
page's own code kicks off ``generate(true)`` and solves its invisible
Turnstile in the background.  This module drives that flow through CDP:

  1. launch Edge/Chrome with a fresh user-data-dir and remote debugging;
  2. keep the window off-screen and non-activating (``SW_SHOWNOACTIVATE``),
     so it never steals focus or tabs the user out of their app;
  3. read the auto-created address from IndexedDB (``EmailDatabase``);
  4. poll the inbox with the page's own signed-payload fetches;
  5. open a Steam verification mail in the page UI and read its HTML body
     from the message modal iframe.

Turnstile only passes when the page is *visible* (``document.visibilityState
== "visible"``); headless Chromium is detected and stalls at "Generating...".
A normal window parked off-screen satisfies both visibility and invisibility.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import requests

from steamgen import netproxy
from steamgen.cdp import CDP
from steamgen.jsonstore import update_json_list
from steamgen.mail import smailpro as sp
from steamgen.netports import free_port, release_port
from steamgen.paths import ROOT
from steamgen.win_desktop import (  # noqa: F401 - HiddenDesktopError used by launcher
    HiddenDesktopError,
    launch_on_hidden_desktop,
)

URL = "https://smailpro.com/temporary-email"
LEDGER = ROOT / "artifacts" / "emails" / "smailpro_web_addresses.json"
BROWSER_ENV = "SMAILPRO_BROWSER"
NOISE_ADDRESSES = {"random@gmail.com", "example@gmail.com"}
_ADDR_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_STEAM_HINTS = ("newaccountverification", "AccountCreationEmailVerification", "completesignup")


class SmailProWebError(RuntimeError):
    """SmailPro web automation could not start, create, or read a mailbox."""


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------
def parse_addresses(text: str) -> list[str]:
    """Unique e-mail addresses in ``text``, excluding site placeholder noise."""
    out: list[str] = []
    for match in _ADDR_RE.findall(text or ""):
        low = match.lower()
        if low in NOISE_ADDRESSES or low in out:
            continue
        out.append(low)
    return out


def steam_link_from_html(html: str) -> str | None:
    """Return the Steam verification URL found in a mail body.

    Mail bodies arrive in several shapes depending on the upstream provider:
    plain HTML, HTML-escaped or JSON-escaped text, quoted-printable soft-wrapped
    lines, or a tracking URL with the real link inside a URL-encoded query
    parameter.  Try all of those before giving up.
    """
    if not html:
        return None
    from html import unescape
    from urllib.parse import unquote

    variants: list[str] = [html]
    jsonish = (
        html.replace("\\/", "/")
        .replace('\\"', '"')
        .replace("\\u0026", "&")
        .replace("\\u002F", "/")
        .replace("\\u003d", "=")
        .replace("\\u003D", "=")
    )
    variants.append(jsonish)
    variants.append(re.sub(r"=\r?\n", "", html))
    variants.append(unescape(html))
    variants.append(unescape(unescape(html)))
    variants.append(unescape(unescape(jsonish)))
    variants.append(unquote(variants[-1]))
    # A body that is itself base64 (or a MIME part) is cheap to check.
    compact = re.sub(r"\s+", "", html)
    if len(compact) >= 40 and re.fullmatch(r"[A-Za-z0-9+/]+=*", compact):
        try:
            import base64

            decoded = base64.b64decode(compact, validate=False).decode(
                "utf-8", "replace"
            )
            if decoded:
                variants.append(decoded)
        except Exception:  # noqa: BLE001 - best-effort decoding only
            pass

    direct_re = re.compile(
        r"https?://(?:[A-Za-z0-9-]+\.)*(?:steampowered\.com|steamcommunity\.com)"
        r"/[^\s\"'<>]+",
        re.I,
    )
    for text in variants:
        direct = [
            unescape(unescape(m)).rstrip(".,);]'\"\\")
            for m in direct_re.findall(text)
        ]
        for hint in _STEAM_HINTS:
            for candidate in direct:
                if hint in candidate:
                    return candidate
        if direct:
            return direct[0]
    for text in variants:
        link = sp.steam_verification_link({"body": text})
        if link:
            return link
    # Fall back to any absolute link with a known hint even if the HTML is
    # double-encoded or wrapped in a redirect query.
    for text in variants:
        links = [
            l.rstrip(".,);]'\"") for l in sp.extract_links({"body": text})
        ]
        for hint in _STEAM_HINTS:
            for candidate in links:
                if hint in candidate and "steampowered.com" in candidate:
                    return candidate
    return None


def _inbox_api_base(address: str) -> str:
    """Sonjj inbox endpoint for a temporary address domain."""
    dom = str(address or "").split("@")[-1].lower()
    if dom in ("gmail.com", "googlemail.com"):
        return "https://api.sonjj.com/v1/temp_gmail"
    if (
        dom.startswith("outlook.")
        or dom.startswith("hotmail.")
        or dom in ("live.com", "msn.com")
    ):
        return "https://api.sonjj.com/v1/temp_outlook"
    return "https://api.sonjj.com/v1/temp_email"


def _turnstile_iframe_rect(snapshot: dict) -> list[float] | None:
    """Find the visible Cloudflare Turnstile widget rect in a DOMSnapshot.

    Datacenter IPs (e.g. GitHub-hosted runners) get an interactive
    "Verify you are human" checkbox instead of the invisible auto-solving
    widget.  The widget iframe lives in a closed shadow root, so regular
    ``document.querySelectorAll`` cannot see it; ``DOMSnapshot`` flattens
    shadow DOM and includes layout bounds.
    """
    strings = snapshot.get("strings") or []

    def text(idx: Any) -> str:
        if isinstance(idx, int) and 0 <= idx < len(strings):
            return str(strings[idx])
        return str(idx)

    for doc in snapshot.get("documents") or []:
        if not isinstance(doc, dict):
            continue
        nodes = doc.get("nodes") or {}
        layouts = doc.get("layout") or {}
        if not isinstance(nodes, dict) or not isinstance(layouts, dict):
            continue
        bounds = layouts.get("bounds") or []
        rect_by_node: dict[int, Any] = {}
        for pos, node_idx in enumerate(layouts.get("nodeIndex") or []):
            if isinstance(node_idx, int) and pos < len(bounds):
                rect_by_node[node_idx] = bounds[pos]
        names = nodes.get("nodeName") or []
        attr_lists = nodes.get("attributes") or []
        for idx, name_idx in enumerate(names):
            if text(name_idx) != "IFRAME":
                continue
            attrs = attr_lists[idx] if idx < len(attr_lists) else []
            joined = " ".join(text(v) for v in (attrs or []))
            if "challenges.cloudflare.com" not in joined:
                continue
            if "Widget containing a Cloudflare security challenge" not in joined:
                continue
            rect = rect_by_node.get(idx)
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            try:
                x, y, w, h = (float(v) for v in rect)
            except (TypeError, ValueError):
                continue
            if w > 0 and h > 0:
                return [x, y, w, h]
    return None


def select_email_entry(rows: list[dict], address: str | None = None) -> dict | None:
    """Pick the relevant entry out of ``EmailDatabase.emails`` rows."""
    good = [r for r in rows if isinstance(r, dict) and r.get("address") and r.get("key")]
    if address:
        for row in good:
            if str(row["address"]).lower() == address.strip().lower():
                return row
        return None
    if not good:
        return None
    return max(good, key=lambda r: int(r.get("timestamp") or 0))


def find_browser() -> str:
    """Locate a Chromium browser binary (env override first)."""
    override = (os.environ.get(BROWSER_ENV) or "").strip()
    if override:
        if Path(override).exists():
            return override
        raise SmailProWebError(f"{BROWSER_ENV} does not exist: {override}")
    candidates: list[str] = []
    if sys.platform == "win32":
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
    raise SmailProWebError("no Chromium browser found (set SMAILPRO_BROWSER)")


def _free_port() -> int:
    return free_port()


def _save_ledger(row: dict) -> None:
    """Persist the address + signed key so the inbox survives profile loss.

    Parallel runs share this ledger, so serialize the read-modify-write with
    ``update_json_list`` (thread + OS file lock and atomic replace).
    """
    try:
        def _merge(rows: list[Any]) -> list[Any]:
            kept = [
                r for r in rows
                if isinstance(r, dict) and r.get("email") != row.get("email")
            ]
            kept.append(row)
            return kept

        update_json_list(LEDGER, _merge)
    except Exception:  # noqa: BLE001 - never fail the run over a ledger write
        pass


# ---------------------------------------------------------------------------
# Win32 window parking (keep the browser off-screen and out of focus)
# ---------------------------------------------------------------------------
def _park_windows_offscreen(pid: int, x: int = -2400, y: int = -1200, w: int = 1280, h: int = 900) -> int:
    """Move every top-level Chromium window of ``pid`` off-screen without activation."""
    if sys.platform != "win32":
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        hwnds: list[int] = []

        def _cb(hwnd: int, _lp: int) -> bool:
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid:
                cls = ctypes.create_unicode_buffer(128)
                user32.GetClassNameW(hwnd, cls, 128)
                if cls.value.startswith("Chrome_WidgetWin"):
                    hwnds.append(int(hwnd))
            return True

        user32.EnumWindows(proto(_cb), 0)
        SW_SHOWNOACTIVATE = 4
        SWP_NOACTIVATE = 0x0010
        SWP_NOZORDER = 0x0004
        SWP_SHOWWINDOW = 0x0040
        moved = 0
        for hwnd in hwnds:
            title = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, title, 256)
            if not title.value:
                continue
            user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            user32.SetWindowPos(
                hwnd, 0, x, y, w, h,
                SWP_NOACTIVATE | SWP_NOZORDER | SWP_SHOWWINDOW,
            )
            moved += 1
        return moved
    except Exception:  # noqa: BLE001 - best effort only
        return 0


def _kill_tree(pid: int) -> None:
    if not pid:
        return
    try:
        if sys.platform == "win32":
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True, timeout=10, creationflags=flags,
            )
        else:
            os.kill(pid, 15)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# page JavaScript
# ---------------------------------------------------------------------------
_DB_OPEN = """
  const openDb = () => new Promise((res, rej) => {
    const r = indexedDB.open('EmailDatabase');
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
"""

_JS_DB_EMAILS = """(async () => {
%s
  try {
    const dbs = await indexedDB.databases();
    if (!dbs.some(d => d.name === 'EmailDatabase')) return '[]';
    const db = await openDb();
    if (!db.objectStoreNames.contains('emails')) { db.close(); return '[]'; }
    const rows = await new Promise((res, rej) => {
      const r = db.transaction('emails').objectStore('emails').getAll();
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
    db.close();
    return JSON.stringify(rows);
  } catch (e) { return JSON.stringify({error: String(e && e.message || e)}); }
})()""" % _DB_OPEN

_JS_INBOX = """(async () => {
%s
  const apiBase = (addr) => {
    const dom = String(addr || '').split('@')[1].toLowerCase();
    if (dom === 'gmail.com' || dom === 'googlemail.com') return 'https://api.sonjj.com/v1/temp_gmail';
    if (dom.startsWith('outlook.') || dom.startsWith('hotmail.') || dom === 'live.com' || dom === 'msn.com')
      return 'https://api.sonjj.com/v1/temp_outlook';
    return 'https://api.sonjj.com/v1/temp_email';
  };
  try {
    const explicit = %s;
    let e = null;
    if (explicit && explicit.address && explicit.key) {
      e = {address: explicit.address, timestamp: explicit.timestamp || 0, key: explicit.key};
    } else {
      const db = await openDb();
      const emails = await new Promise((res, rej) => {
        const r = db.transaction('emails').objectStore('emails').getAll();
        r.onsuccess = () => res(r.result);
        r.onerror = () => rej(r.error);
      });
      db.close();
      const wanted = explicit && explicit.address ? explicit.address : null;
      e = wanted
        ? emails.find(x => String(x.address || '').toLowerCase() === wanted.toLowerCase())
        : emails.slice().sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0))[0];
    }
    if (!e) return JSON.stringify({error: 'no email in EmailDatabase'});
    const pr = await fetch('/app/inbox', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify([{address: e.address, timestamp: e.timestamp, key: e.key}]),
    });
    if (!pr.ok) {
      return JSON.stringify({error: 'inbox payload HTTP ' + pr.status,
                             text: (await pr.text()).slice(0, 300), address: e.address});
    }
    const payloads = await pr.json();
    const out = {address: e.address, timestamp: e.timestamp, key: e.key, messages: [], debug: []};
    const base = apiBase(e.address);
    for (const item of (payloads || [])) {
      if (!item || !item.payload) continue;
      const resp = await fetch(base + '/inbox?payload=' + encodeURIComponent(item.payload));
      const text = await resp.text();
      let data = null;
      try { data = JSON.parse(text); } catch (err) {}
      if (data && Array.isArray(data.messages)) {
        for (const m of data.messages) out.messages.push(m);
      } else {
        out.debug.push({status: resp.status, text: text.slice(0, 200)});
      }
    }
    return JSON.stringify(out);
  } catch (e) {
    return JSON.stringify({error: String(e && e.message || e)});
  }
})()"""

_JS_OPEN_MESSAGE = """(() => {
  try {
    let inbox = null;
    for (const el of document.querySelectorAll('[x-data]')) {
      try {
        const d = window.Alpine && window.Alpine.$data(el);
        if (d && typeof d.showMessage === 'function') { inbox = d; break; }
      } catch (e) {}
    }
    if (!inbox) return JSON.stringify({error: 'no Alpine inbox component'});
    const mid = %s;
    const sel = inbox.selectedEmail;
    const collect = () => {
      const all = [];
      for (const el of document.querySelectorAll('[x-data]')) {
        try {
          const d = window.Alpine.$data(el);
          if (d && d.selectedEmail && Array.isArray(d.selectedEmail.messages))
            all.push(...d.selectedEmail.messages);
        } catch (e) {}
      }
      return all;
    };
    let list = (sel && Array.isArray(sel.messages)) ? sel.messages : [];
    if (!list.some(m => String(m.mid) === mid)) list = collect();
    const msg = list.find(m => String(m.mid) === mid);
    if (!msg) return JSON.stringify({error: 'message not found in page', mids: list.map(m => String(m.mid))});
    inbox.showMessage(msg);
    return JSON.stringify({opened: true, hasBody: !!msg.body});
  } catch (e) {
    return JSON.stringify({error: String(e && e.message || e)});
  }
})()"""

_JS_START_MSG_CAPTCHA = """(() => {
  window.__smMsg = {pending: true, token: '', error: ''};
  try {
    let inbox = null;
    for (const el of document.querySelectorAll('[x-data]')) {
      try {
        const d = window.Alpine && window.Alpine.$data(el);
        if (d && typeof d.captcha === 'function' && typeof d.checkTypeEmail === 'function') {
          inbox = d; break;
        }
      } catch (e) {}
    }
    if (!inbox) {
      window.__smMsg = {pending: false, token: '', error: 'no Alpine inbox component'};
      return JSON.stringify(window.__smMsg);
    }
    Promise.resolve(inbox.captcha('message')).then(t => {
      window.__smMsg = {pending: false, token: t || '', error: t ? '' : 'empty captcha token'};
    }).catch(e => {
      window.__smMsg = {pending: false, token: '', error: 'captcha: ' + String(e && e.message || e)};
    });
    return JSON.stringify({pending: true});
  } catch (e) {
    window.__smMsg = {pending: false, token: '', error: String(e && e.message || e)};
    return JSON.stringify(window.__smMsg);
  }
})()"""

_JS_MSG_CAPTCHA_STATE = "JSON.stringify(window.__smMsg || {pending: false, token: '', error: 'not started'})"

_JS_FETCH_MESSAGE = """(async () => {
  try {
    const email = %s, mid = %s, key = %s, token = %s;
    const u = '/app/message?email=' + encodeURIComponent(email)
      + '&mid=' + encodeURIComponent(mid) + '&key=' + encodeURIComponent(key);
    const r = await fetch(u, {headers: {'Content-Type': 'application/json', 'x-captcha': token}});
    const p = await r.text();
    if (!r.ok) return JSON.stringify({error: 'app/message HTTP ' + r.status, text: p.slice(0, 200)});
    const dom = String(email || '').split('@')[1].toLowerCase();
    let base = 'https://api.sonjj.com/v1/temp_email/message';
    if (dom === 'gmail.com' || dom === 'googlemail.com') base = 'https://api.sonjj.com/v1/temp_gmail/message';
    else if (dom.startsWith('outlook.') || dom.startsWith('hotmail.') || dom === 'live.com' || dom === 'msn.com')
      base = 'https://api.sonjj.com/v1/temp_outlook/message';
    const r2 = await fetch(base + '?payload=' + encodeURIComponent(p));
    const t2 = await r2.text();
    let data = null;
    try { data = JSON.parse(t2); } catch (e) {}
    if (!r2.ok || !data) return JSON.stringify({error: 'message fetch HTTP ' + r2.status, text: t2.slice(0, 200)});
    const candidates = [];
    for (const k of ['body', 'html', 'text', 'content']) {
      const v = data[k];
      if (typeof v === 'string' && v.length) candidates.push(v);
    }
    candidates.sort((a, b) => b.length - a.length);
    return JSON.stringify({body: candidates[0] || '', keys: Object.keys(data)});
  } catch (e) {
    return JSON.stringify({error: String(e && e.message || e)});
  }
})()"""

_JS_READ_MESSAGE = """(() => {
  let body = '';
  let modalOpen = false;
  try {
    for (const el of document.querySelectorAll('[x-data]')) {
      try {
        const d = window.Alpine && window.Alpine.$data(el);
        if (!d) continue;
        if (d.selectedMessage) {
          modalOpen = true;
          if (typeof d.selectedMessage.body === 'string' && d.selectedMessage.body.length > body.length)
            body = d.selectedMessage.body;
        }
        if (typeof d.selectedEmail === 'object' && d.selectedEmail && Array.isArray(d.selectedEmail.messages)) {
          for (const m of d.selectedEmail.messages) {
            if (m && typeof m.body === 'string' && m.body.length > body.length) body = m.body;
          }
        }
      } catch (e) {}
    }
  } catch (e) {}
  if (!body) {
    const frames = [...document.querySelectorAll('iframe[srcdoc]')]
      .map(f => f.getAttribute('srcdoc') || '');
    frames.sort((a, b) => b.length - a.length);
    body = frames[0] || '';
  }
  return JSON.stringify({body, modalOpen});
})()"""

_JS_STATE = """(() => {
  const t = document.body.innerText || '';
  return JSON.stringify({
    url: location.href,
    title: document.title,
    vis: document.visibilityState,
    focus: document.hasFocus(),
    ready: document.readyState,
    text: t.slice(0, 4000),
  });
})()"""


class SmailProWebInbox:
    """Drive a fresh, off-screen browser profile on smailpro.com.

    Use ``start()`` (or context manager) then read ``email``; poll mail with
    ``wait_for_steam_link()``.  The browser stays alive for the lifetime of
    the object so the pooled inbox remains readable.
    """

    def __init__(
        self,
        *,
        browser_path: str | None = None,
        port: int | None = None,
        profile_dir: str | Path | None = None,
        keep_browser: bool = False,
        keep_profile: bool = False,
        address: str | None = None,
        timestamp: int = 0,
        key: str = "",
        log: Callable[[str], None] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.browser_path = browser_path
        self.port = int(port or _free_port())
        self._explicit_profile = str(profile_dir) if profile_dir else None
        self.profile_dir = self._explicit_profile or str(
            Path(tempfile.gettempdir()) / "steamgen-smailpro" / uuid.uuid4().hex[:12]
        )
        self.keep_browser = keep_browser
        self.keep_profile = keep_profile
        self.log = (
            (lambda msg: log(netproxy.redact(msg)))
            if log
            else (lambda msg: None)
        )
        self.startup_timeout = timeout
        self.proc: subprocess.Popen | None = None
        self._hidden: object | None = None
        self.cdp: CDP | None = None
        self.target_id: str | None = None
        self.requested_address: str | None = address.strip().lower() if address else None
        self.email: str | None = address.strip().lower() if address else None
        self.timestamp: int = int(timestamp or 0)
        self.key: str = key or ""
        self._explicit_mailbox = bool(address and key)
        self._http: requests.Session | None = None

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "SmailProWebInbox":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self, wait_address: float | None = None) -> dict:
        """Launch the fresh profile and wait for the auto-created address."""
        browser = self.browser_path or find_browser()
        Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
        self.log(f"smailpro: launching fresh off-screen profile on port {self.port}")
        flags = [
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-features=Translate,CalculateNativeWinOcclusion",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-background-timer-throttling",
            "--window-size=1280,900",
            "--window-position=-2000,-1200",
            *netproxy.browser_proxy_args(),
            "--new-window",
            URL,
        ]
        self._hidden = None
        if sys.platform == "win32":
            # Isolated hidden desktop: its windows never appear on the user's
            # screen or taskbar and cannot take the foreground, while Chromium
            # still renders normally (visibilityState visible, Turnstile ok).
            try:
                self._hidden = launch_on_hidden_desktop(browser, flags)
            except HiddenDesktopError as exc:
                raise SmailProWebError(str(exc)) from None
            self.proc = self._hidden
        else:
            kwargs: dict[str, Any] = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                                      "stdin": subprocess.DEVNULL}
            try:
                self.proc = subprocess.Popen([browser, *flags], **kwargs)
            except OSError as exc:
                raise SmailProWebError(f"could not start browser: {exc}") from None
            time.sleep(0.8)
            _park_windows_offscreen(self.proc.pid)

        tg = self._wait_page_target()
        self.target_id = tg.get("id")
        self.cdp = CDP(tg["webSocketDebuggerUrl"], timeout=25.0)
        for method in ("Runtime.enable", "Page.enable", "Network.enable"):
            self.cdp.send(method)
        # Load the page ourselves if launch opened something else.
        if "smailpro.com" not in (tg.get("url") or ""):
            self.cdp.send("Page.navigate", {"url": URL})
        if self._hidden is None:
            _park_windows_offscreen(self.proc.pid)
        if self._explicit_mailbox:
            # Re-attached to a saved mailbox: give the page a moment to load
            # its JS/CORS context, then use the saved address without waiting
            # for the fresh profile's auto-created address.
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                try:
                    ready = self._eval(
                        "location.href.includes('smailpro.com') && document.readyState === 'complete'"
                    )
                    if ready:
                        break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.4)
            time.sleep(1.0)
            return {
                "email": self.email,
                "timestamp": self.timestamp,
                "key": self.key,
                "provider": "gmail",
                "kind": "alias",
                "source": "smailpro_web_restored",
            }
        timeout = self.startup_timeout if wait_address is None else wait_address
        return self.wait_for_address(timeout=timeout)

    def _wait_page_target(self) -> dict:
        deadline = time.monotonic() + max(5.0, self.startup_timeout)
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                targets = requests.get(
                    f"http://127.0.0.1:{self.port}/json/list", timeout=3
                ).json()
                pages = [t for t in targets if t.get("type") == "page"]
                for t in pages:
                    if "smailpro.com" in (t.get("url") or ""):
                        return t
                if pages:
                    return pages[0]
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            time.sleep(0.4)
        raise SmailProWebError(f"browser CDP target not found on port {self.port}: {last_err}")

    def close(self) -> None:
        if self._http is not None:
            try:
                self._http.close()
            except Exception:  # noqa: BLE001
                pass
            self._http = None
        if self.cdp is not None:
            try:
                self.cdp.close()
            except Exception:  # noqa: BLE001
                pass
            self.cdp = None
        if self.proc is not None and not self.keep_browser:
            if self._hidden is not None:
                self._hidden.terminate()
                self._hidden = None
            else:
                _kill_tree(self.proc.pid)
            self.proc = None
        if not self._explicit_profile and not self.keep_profile and not self.keep_browser:
            time.sleep(0.4)
            for _ in range(5):
                shutil.rmtree(self.profile_dir, ignore_errors=True)
                if not Path(self.profile_dir).exists():
                    break
                time.sleep(0.4)
        release_port(self.port)

    # -- CDP helpers -------------------------------------------------------
    def _eval(self, expression: str, timeout: float = 40.0) -> Any:
        if self.cdp is None:
            raise SmailProWebError("browser not started")
        result = self.cdp.send(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
            timeout=timeout,
        )
        if "exceptionDetails" in result:
            detail = result["exceptionDetails"]
            desc = (detail.get("exception") or {}).get("description") or detail.get("text")
            raise SmailProWebError(f"page JS error: {desc}")
        return result.get("result", {}).get("value")

    def _reconnect(self) -> bool:
        """Re-open the CDP websocket to the smailpro page if it dropped."""
        if self.cdp is not None:
            try:
                self.cdp.close()
            except Exception:  # noqa: BLE001
                pass
            self.cdp = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                targets = requests.get(
                    f"http://127.0.0.1:{self.port}/json/list", timeout=3
                ).json()
            except Exception:  # noqa: BLE001
                targets = []
            pages = [t for t in targets if t.get("type") == "page"]
            pick = next((t for t in pages if "smailpro.com" in (t.get("url") or "")), None)
            pick = pick or (pages[0] if pages else None)
            if pick and pick.get("webSocketDebuggerUrl"):
                try:
                    self.cdp = CDP(pick["webSocketDebuggerUrl"], timeout=25.0)
                    for method in ("Runtime.enable", "Page.enable", "Network.enable"):
                        self.cdp.send(method)
                    return True
                except Exception:  # noqa: BLE001
                    self.cdp = None
            time.sleep(0.4)
        return False

    def state(self) -> dict:
        raw = self._eval(_JS_STATE)
        try:
            return json.loads(raw) if isinstance(raw, str) else (raw or {})
        except ValueError:
            return {"raw": raw}

    def _db_emails(self) -> list[dict]:
        raw = self._eval(_JS_DB_EMAILS)
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            return []
        if isinstance(data, dict):
            raise SmailProWebError(f"EmailDatabase read failed: {data.get('error')}")
        return [row for row in (data or []) if isinstance(row, dict)]

    def _read_entry(self) -> dict | None:
        rows = self._db_emails()
        entry = select_email_entry(rows, self.requested_address)
        if entry is None:
            return None
        self.email = str(entry["address"]).lower()
        self.timestamp = int(entry.get("timestamp") or 0)
        self.key = str(entry.get("key") or "")
        return entry

    def _click_turnstile_checkbox(self) -> bool:
        """Click the interactive Turnstile checkbox if the widget is visible.

        Uses CDP DOMSnapshot + Input.dispatchMouseEvent, which act only inside
        the hidden-desktop browser (no OS-level input or focus change).
        Returns True when a click was dispatched.
        """
        if self.cdp is None:
            return False
        snapshot = self.cdp.send(
            "DOMSnapshot.captureSnapshot",
            {"computedStyles": [], "includePaintOrder": False, "includeDOMRects": True},
            timeout=20.0,
        )
        rect = _turnstile_iframe_rect(snapshot)
        if not rect:
            return False
        x, y, w, h = rect
        # Standard interactive widget is 300x65; the checkbox sits on the left.
        click_x = x + min(20.0, w / 4.0)
        click_y = y + h / 2.0
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            params: dict[str, Any] = {
                "type": kind,
                "x": click_x,
                "y": click_y,
                "button": "left",
                "clickCount": 1,
            }
            if kind != "mouseMoved":
                params["buttons"] = 1
            self.cdp.send("Input.dispatchMouseEvent", params, timeout=10.0)
        return True

    def _last_captcha_error(self) -> str | None:
        """Best-effort recent CAPTCHA/Turnstile error text from CDP events."""
        events = getattr(self.cdp, "events", None) or []
        for event in reversed(list(events)):
            if not isinstance(event, dict):
                continue
            method = event.get("method")
            params = event.get("params") or {}
            if method == "Runtime.consoleAPICalled":
                for arg in params.get("args") or []:
                    desc = str((arg or {}).get("description") or "")
                    if "CAPTCHA" in desc or "Turnstile" in desc:
                        return desc.splitlines()[0][:160]
            elif method == "Log.entryAdded":
                entry = params.get("entry") or {}
                txt = str(entry.get("text") or "")
                if "CAPTCHA" in txt or "Turnstile" in txt:
                    return txt[:160]
        return None

    # -- mailbox API -------------------------------------------------------
    def wait_for_address(self, timeout: float = 60.0, poll: float = 0.6) -> dict:
        """Wait for the fresh profile's auto-created address to appear."""
        deadline = time.monotonic() + max(0.0, timeout)
        started = time.monotonic()
        last_state: dict = {}
        last_probe = 0.0
        last_click = 0.0
        clicks = 0
        while True:
            try:
                entry = self._read_entry()
            except SmailProWebError:
                entry = None
            if entry is not None:
                _park_windows_offscreen(self.proc.pid) if self.proc else None
                self.log(f"smailpro: auto-created {self.email}")
                info = {
                    "email": self.email,
                    "timestamp": self.timestamp,
                    "key": self.key,
                    "provider": "gmail",
                    "kind": "alias",
                    "source": "smailpro_web",
                }
                _save_ledger({**info, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                return info
            try:
                last_state = self.state()
            except Exception:  # noqa: BLE001
                last_state = {}
            if last_state.get("vis") == "hidden":
                self.log("smailpro: warning: page reports hidden; Turnstile may time out")
            # On flagged/datacenter IPs Turnstile shows an interactive
            # "Verify you are human" checkbox instead of auto-solving.  Give
            # the invisible flow a few seconds first, then click once visible.
            now = time.monotonic()
            if (
                clicks < 3
                and now - started >= 4.0
                and now - last_click >= 10.0
                and now - last_probe >= 1.5
            ):
                last_probe = now
                try:
                    if self._click_turnstile_checkbox():
                        clicks += 1
                        last_click = now
                        self.log("smailpro: clicked Turnstile verification checkbox")
                except Exception:  # noqa: BLE001 - best effort; keep polling
                    pass
            if now >= deadline:
                addrs = parse_addresses(str(last_state.get("text") or ""))
                captcha = self._last_captcha_error()
                suffix = f", captcha={captcha!r}" if captcha else ""
                raise SmailProWebError(
                    f"no SmailPro address after {timeout:.0f}s "
                    f"(state={last_state.get('vis')}, addresses={addrs[:3]}{suffix})"
                )
            time.sleep(poll)

    def inbox_snapshot(self) -> dict:
        """Fetch the current inbox through the page (signed payloads)."""
        if self.email:
            self.requested_address = self.email
        explicit = None
        if self.email:
            explicit = {
                "address": self.email,
                "timestamp": self.timestamp,
                "key": self.key,
            }
        raw = self._eval(
            _JS_INBOX % (_DB_OPEN, json.dumps(explicit) if explicit else "null")
        )
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            raise SmailProWebError(f"inbox returned non-JSON: {str(raw)[:120]}") from None
        if not isinstance(data, dict) or data.get("error"):
            raise SmailProWebError(f"inbox fetch failed: {data}")
        if data.get("address"):
            self.email = str(data["address"]).lower()
        self.timestamp = int(data.get("timestamp") or self.timestamp or 0)
        self.key = str(data.get("key") or self.key or "")
        return data

    def _http_poll_session(self) -> requests.Session:
        if self._http is None:
            s = requests.Session()
            netproxy.apply_session_proxy(s)
            s.headers.update(
                {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
                    ),
                    "Accept": "application/json, text/plain, */*",
                    "Origin": "https://smailpro.com",
                    "Referer": "https://smailpro.com/temporary-email",
                }
            )
            self._http = s
        return self._http

    def inbox_snapshot_http(self) -> dict:
        """Fetch the inbox with plain HTTP (same signed payload flow as the page).

        ``/app/inbox`` accepts the saved address/timestamp/key directly, so
        polling does not need a CDP round-trip through the hidden page.  The
        message body endpoint still needs the page's Turnstile token and keeps
        using ``_read_message_body`` when a new Steam mail appears.
        """
        if not self.email or not self.key:
            raise SmailProWebError("http inbox needs address and key")
        session = self._http_poll_session()
        resp = session.post(
            "https://smailpro.com/app/inbox",
            json=[
                {
                    "address": self.email,
                    "timestamp": self.timestamp,
                    "key": self.key,
                }
            ],
            timeout=30,
        )
        if not resp.ok:
            raise SmailProWebError(
                f"inbox payload HTTP {resp.status_code}: {resp.text[:200]}"
            )
        try:
            payloads = resp.json()
        except ValueError as exc:
            raise SmailProWebError(
                f"inbox payload returned non-JSON: {resp.text[:120]}"
            ) from exc
        if not isinstance(payloads, list):
            raise SmailProWebError(f"inbox payload unexpected: {str(payloads)[:120]}")
        out = {
            "address": self.email,
            "timestamp": self.timestamp,
            "key": self.key,
            "messages": [],
            "debug": [],
        }
        base = _inbox_api_base(self.email)
        for item in payloads:
            if not isinstance(item, dict) or not item.get("payload"):
                continue
            try:
                r2 = session.get(
                    base + "/inbox", params={"payload": item["payload"]}, timeout=30
                )
            except requests.RequestException as exc:
                out["debug"].append({"error": str(exc)[:200]})
                continue
            try:
                data = r2.json()
            except ValueError:
                data = None
            if isinstance(data, dict) and isinstance(data.get("messages"), list):
                out["messages"].extend(data["messages"])
            else:
                out["debug"].append(
                    {"status": r2.status_code, "text": r2.text[:200]}
                )
        return out

    def read_message_body(self, mid: str) -> str:
        """Public wrapper used by the Account Center code fetcher."""
        return self._read_message_body(mid)

    def _message_captcha_token(self, timeout: float = 60.0) -> str | None:
        """Start the page's message Turnstile and click it if it is interactive.

        A fresh profile on a clean residential IP solves the token invisibly,
        but on flagged/proxy exits the widget shows a checkbox.  Start the
        page's ``captcha('message')`` promise without blocking the CDP call,
        then poll its state while dispatching CDP-only clicks on any visible
        Cloudflare widget (same approach as ``wait_for_address``).
        """
        if self.cdp is None:
            return None
        try:
            raw = self._eval(_JS_START_MSG_CAPTCHA, timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            self.log(f"smailpro: start message captcha failed: {exc}")
            return None
        try:
            state = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except ValueError:
            state = {}
        if state.get("token"):
            return str(state["token"])
        if state.get("error"):
            self.log(f"smailpro: message captcha error: {str(state['error'])[:160]}")
            return None
        deadline = time.monotonic() + max(0.5, timeout)
        started = time.monotonic()
        last_click = 0.0
        clicks = 0
        while time.monotonic() < deadline:
            time.sleep(0.4)
            try:
                raw = self._eval(_JS_MSG_CAPTCHA_STATE, timeout=10.0)
                state = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except Exception:  # noqa: BLE001 - transient CDP hiccup; keep polling
                state = {}
            if isinstance(state, dict):
                if state.get("token"):
                    return str(state["token"])
                if state.get("error"):
                    self.log(
                        f"smailpro: message captcha error: {str(state['error'])[:160]}"
                    )
                    return None
            now = time.monotonic()
            if (
                clicks < 6
                and now - started >= 1.5
                and (clicks == 0 or now - last_click >= 3.0)
            ):
                last_click = now
                try:
                    if self._click_turnstile_checkbox():
                        clicks += 1
                        self.log("smailpro: clicked Turnstile checkbox for message")
                except Exception:  # noqa: BLE001 - best effort; keep polling
                    pass
        self.log(f"smailpro: message captcha timed out after {timeout:.0f}s")
        return None

    def _read_message_body(self, mid: str) -> str:
        # Primary path: /app/message (with the site's own Turnstile
        # "smailpro_message" token) -> Sonjj message endpoint -> HTML body.
        token = self._message_captcha_token()
        if token:
            raw = self._eval(
                _JS_FETCH_MESSAGE % (
                    json.dumps(self.email or ""),
                    json.dumps(str(mid)),
                    json.dumps(self.key or ""),
                    json.dumps(token),
                ),
                timeout=60.0,
            )
            try:
                fetched = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                fetched = {"error": str(raw)[:120]}
            if isinstance(fetched, dict) and not fetched.get("error"):
                body = fetched.get("body")
                if isinstance(body, str) and body:
                    self.log(
                        f"smailpro: message {mid} body fetched ({len(body)} chars)"
                    )
                    return body
                self.log(
                    f"smailpro: message {mid} body empty "
                    f"(keys={fetched.get('keys')})"
                )
            else:
                err = (fetched or {}).get("error") if isinstance(fetched, dict) else fetched
                self.log(f"smailpro: message {mid} fetch failed: {str(err)[:160]}")
        else:
            self.log(f"smailpro: message {mid} captcha unavailable; trying modal")
        # Fallback: open the message in the site's modal (older page builds).
        opened = self._eval(_JS_OPEN_MESSAGE % json.dumps(str(mid)))
        try:
            opened_data = json.loads(opened) if isinstance(opened, str) else opened
        except ValueError:
            opened_data = {"error": str(opened)[:120]}
        if isinstance(opened_data, dict) and opened_data.get("error"):
            raise SmailProWebError(f"open message {mid}: {opened_data['error']}")
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            raw = self._eval(_JS_READ_MESSAGE)
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                data = {}
            body = str((data or {}).get("body") or "")
            if body:
                self.log(
                    f"smailpro: message {mid} body fetched via modal ({len(body)} chars)"
                )
                return body
            time.sleep(0.6)
        return ""

    def wait_for_steam_link(
        self,
        *,
        timeout: float = 180.0,
        poll: float = 5.0,
        use_http_poll: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> tuple[str | None, list[dict]]:
        """Poll the page inbox; return ``(steam_link_or_None, seen)``."""
        deadline = clock() + max(0.0, timeout)
        seen: list[dict] = []
        seen_by_mid: dict[str, dict] = {}
        looked: set[str] = set()
        attempts: dict[str, int] = {}
        while True:
            try:
                snap = (
                    self.inbox_snapshot_http()
                    if use_http_poll
                    else self.inbox_snapshot()
                )
                messages = list(snap.get("messages") or [])
            except Exception as exc:  # noqa: BLE001 - CDP drops, fetch errors, timeouts
                messages = []
                self.log(f"smailpro: inbox poll error: {exc}")
                if use_http_poll:
                    try:
                        messages = list(self.inbox_snapshot().get("messages") or [])
                    except Exception as exc2:  # noqa: BLE001
                        self.log(f"smailpro: page inbox poll error: {exc2}")
                        if self._reconnect():
                            self.log("smailpro: reconnected CDP to inbox page")
                elif self._reconnect():
                    self.log("smailpro: reconnected CDP to inbox page")
            for msg in messages:
                mid = str(msg.get("mid") or msg.get("id") or "")
                if not mid or mid in looked:
                    continue
                sender = str(msg.get("textFrom") or msg.get("from") or "")
                subject = str(msg.get("textSubject") or msg.get("subject") or "")
                link = steam_link_from_html(str(msg.get("body") or ""))
                body_len = len(str(msg.get("body") or ""))
                if not link:
                    try:
                        body = self._read_message_body(mid)
                    except Exception as exc:  # noqa: BLE001 - retry this message next poll
                        self.log(f"smailpro: read message failed: {exc}")
                        continue
                    body_len = len(body or "")
                    link = steam_link_from_html(body)
                attempts[mid] = attempts.get(mid, 0) + 1
                steam_mail = "steam" in f"{sender} {subject}".lower()
                if link:
                    looked.add(mid)
                elif steam_mail:
                    # Keep retrying Steam mail: the body fetch can fail
                    # transiently (interactive Turnstile, modal not loaded)
                    # and marking it looked would burn the whole wait window.
                    if attempts[mid] <= 3 or attempts[mid] % 5 == 0:
                        self.log(
                            f"smailpro: Steam mail {mid} has no link yet "
                            f"(attempt {attempts[mid]}, body={body_len} chars); retrying"
                        )
                else:
                    looked.add(mid)
                entry = {
                    "mid": mid,
                    "from": sender or None,
                    "subject": subject or None,
                    "date": msg.get("textDate") or msg.get("date"),
                    "link": link,
                }
                if mid in seen_by_mid:
                    seen_by_mid[mid].update(entry)
                else:
                    seen_by_mid[mid] = entry
                    seen.append(entry)
                if link:
                    return link, seen
            if clock() >= deadline:
                return None, seen
            sleep(min(poll, max(0.0, deadline - clock())))


__all__ = [
    "SmailProWebError",
    "SmailProWebInbox",
    "find_browser",
    "parse_addresses",
    "select_email_entry",
    "steam_link_from_html",
]
