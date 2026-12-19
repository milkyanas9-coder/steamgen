"""hCaptcha browser session utilities (Playwright)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from playwright.async_api import Browser, BrowserContext, Frame, Page, Playwright, async_playwright

from steamgen.paths import ARTIFACTS_DIR

CHECKBOX_SELECTOR = "iframe[src*='frame=checkbox']"
CHALLENGE_SELECTOR = "iframe[src*='frame=challenge']"
DEMO_EASY_KEY = "c86d730b-300a-444c-a8c5-5312e7a93628"
DEMO_URL = f"https://accounts.hcaptcha.com/demo?sitekey={DEMO_EASY_KEY}"

DATA_URI_RE = re.compile(r"url\(['\"]?(data:image/[^;]+;base64,[^'\")]+)", re.IGNORECASE)


async def new_hooked_context(browser: Browser, **kwargs) -> BrowserContext:
    """Create a browser context with the challenge telemetry hook installed."""
    from steamgen.agent.hooks import CHALLENGE_HOOK_JS

    kwargs.setdefault("locale", "en-US")
    kwargs.setdefault("viewport", {"width": 1280, "height": 900})
    context = await browser.new_context(**kwargs)
    await context.add_init_script(CHALLENGE_HOOK_JS)
    return context



@dataclass
class ChallengePayload:
    request_type: str = ""
    prompt: str = ""
    images: list[Image.Image] = field(default_factory=list)
    raw: dict | None = None
    max_shapes: int = 1

    @property
    def is_binary(self) -> bool:
        return self.request_type == "image_label_binary"

    @property
    def is_area(self) -> bool:
        return self.request_type == "image_label_area_select"


@dataclass
class DomTile:
    index: int
    aria: str
    background: str
    rect: dict[str, float]

    def image(self) -> Image.Image:
        if not self.background.startswith("data:image"):
            raise ValueError(f"not a data URI: {self.background[:80]}")
        header, b64 = self.background.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _prompt_from_payload(data: dict) -> str:
    q = data.get("requester_question") or {}
    if isinstance(q, dict):
        return str(q.get("en") or next(iter(q.values()), "") or "")
    return str(q)


def _image_from_datapoint(uri: str) -> Image.Image | None:
    if not uri:
        return None
    try:
        if uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        if uri.startswith("http"):
            r = httpx.get(uri, timeout=20)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None
    return None


async def launch_browser(
    headless: bool = False,
    profile_dir: Path | None = None,
    playwright: Playwright | None = None,
    browser: str = "chromium",
    channel: str | None = None,
    user_agent: str | None = None,
) -> tuple[Playwright, Browser | BrowserContext]:
    own = playwright is None
    if own:
        playwright = await async_playwright().start()
    launcher = getattr(playwright, browser)
    args = ["--disable-blink-features=AutomationControlled"] if browser == "chromium" else []
    launch_kwargs: dict[str, Any] = {"headless": headless, "args": args}
    if browser == "chromium":
        # Drop Playwright's --enable-automation flag: it advertises automation
        # to the page and is flagged by risk engines more readily than a plain
        # installed-browser launch.
        launch_kwargs["ignore_default_args"] = ["--enable-automation"]
        if channel:
            launch_kwargs["channel"] = channel
    if profile_dir:
        profile_dir.mkdir(parents=True, exist_ok=True)
        context_kwargs: dict[str, Any] = {
            "locale": "en-US",
            "viewport": {"width": 1280, "height": 900},
            **launch_kwargs,
        }
        if user_agent:
            context_kwargs["user_agent"] = user_agent
        context = await launcher.launch_persistent_context(
            str(profile_dir), **context_kwargs
        )
        return playwright, context
    browser_obj = await launcher.launch(**launch_kwargs)
    return playwright, browser_obj


async def launch_uc_context(
    profile_dir: Path | None = None,
    headless: bool = False,
    visible: bool = False,
    browser_executable_path: str | None = None,
    version_main: int | None = None,
) -> tuple[Playwright, BrowserContext, Any]:
    """Launch real Chrome with undetected-chromedriver and attach over CDP.

    UC starts a stealth-patched Chrome and exposes a DevTools endpoint.  We
    attach Playwright to that endpoint instead of launching our own browser, so
    the existing frame/canvas/mouse/hook code runs unchanged in the UC browser.
    """
    try:
        import undetected_chromedriver as uc
    except ImportError as exc:  # optional dependency
        raise RuntimeError(
            "undetected-chromedriver is not installed; run "
            "uv pip install --python .venv\\Scripts\\python.exe -r requirements.txt"
        ) from exc

    options = uc.ChromeOptions()
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=en-US")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--no-first-run")
    options.add_argument("--no-default-browser-check")
    if not headless and not visible:
        # Headed rendering with the window off the desktop: less detectable
        # than --headless while still keeping the run out of sight.
        options.add_argument("--window-position=-32000,-32000")
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)

    driver = await asyncio.to_thread(
        uc.Chrome,
        options=options,
        user_data_dir=str(profile_dir) if profile_dir else None,
        browser_executable_path=browser_executable_path,
        headless=headless,
        use_subprocess=True,
        version_main=version_main,
    )
    caps = driver.capabilities.get("goog:chromeOptions") or {}
    debugger = caps.get("debuggerAddress") or getattr(options, "debugger_address", None)
    if not debugger:
        await asyncio.to_thread(driver.quit)
        raise RuntimeError("UC Chrome did not expose a CDP debugger address")

    pw = await async_playwright().start()
    try:
        browser = await pw.chromium.connect_over_cdp(f"http://{debugger}")
        if not browser.contexts:
            raise RuntimeError("UC Chrome exposed no browser context")
        context = browser.contexts[0]
    except Exception:
        try:
            await asyncio.to_thread(driver.quit)
        except Exception:
            pass
        await pw.stop()
        raise
    return pw, context, driver


_FRAME_ID_RE = re.compile(r"[#&]id=([^&]+)")


def _frame_id(url: str) -> str | None:
    m = _FRAME_ID_RE.search(url or "")
    return m.group(1) if m else None


def find_frame(page: Page, kind: str) -> Frame | None:
    needle = f"frame={kind}"
    matches = [frame for frame in page.frames if needle in frame.url]
    if not matches:
        return None
    if kind == "challenge":
        # Steam preloads an extra challenge iframe.  The live widget is the
        # one whose id matches the visible checkbox iframe; solving the stale
        # preload yields a token Steam may not associate with the form.
        checkbox_ids = {
            _frame_id(frame.url)
            for frame in page.frames
            if "frame=checkbox" in frame.url
        }
        checkbox_ids.discard(None)
        for frame in matches:
            if _frame_id(frame.url) in checkbox_ids:
                return frame
    return matches[0]


async def click_locator_human(page: Page, locator, delay: int = 120) -> bool:
    del delay  # kept for callers; human_click uses its own press timing
    from steamgen.agent.humanize import human_click_locator

    return await human_click_locator(page, locator)


class HCaptchaSession:
    def __init__(self, page: Page, out_dir: Path | None = None):
        self.page = page
        self.out_dir = out_dir or (ARTIFACTS_DIR / "collected")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.payloads: list[dict] = []
        self.challenge: ChallengePayload | None = None
        self.pass_event = asyncio.Event()
        self.fail_event = asyncio.Event()
        self.responses: list[dict] = []
        page.on("response", lambda r: asyncio.create_task(self._on_response(r)))

    async def _on_response(self, response) -> None:
        if "/getcaptcha/" not in response.url:
            return
        ctype = (response.headers.get("content-type") or "").lower()
        try:
            if "application/json" in ctype:
                data = await response.json()
                self.responses.append(data)
                if data.get("pass"):
                    self.pass_event.set()
                    return
                if data.get("request_config"):
                    self.payloads.append(data)
                    self.challenge = self._parse_payload(data)
                    return
            body = await response.body()
            if body[:1] == b"{":
                data = json.loads(body)
                self.responses.append(data)
                if data.get("request_config"):
                    self.payloads.append(data)
                    self.challenge = self._parse_payload(data)
            # msgpack/encrypted payloads are handled by the DOM fallback.
        except Exception:
            pass

    def _parse_payload(self, data: dict) -> ChallengePayload:
        config = data.get("request_config") or {}
        tasklist = data.get("tasklist") or []
        images = []
        for task in tasklist:
            if isinstance(task, dict):
                img = _image_from_datapoint(task.get("datapoint_uri", ""))
                if img is not None:
                    images.append(img)
        return ChallengePayload(
            request_type=str(data.get("request_type") or ""),
            prompt=_prompt_from_payload(data),
            images=images,
            raw=data,
            max_shapes=int(config.get("max_shapes_per_image") or 1),
        )

    async def goto_demo(self, url: str = DEMO_URL, wait_ms: int = 2500) -> None:
        await self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
        await self.page.wait_for_timeout(wait_ms)

    async def click_checkbox(self) -> bool:
        deadline = time.time() + 15
        while time.time() < deadline:
            frames = [f for f in self.page.frames if "frame=checkbox" in f.url]
            ranked: list[tuple[float, Frame]] = []
            for frame in frames:
                score = 0.0
                try:
                    el = await frame.frame_element()
                    box = await el.bounding_box()
                    if box and box["width"] > 1 and box["height"] > 1:
                        in_view = await el.evaluate(
                            """(e) => {
                                const r = e.getBoundingClientRect();
                                return r.bottom > 0 && r.right > 0 &&
                                       r.top < innerHeight && r.left < innerWidth;
                            }"""
                        )
                        score = box["width"] * box["height"] + (1e6 if in_view else 0)
                except Exception:
                    pass
                ranked.append((score, frame))
            ranked.sort(key=lambda item: item[0], reverse=True)
            for _, frame in ranked:
                loc = frame.locator("#checkbox")
                try:
                    if await loc.count() and await loc.first.is_visible():
                        return await click_locator_human(self.page, loc.first)
                except Exception:
                    pass
            await self.page.wait_for_timeout(300)
        return False

    async def wait_for_challenge(self, timeout: float = 20) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.challenge is not None:
                return True
            if find_frame(self.page, "challenge"):
                await self.page.wait_for_timeout(800)
                return True
            # Some rounds pass immediately; no challenge frame required.
            if self.pass_event.is_set():
                return False
            await self.page.wait_for_timeout(250)
        return False

    async def challenge_frame(self) -> Frame | None:
        return find_frame(self.page, "challenge")

    async def dom_tiles(self) -> list[DomTile]:
        frame = await self.challenge_frame()
        if not frame:
            return []
        try:
            rows = await frame.evaluate(
                """
                () => {
                  const tasks = Array.from(document.querySelectorAll('.task'));
                  return tasks.map((el, i) => {
                    const img = el.querySelector('.task-image') || el;
                    const bg = getComputedStyle(img).backgroundImage || '';
                    const r = el.getBoundingClientRect();
                    return {index: i + 1, aria: el.getAttribute('aria-label') || '', bg,
                            rect: {x: r.x, y: r.y, w: r.width, h: r.height}};
                  });
                }
                """
            )
        except Exception:
            return []
        tiles = []
        for r in rows:
            m = DATA_URI_RE.search(r.get("bg", ""))
            if m:
                tiles.append(DomTile(int(r["index"]), str(r["aria"]), m.group(1), r["rect"]))
        return tiles

    async def dom_media(self) -> list[dict]:
        """Visible canvas/img/background-image elements, largest first."""
        frame = await self.challenge_frame()
        if not frame:
            return []
        try:
            return await frame.evaluate(
                """
                () => {
                  const out = [];
                  for (const el of document.querySelectorAll('canvas, img, [style*="background-image"]')) {
                    const r = el.getBoundingClientRect();
                    if (r.width * r.height < 2000) continue;
                    const bg = getComputedStyle(el).backgroundImage || '';
                    out.push({tag: el.tagName, cls: el.className || '', id: el.id || '',
                              rect: {x: r.x, y: r.y, w: r.width, h: r.height},
                              src: el.currentSrc || el.src || '', bg: bg.slice(0, 120)});
                  }
                  return out.sort((a, b) => b.rect.w * b.rect.h - a.rect.w * a.rect.h);
                }
                """
            )
        except Exception:
            return []

    async def dom_prompt(self) -> str:
        frame = await self.challenge_frame()
        if not frame:
            return ""
        for sel in (".prompt-text", ".challenge-prompt", "[class*='prompt']", "h2"):
            try:
                loc = frame.locator(sel)
                if await loc.count():
                    text = await loc.first.inner_text(timeout=1000)
                    if text.strip():
                        return text.strip()
            except Exception:
                pass
        return ""

    async def click_tile(self, index: int) -> bool:
        frame = await self.challenge_frame()
        if not frame:
            return False
        loc = frame.locator(f".task[aria-label='{index}']")
        if not await loc.count():
            loc = frame.locator(".task").nth(index - 1)
        return await click_locator_human(self.page, loc)

    async def click_page_point(self, x: float, y: float) -> None:
        await self.page.mouse.move(x, y, steps=6)
        await self.page.mouse.click(x, y, delay=100)

    async def submit(self) -> bool:
        frame = await self.challenge_frame()
        if not frame:
            return False
        for sel in (".button-submit.button", ".button-submit", "text=Verify", "text=Submit"):
            try:
                loc = frame.locator(sel)
                if await loc.count():
                    return await click_locator_human(self.page, loc.first)
            except Exception:
                pass
        return False

    async def wait_for_pass(self, timeout: float = 30) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.pass_event.is_set():
                return True
            token = await self.page.evaluate(
                """() => { const el = document.querySelector('[name="h-captcha-response"]'); return el ? el.value : ''; }"""
            )
            # Real response tokens are kilochars; short values are error /
            # rate-limit placeholders (seen as 15 chars during 2026-12-11
            # "too many requests" blocks) and must not count as a pass.
            if token and len(token) >= 100:
                return True
            await self.page.wait_for_timeout(400)
        return False

    async def canvas_capture(self, path: str | Path) -> tuple[Path, dict] | None:
        frame = await self.challenge_frame()
        if not frame:
            return None
        try:
            loc = frame.locator("canvas").first
            if not await loc.count():
                return None
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            await loc.screenshot(path=str(p))
            box = await loc.bounding_box()
            return p, box or {}
        except Exception:
            return None

    async def screenshot(self, name: str) -> Path:
        p = self.out_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        await self.page.screenshot(path=str(p), full_page=False)
        return p

    async def dump_state(self, name: str = "state") -> Path:
        d = self.out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "payloads.json").write_text(json.dumps(self.payloads, indent=2)[:5_000_000], encoding="utf8")
        (d / "responses.json").write_text(json.dumps(self.responses, indent=2)[:2_000_000], encoding="utf8")
        frame = await self.challenge_frame()
        info: dict[str, Any] = {"frames": [f.url for f in self.page.frames], "url": self.page.url}
        if frame:
            try:
                info["html"] = (await frame.locator("body").inner_html())[:500_000]
            except Exception:
                info["html"] = ""
            try:
                info["prompt_dom"] = await self.dom_prompt()
            except Exception:
                info["prompt_dom"] = ""
            try:
                info["tiles"] = [
                    {"index": t.index, "aria": t.aria, "rect": t.rect, "bg_prefix": t.background[:90]}
                    for t in await self.dom_tiles()
                ]
            except Exception:
                info["tiles"] = []
        (d / "info.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        await self.screenshot(f"{name}/page.png")
        return d
