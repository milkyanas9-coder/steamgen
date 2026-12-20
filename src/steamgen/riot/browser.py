"""Portable Chrome for Testing bootstrap for the Riot login CLI.

The login app must not depend on a machine already having Chrome installed or
on a pre-configured browser profile.  On first launch this module downloads the
official Chrome for Testing ``win64`` build into a per-user runtime folder,
extracts it safely, and seeds every dedicated account profile with the same
lean settings used by the launch flags.  Later launches reuse the installed
runtime.  If the download is unavailable, an installed system Chrome is used as
a fallback.

Nothing here touches credentials, cookies or session values.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable
from urllib.parse import urlparse

CHROME_FOR_TESTING_METADATA_URL = (
    "https://googlechromelabs.github.io/chrome-for-testing/"
    "last-known-good-versions-with-downloads.json"
)
CHROME_FOR_TESTING_HOSTS = {
    "storage.googleapis.com",
    "dl.google.com",
    "googlechromelabs.github.io",
}

SYSTEM_CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)

# Chrome preferences that mirror the lean launch flags.  They are merged into
# the profile's existing Preferences/Local State, so Riot cookies, local
# storage and device-trust state are preserved across runs.
PROFILE_PREFERENCES = {
    "browser": {
        "check_default_browser": False,
        "has_seen_welcome_page": True,
    },
    "translate": {"enabled": False},
    "sync": {
        "suppress_start": True,
        "keep_everything_synced": False,
    },
    "signin": {
        "allowed": False,
        "allowed_on_next_startup": False,
    },
    "credentials_enable_service": False,
    "profile": {
        "password_manager_enabled": False,
        "password_manager_leak_detection": False,
        "exit_type": "Normal",
        "exited_cleanly": True,
    },
    "autofill": {
        "enabled": False,
        "credit_card_enabled": False,
    },
    "safebrowsing": {"enabled": False},
    "metrics": {"reporting_enabled": False},
}

LOCAL_STATE_PREFERENCES = {
    "browser": {"check_default_browser": False},
    "user_experience_metrics": {"reporting_enabled": False},
    "metrics": {"reporting_enabled": False},
}

Logger = Callable[[str], None]


class BrowserBootstrapError(RuntimeError):
    """Raised when the portable browser cannot be installed or located."""


def default_browser_root() -> Path:
    """Return the per-user runtime folder for the portable browser."""
    override = os.environ.get("STEAMGEN_BROWSER_DIR")
    if override:
        return Path(override)
    base = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
    return base / "steamgen" / "browser"


def portable_chrome_exe(root: str | Path | None = None) -> Path:
    """Return the expected path of the portable ``chrome.exe``."""
    base = Path(root) if root is not None else default_browser_root()
    return base / "chrome-win64" / "chrome.exe"


def _load_json_object(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_text(
            json.dumps(data, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def merge_settings(base: dict, updates: dict) -> dict:
    """Recursively merge ``updates`` into ``base`` and return ``base``."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_settings(base[key], value)
        else:
            base[key] = value
    return base


def configure_profile(profile_dir: str | Path) -> None:
    """Apply the lean browser settings to one dedicated profile.

    Existing settings are merged, never replaced, so a profile that already
    holds Riot session cookies or other browser state remains valid.
    """
    profile = Path(profile_dir)
    default_dir = profile / "Default"
    default_dir.mkdir(parents=True, exist_ok=True)

    preferences_path = default_dir / "Preferences"
    preferences = _load_json_object(preferences_path)
    merge_settings(preferences, PROFILE_PREFERENCES)
    _write_json_atomic(preferences_path, preferences)

    local_state_path = profile / "Local State"
    local_state = _load_json_object(local_state_path)
    merge_settings(local_state, LOCAL_STATE_PREFERENCES)
    _write_json_atomic(local_state_path, local_state)


def find_system_chrome() -> Path | None:
    """Return the installed Google Chrome executable, if any."""
    candidates = [Path(p) for p in SYSTEM_CHROME_PATHS]
    for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(env_name)
        if base:
            candidates.append(
                Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"
            )
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _read_url(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "steamgen-riot-login/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _download_file(url: str, destination: Path, *, timeout: float = 300.0) -> None:
    request = urllib.request.Request(
        url, headers={"User-Agent": "steamgen-riot-login/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)


def chrome_for_testing_download(payload: dict) -> tuple[str, str]:
    """Return ``(version, win64_chrome_zip_url)`` from the metadata payload."""
    channels = payload.get("channels")
    stable = channels.get("Stable") if isinstance(channels, dict) else None
    if not isinstance(stable, dict):
        raise BrowserBootstrapError(
            "Chrome for Testing metadata has no Stable channel."
        )
    version = str(stable.get("version") or "")
    downloads = stable.get("downloads")
    entries = downloads.get("chrome") if isinstance(downloads, dict) else None
    if not isinstance(entries, list):
        raise BrowserBootstrapError(
            "Chrome for Testing metadata has no Chrome downloads."
        )
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("platform") != "win64":
            continue
        url = str(entry.get("url") or "")
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in CHROME_FOR_TESTING_HOSTS:
            raise BrowserBootstrapError(
                "Chrome for Testing download URL is not an official HTTPS URL."
            )
        return version, url
    raise BrowserBootstrapError(
        "Chrome for Testing metadata has no win64 Chrome download."
    )


def _safe_extract_zip(zip_path: Path, destination: Path) -> None:
    """Extract a Chrome zip without allowing path traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    max_uncompressed = 2 * 1024 * 1024 * 1024
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        total = sum(info.file_size for info in infos)
        if total > max_uncompressed:
            raise BrowserBootstrapError("Chrome archive is unexpectedly large.")
        for info in infos:
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if (
                not parts
                or name.startswith("/")
                or ".." in parts
                or ":" in parts[0]
            ):
                raise BrowserBootstrapError(
                    "Chrome archive contains an unsafe path."
                )
            target = destination.joinpath(*parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)


def install_portable_browser(
    root: str | Path | None = None,
    *,
    metadata_url: str = CHROME_FOR_TESTING_METADATA_URL,
    log: Logger | None = print,
) -> Path:
    """Download and install Chrome for Testing, returning ``chrome.exe``."""
    base = Path(root) if root is not None else default_browser_root()
    base.mkdir(parents=True, exist_ok=True)
    if log:
        log("Installing portable Chrome for Testing (first launch only)...")

    try:
        payload = json.loads(_read_url(metadata_url).decode("utf-8"))
        if not isinstance(payload, dict):
            raise BrowserBootstrapError(
                "Chrome for Testing metadata is not a JSON object."
            )
        version, download_url = chrome_for_testing_download(payload)
    except BrowserBootstrapError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BrowserBootstrapError(
            f"could not read Chrome for Testing metadata: {type(exc).__name__}"
        ) from exc

    # Use a plain directory created under ``base`` instead of
    # ``tempfile.TemporaryDirectory``: on Windows the latter applies a
    # restricted ACL (OWNER RIGHTS only), which survives ``os.replace`` and
    # prevents Chrome's sandboxed child processes from reading chrome.exe.
    staging = base / f".install-{os.getpid()}-{secrets.token_hex(4)}"
    try:
        staging.mkdir(parents=False, exist_ok=False)
        archive_path = staging / "chrome-win64.zip"
        extract_dir = staging / "extract"
        try:
            _download_file(download_url, archive_path)
            _safe_extract_zip(archive_path, extract_dir)
        except BrowserBootstrapError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BrowserBootstrapError(
                f"could not download Chrome for Testing: {type(exc).__name__}"
            ) from exc

        source_dir = extract_dir / "chrome-win64"
        source_exe = source_dir / "chrome.exe"
        if not source_exe.is_file():
            raise BrowserBootstrapError(
                "Chrome for Testing archive did not contain chrome-win64/chrome.exe."
            )

        final_dir = base / "chrome-win64"
        if final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=False)
        os.replace(source_dir, final_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    _write_json_atomic(
        base / "browser.json",
        {
            "version": version,
            "source": download_url,
            "installed_at": int(time.time()),
        },
    )
    exe = portable_chrome_exe(base)
    if not exe.is_file():
        raise BrowserBootstrapError("Portable Chrome installation is incomplete.")
    if log:
        log(f"Portable Chrome for Testing {version} installed.")
    return exe


def resolve_chrome_path(
    *,
    root: str | Path | None = None,
    allow_download: bool = True,
    log: Logger | None = print,
) -> str:
    """Return a usable Chrome executable path.

    Priority: explicit ``STEAMGEN_CHROME_PATH``, already-installed portable
    Chrome, a freshly installed portable Chrome, then installed system Chrome.
    """
    override = os.environ.get("STEAMGEN_CHROME_PATH")
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return str(candidate)
        if log:
            log("STEAMGEN_CHROME_PATH does not point to a file; ignoring it.")

    exe = portable_chrome_exe(root)
    if exe.is_file():
        return str(exe)

    if allow_download:
        try:
            return str(install_portable_browser(root, log=log))
        except Exception as exc:  # noqa: BLE001
            if log:
                log(
                    "Portable Chrome install failed "
                    f"({type(exc).__name__}); falling back to installed Chrome."
                )

    system = find_system_chrome()
    if system is not None:
        if log:
            log("Using installed Chrome as a fallback.")
        return str(system)

    raise BrowserBootstrapError(
        "No Chrome browser is available. Connect to the internet so the "
        "portable Chrome for Testing runtime can be installed, or install "
        "Google Chrome."
    )


def prepare_browser(*, log: Logger | None = print) -> str:
    """Ensure the portable browser is installed and return its path."""
    exe = portable_chrome_exe()
    if exe.is_file():
        return str(exe)
    return resolve_chrome_path(log=log)
