"""Small, concurrency-safe helpers for shared JSON ledgers.

The live batch pipeline can run several account runs at the same time.  Each
run appends its mailbox / account row to a shared JSON file, so a plain
read-modify-write would drop rows when two runs finish together.  Writers here
are serialized with a process-local lock (for threads) plus an OS file lock
(for other processes), and the file is replaced atomically.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _thread_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


@contextmanager
def _os_file_lock(lock_path: Path, timeout: float = 30.0) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR)
    try:
        if os.name == "nt":
            import msvcrt

            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            deadline = time.monotonic() + timeout
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out locking {lock_path}") from None
                    time.sleep(0.05)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def locked_path(path: str | Path, timeout: float = 30.0) -> Iterator[None]:
    """Hold both the in-process and cross-process lock for ``path``."""
    target = Path(path)
    lock = _thread_lock(target)
    with lock:
        lock_file = target.with_name(f".{target.name}.lock")
        with _os_file_lock(lock_file, timeout=timeout):
            yield


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf8") -> None:
    """Write text via a temporary file in the same directory + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    try:
        tmp.write_text(text, encoding=encoding)
        last_exc: OSError | None = None
        for _ in range(20):
            try:
                os.replace(tmp, target)
                return
            except PermissionError as exc:
                # Another thread/process may be reading the target on Windows.
                last_exc = exc
                time.sleep(0.025)
        if last_exc is not None:
            raise last_exc
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def read_json_list(path: str | Path, *, timeout: float = 30.0) -> list[Any]:
    """Read a JSON list under the same lock used by ``update_json_list``."""
    target = Path(path)
    with locked_path(target, timeout=timeout):
        if not target.exists():
            return []
        try:
            loaded = json.loads(target.read_text(encoding="utf8"))
        except Exception:  # noqa: BLE001
            return []
        return loaded if isinstance(loaded, list) else []


def update_json_list(
    path: str | Path,
    mutate: Callable[[list[Any]], list[Any]],
    *,
    timeout: float = 30.0,
) -> list[Any]:
    """Read a JSON list from ``path``, apply ``mutate`` and write it back.

    A missing or unreadable file is treated as an empty list, matching the
    historical ledger behaviour.  Returns the written rows.
    """
    target = Path(path)
    with locked_path(target, timeout=timeout):
        rows: list[Any] = []
        if target.exists():
            try:
                loaded = json.loads(target.read_text(encoding="utf8"))
                if isinstance(loaded, list):
                    rows = loaded
            except Exception:  # noqa: BLE001
                rows = []
        updated = mutate(rows)
        if not isinstance(updated, list):
            updated = list(updated)
        atomic_write_text(target, json.dumps(updated, indent=2, ensure_ascii=False))
        return updated


__all__ = [
    "atomic_write_text",
    "locked_path",
    "read_json_list",
    "update_json_list",
]
