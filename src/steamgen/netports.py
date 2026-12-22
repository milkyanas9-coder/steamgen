"""Process-wide free localhost port allocation for browser CDP endpoints.

Parallel account runs each launch two hidden browsers (SmailPro + Steam) and
need their own remote-debugging port.  Asking the OS for port 0 and closing
the socket immediately leaves a race where two worker threads can be handed
the same port before either browser binds it.  ``free_port`` keeps a small
process-wide memory of recently issued ports and retries until it gets one
that is neither in use nor handed out already.
"""
from __future__ import annotations

import socket
import threading

_LOCK = threading.Lock()
_RECENT: set[int] = set()


def free_port() -> int:
    """Return a localhost TCP port not recently handed out in this process."""
    with _LOCK:
        for _ in range(64):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
            if port not in _RECENT:
                _RECENT.add(port)
                return port
        # Extremely unlikely (64 collisions); fall back to the last candidate.
        return port


def release_port(port: int) -> None:
    """Forget a port so a later run may reuse it (optional, memory only)."""
    with _LOCK:
        _RECENT.discard(int(port))


__all__ = ["free_port", "release_port"]
