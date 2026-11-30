"""Access key check and a small in-memory rate limiter for a publicly hosted backend."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

ACCESS_KEY_HEADER = "X-Access-Key"


def key_matches(expected: str, given: str | None) -> bool:
    """Constant-time comparison, so the key can't be guessed from response timings."""
    return bool(given) and hmac.compare_digest(expected.encode(), given.encode())


class RateLimiter:
    """Sliding-window limit of `limit` calls per `window` seconds for each client.

    Kept in memory: fine for the single backend instance this app runs as."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def retry_after(self, client: str) -> int:
        """0 if the call is allowed (and records it), else seconds to wait."""
        if self.limit <= 0:
            return 0
        now = time.monotonic()
        with self._lock:
            calls = self._calls[client]
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return max(1, int(self.window - (now - calls[0])) + 1)
            calls.append(now)
            if len(self._calls) > 10_000:  # forget idle clients so memory stays bounded
                for k in [k for k, v in self._calls.items() if not v]:
                    del self._calls[k]
            return 0
