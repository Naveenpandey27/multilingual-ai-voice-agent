"""In-process sliding-window rate limiting."""

from __future__ import annotations

import time
from collections import deque

from app.core.errors import RateLimitedError


class RateLimiter:
    """Sliding-window limit of ``limit`` events per ``window_seconds`` per key.

    In-process only: with several backend processes, each enforces its own limit.
    """

    def __init__(self, limit: int, window_seconds: float = 60.0, max_keys: int = 10_000) -> None:
        self.limit = limit
        self.window = window_seconds
        self._max_keys = max_keys
        self._events: dict[str, deque[float]] = {}

    def check(self, key: str, now: float | None = None) -> None:
        """Record an event for ``key``.

        Raises:
            RateLimitedError: the key is over its limit.
        """
        if self.limit <= 0:
            return
        now = time.monotonic() if now is None else now
        events = self._events.setdefault(key, deque())
        while events and events[0] <= now - self.window:
            events.popleft()
        if len(events) >= self.limit:
            retry_after = max(1.0, events[0] + self.window - now)
            raise RateLimitedError(
                f"Too many requests. Try again in {retry_after:.0f} seconds.",
                retry_after=retry_after,
            )
        events.append(now)
        if len(self._events) > self._max_keys:  # forget idle clients
            for stale in [k for k, v in self._events.items() if not v or v[-1] <= now - self.window]:
                del self._events[stale]
