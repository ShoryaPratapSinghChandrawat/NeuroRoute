"""Per-provider token-bucket rate limiter and circuit breaker (Section 3, 12H)."""

from __future__ import annotations

import asyncio
import time


class TokenBucketRateLimiter:
    """Async token-bucket rate limiter enforcing RPM spacing."""

    def __init__(self, rpm: int = 60, capacity: float | None = None) -> None:
        self.rpm = max(rpm, 1)
        self.rate_per_sec = self.rpm / 60.0
        self.capacity = capacity if capacity is not None else max(1.0, min(float(self.rpm), 5.0))
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> float:
        """Acquire tokens, sleeping if necessary. Returns wait time in seconds."""
        waited = 0.0
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                needed = tokens - self._tokens
                sleep_for = needed / self.rate_per_sec
            await asyncio.sleep(sleep_for)
            waited += sleep_for


class CircuitBreaker:
    """Simple circuit breaker opening after N consecutive failures."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout_s: float = 30.0) -> None:
        self.failure_threshold = max(failure_threshold, 1)
        self.recovery_timeout_s = recovery_timeout_s
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    def is_open(self) -> bool:
        """Return True if the circuit is currently open."""
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self.recovery_timeout_s:
            # Half-open: allow next attempt
            self._opened_at = None
            self._consecutive_failures = 0
            return False
        return True

    def record_success(self) -> None:
        """Reset failure count on success."""
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        """Increment failure count and open circuit if threshold reached."""
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._opened_at = time.monotonic()
