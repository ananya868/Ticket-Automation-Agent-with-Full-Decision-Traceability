"""Circuit breaker.

Retries handle a blip. A breaker handles an outage. Without one, every ticket
arriving during an outage spends its full retry budget (up to 30 seconds of
backoff) discovering the same fact the previous ticket already discovered.
With one, after a few consecutive failures the dependency is treated as down
and calls fail immediately, so tickets reach their fallback in milliseconds.

States:

* closed: calls pass through, consecutive failures are counted
* open: calls fail at once with `CircuitOpenError`
* half-open: after `reset_timeout`, one trial call is let through. Success
  closes the breaker, failure reopens it for another full timeout.

The clock is injected so state transitions are testable without waiting.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum
from typing import TypeVar

T = TypeVar("T")


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """The dependency is considered down. Nothing was attempted."""


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
        counts_as_failure: Callable[[BaseException], bool] = lambda _: True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        self.name = name
        self._threshold = failure_threshold
        self._reset_timeout = reset_timeout
        self._counts_as_failure = counts_as_failure
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        #: How many times this breaker has tripped. Exposed for observability.
        self.times_opened = 0

    @property
    def state(self) -> CircuitState:
        if (
            self._state is CircuitState.OPEN
            and self._clock() - self._opened_at >= self._reset_timeout
        ):
            self._state = CircuitState.HALF_OPEN
        return self._state

    def call(self, fn: Callable[[], T]) -> T:
        if self.state is CircuitState.OPEN:
            remaining = self._reset_timeout - (self._clock() - self._opened_at)
            raise CircuitOpenError(
                f"circuit {self.name!r} is open after {self._failures} consecutive "
                f"failures, retrying in {remaining:.1f}s"
            )
        try:
            result = fn()
        except Exception as exc:
            # Only dependency failures trip the breaker. A malformed model
            # response means the model misbehaved, not that the service is down.
            if self._counts_as_failure(exc):
                self._on_failure()
            raise
        self._on_success()
        return result

    def _on_failure(self) -> None:
        self._failures += 1
        if self._state is CircuitState.HALF_OPEN or self._failures >= self._threshold:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            self.times_opened += 1

    def _on_success(self) -> None:
        self._failures = 0
        self._state = CircuitState.CLOSED
