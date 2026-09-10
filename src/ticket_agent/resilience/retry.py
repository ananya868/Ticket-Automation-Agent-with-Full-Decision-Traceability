"""Retry with exponential backoff and jitter.

Written here rather than taken from a library for one reason: every retry has
to be observable. A retry that happens invisibly inside a client library is a
delay nobody can explain later, and it cannot be counted in a cost or latency
figure. That is also why the OpenAI client's own retries are switched off and
this is the only retry layer in the pipeline.

Sleep and randomness are injected, so tests exercise real backoff schedules in
microseconds without actually waiting.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    #: Total tries, including the first one.
    max_attempts: int = 4
    base_delay: float = 0.5
    multiplier: float = 2.0
    max_delay: float = 20.0
    #: Plus or minus this fraction of the delay, so a burst of tickets that
    #: all failed together do not all retry at the same instant.
    jitter: float = 0.25
    #: Ceiling on time spent sleeping for one call. A ticket waiting minutes on
    #: a dependency is worse than a fast, recorded fallback.
    max_total_delay: float = 30.0

    def delay_for(self, failures: int, hint: float | None, rng: random.Random) -> float:
        """Seconds to wait after the given number of consecutive failures.

        A server-supplied hint (a 429's "try again in 1.85s") is a floor, never
        undercut by jitter, because retrying sooner than the provider asked
        just earns another 429.
        """
        backoff = min(self.max_delay, self.base_delay * self.multiplier ** (failures - 1))
        spread = backoff * self.jitter
        delay = backoff + rng.uniform(-spread, spread)
        if hint is not None:
            delay = max(delay, hint)
        return max(0.0, min(self.max_delay, delay))


def retry_call[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    is_retryable: Callable[[BaseException], bool],
    retry_after: Callable[[BaseException], float | None] = lambda _: None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> T:
    """Call `fn`, retrying transient failures. Re-raises the last error when done.

    A non-retryable error is raised immediately: retrying a malformed response
    or a rejected API key only burns time and money on the same answer.
    """
    rng = rng or random.Random()
    slept = 0.0
    failures = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            failures += 1
            if not is_retryable(exc) or failures >= policy.max_attempts:
                raise
            delay = policy.delay_for(failures, retry_after(exc), rng)
            if slept + delay > policy.max_total_delay:
                raise
            if on_retry is not None:
                on_retry(failures, exc, delay)
            sleep(delay)
            slept += delay
