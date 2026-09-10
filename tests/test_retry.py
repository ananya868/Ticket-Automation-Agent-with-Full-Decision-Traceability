"""Retry policy tests. Sleep is recorded, never performed."""

from __future__ import annotations

import random

import pytest

from ticket_agent.resilience.retry import RetryPolicy, retry_call


class Transient(Exception):
    pass


class Permanent(Exception):
    pass


def flaky(failures: int, exc_type=Transient):
    """A callable that fails `failures` times, then returns "ok"."""
    state = {"calls": 0}

    def fn():
        state["calls"] += 1
        if state["calls"] <= failures:
            raise exc_type(f"failure {state['calls']}")
        return "ok"

    fn.state = state
    return fn


NO_JITTER = RetryPolicy(max_attempts=4, base_delay=1.0, multiplier=2.0, jitter=0.0)


def run(fn, policy=NO_JITTER, **kwargs):
    sleeps: list[float] = []
    result = retry_call(
        fn,
        policy=policy,
        is_retryable=lambda e: isinstance(e, Transient),
        sleep=sleeps.append,
        rng=random.Random(0),
        **kwargs,
    )
    return result, sleeps


class TestRetryCall:
    def test_success_on_first_try_never_sleeps(self):
        result, sleeps = run(flaky(0))
        assert result == "ok" and sleeps == []

    def test_transient_failures_are_retried_until_success(self):
        fn = flaky(2)
        result, sleeps = run(fn)
        assert result == "ok"
        assert fn.state["calls"] == 3
        assert len(sleeps) == 2

    def test_permanent_failure_is_raised_at_once(self):
        """Retrying a malformed response only buys the same answer again."""
        fn = flaky(5, Permanent)
        sleeps: list[float] = []
        with pytest.raises(Permanent):
            retry_call(
                fn,
                policy=NO_JITTER,
                is_retryable=lambda e: isinstance(e, Transient),
                sleep=sleeps.append,
            )
        assert fn.state["calls"] == 1
        assert sleeps == []

    def test_gives_up_after_max_attempts_and_raises_the_last_error(self):
        fn = flaky(10)
        with pytest.raises(Transient, match="failure 4"):
            run(fn)
        assert fn.state["calls"] == 4

    def test_backoff_grows_exponentially(self):
        _, sleeps = run(flaky(3))
        assert sleeps == [1.0, 2.0, 4.0]

    def test_backoff_is_capped(self):
        policy = RetryPolicy(max_attempts=6, base_delay=1.0, max_delay=3.0, jitter=0.0)
        _, sleeps = run(flaky(5), policy)
        assert max(sleeps) == 3.0

    def test_total_sleep_budget_stops_retrying_early(self):
        """A ticket must not wait longer than the budget on one dependency."""
        policy = RetryPolicy(
            max_attempts=10, base_delay=2.0, multiplier=2.0, jitter=0.0, max_total_delay=5.0
        )
        fn = flaky(10)
        with pytest.raises(Transient):
            run(fn, policy)
        # 2s fits, 2s + 4s would exceed 5s, so it stops after one sleep.
        assert fn.state["calls"] == 2

    def test_provider_hint_is_a_floor_that_jitter_cannot_undercut(self):
        """Retrying before the provider asked earns another 429."""
        policy = RetryPolicy(max_attempts=3, base_delay=0.1, jitter=0.9)
        for seed in range(50):
            sleeps: list[float] = []
            retry_call(
                flaky(1),
                policy=policy,
                is_retryable=lambda e: True,
                retry_after=lambda e: 1.85,
                sleep=sleeps.append,
                rng=random.Random(seed),
            )
            assert sleeps[0] >= 1.85

    def test_jitter_spreads_simultaneous_retries(self):
        policy = RetryPolicy(max_attempts=2, base_delay=1.0, jitter=0.25)
        delays = {policy.delay_for(1, None, random.Random(seed)) for seed in range(20)}
        assert len(delays) > 1
        assert all(0.75 <= d <= 1.25 for d in delays)

    def test_on_retry_reports_each_retry(self):
        seen: list[tuple[int, float]] = []
        run(flaky(2), on_retry=lambda n, exc, delay: seen.append((n, delay)))
        assert seen == [(1, 1.0), (2, 2.0)]
