"""Circuit breaker tests, driven by a fake clock."""

from __future__ import annotations

import pytest

from ticket_agent.resilience.breaker import CircuitBreaker, CircuitOpenError, CircuitState


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class Down(Exception):
    pass


class BadOutput(Exception):
    pass


def fail(exc=Down):
    def fn():
        raise exc("boom")

    return fn


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def breaker(clock):
    return CircuitBreaker(
        "test",
        failure_threshold=3,
        reset_timeout=30.0,
        counts_as_failure=lambda e: isinstance(e, Down),
        clock=clock,
    )


def trip(breaker, n=3):
    for _ in range(n):
        with pytest.raises(Down):
            breaker.call(fail())


class TestClosed:
    def test_passes_calls_through(self, breaker):
        assert breaker.call(lambda: 42) == 42
        assert breaker.state is CircuitState.CLOSED

    def test_stays_closed_below_threshold(self, breaker):
        trip(breaker, 2)
        assert breaker.state is CircuitState.CLOSED

    def test_success_resets_the_consecutive_count(self, breaker):
        trip(breaker, 2)
        breaker.call(lambda: "ok")
        trip(breaker, 2)
        assert breaker.state is CircuitState.CLOSED

    def test_bad_output_does_not_trip_it(self, breaker):
        """A misbehaving model is not an outage."""
        for _ in range(10):
            with pytest.raises(BadOutput):
                breaker.call(fail(BadOutput))
        assert breaker.state is CircuitState.CLOSED


class TestOpen:
    def test_opens_at_the_threshold(self, breaker):
        trip(breaker)
        assert breaker.state is CircuitState.OPEN
        assert breaker.times_opened == 1

    def test_fails_fast_without_calling(self, breaker):
        trip(breaker)
        calls = []
        with pytest.raises(CircuitOpenError):
            breaker.call(lambda: calls.append(1))
        assert calls == []

    def test_stays_open_until_the_timeout(self, breaker, clock):
        trip(breaker)
        clock.t = 29.9
        assert breaker.state is CircuitState.OPEN


class TestHalfOpen:
    def test_half_opens_after_the_timeout(self, breaker, clock):
        trip(breaker)
        clock.t = 30.0
        assert breaker.state is CircuitState.HALF_OPEN

    def test_successful_trial_closes_it(self, breaker, clock):
        trip(breaker)
        clock.t = 31.0
        assert breaker.call(lambda: "recovered") == "recovered"
        assert breaker.state is CircuitState.CLOSED

    def test_failed_trial_reopens_for_a_full_timeout(self, breaker, clock):
        trip(breaker)
        clock.t = 31.0
        with pytest.raises(Down):
            breaker.call(fail())
        assert breaker.state is CircuitState.OPEN
        assert breaker.times_opened == 2
        clock.t = 60.0
        assert breaker.state is CircuitState.OPEN
        clock.t = 61.0
        assert breaker.state is CircuitState.HALF_OPEN


def test_threshold_must_be_positive():
    with pytest.raises(ValueError):
        CircuitBreaker("x", failure_threshold=0)
