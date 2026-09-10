"""Retry and circuit breaking around any `StructuredLLM`.

A wrapper rather than logic inside the OpenAI client, so the same protection
applies to any model provider, and so the extraction node stays unaware of it:
the node sees either a result or an `LLMCallError`, exactly as before.

One breaker per model. When the cheap tier is down, its breaker opens and
tickets go straight to the premium tier without first sitting through the cheap
tier's retry backoff. An outage on one tier does not block the other.

Retries sit inside the breaker, so a ticket that exhausts its retries counts as
one breaker failure, not four. The breaker measures "tickets that could not get
through", which is the thing worth reacting to.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from pydantic import BaseModel

from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.client import LLMCallError, LLMResult, StructuredLLM
from ticket_agent.resilience.breaker import CircuitBreaker, CircuitOpenError
from ticket_agent.resilience.retry import RetryPolicy, retry_call

DEFAULT_LLM_RETRY = RetryPolicy(
    max_attempts=4, base_delay=0.5, max_delay=20.0, max_total_delay=30.0
)


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, LLMCallError) and exc.retryable


def _hint(exc: BaseException) -> float | None:
    return getattr(exc, "retry_after", None)


class ResilientLLM:
    def __init__(
        self,
        inner: StructuredLLM,
        *,
        policy: RetryPolicy = DEFAULT_LLM_RETRY,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._failure_threshold = failure_threshold
        self._reset_timeout = reset_timeout
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random()
        self._breakers: dict[str, CircuitBreaker] = {}
        #: Observability counters, so resilience behaviour can be reported
        #: rather than inferred.
        self.retries = 0
        self.fast_failures = 0

    def breaker_for(self, model: str) -> CircuitBreaker:
        if model not in self._breakers:
            self._breakers[model] = CircuitBreaker(
                f"llm:{model}",
                failure_threshold=self._failure_threshold,
                reset_timeout=self._reset_timeout,
                counts_as_failure=_is_transient,
                clock=self._clock,
            )
        return self._breakers[model]

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        model: str,
        tier: ModelTier,
        temperature: float = 0.0,
    ) -> LLMResult:
        def once() -> LLMResult:
            return self._inner.complete(
                system=system,
                user=user,
                schema=schema,
                model=model,
                tier=tier,
                temperature=temperature,
            )

        def with_retry() -> LLMResult:
            return retry_call(
                once,
                policy=self._policy,
                is_retryable=_is_transient,
                retry_after=_hint,
                sleep=self._sleep,
                rng=self._rng,
                on_retry=self._count_retry,
            )

        try:
            return self.breaker_for(model).call(with_retry)
        except CircuitOpenError as exc:
            self.fast_failures += 1
            # Surfaced as an ordinary, non-retryable call failure, so the
            # extraction node escalates to the other tier as it would for any
            # failed call.
            raise LLMCallError(str(exc), retryable=False) from exc

    def _count_retry(self, _failures: int, _exc: BaseException, _delay: float) -> None:
        self.retries += 1
