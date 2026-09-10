"""Fault injection doubles.

Faults are scripted per model, so the cheap and premium tiers can fail
independently, which is the situation the escalation and breaker logic exists
for. Each fault factory mirrors a failure the real client produces, with the
same `retryable` classification the real client would give it.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.client import LLMCallError, LLMResult
from ticket_agent.llm.pricing import estimate_cost
from ticket_agent.traceability.store import UnloggedDecisionError


@dataclass
class Reply:
    parsed: BaseModel
    input_tokens: int = 1250
    output_tokens: int = 150
    cached_input_tokens: int = 0


def rate_limited(after: float = 1.8) -> LLMCallError:
    return LLMCallError(
        f"429 rate limit reached, please try again in {after}s", retryable=True, retry_after=after
    )


def timed_out() -> LLMCallError:
    return LLMCallError("request timed out", retryable=True)


def server_error() -> LLMCallError:
    return LLMCallError("500 internal server error", retryable=True)


def connection_dropped() -> LLMCallError:
    return LLMCallError("connection reset by peer", retryable=True)


def auth_rejected() -> LLMCallError:
    return LLMCallError("401 incorrect API key provided", retryable=False)


def malformed() -> LLMCallError:
    return LLMCallError("returned no parsed object", retryable=False)


def refused() -> LLMCallError:
    return LLMCallError("returned no parsed object, refusal: cannot comply", retryable=False)


class ScriptedLLM:
    """Plays back a per-model script of replies and faults, in order."""

    def __init__(self, script: dict[str, list[Reply | BaseException]]) -> None:
        self._script = {model: list(items) for model, items in script.items()}
        self.calls: list[tuple[str, ModelTier]] = []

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
        self.calls.append((model, tier))
        queue = self._script.get(model, [])
        if not queue:
            raise AssertionError(f"no scripted response left for {model}")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return LLMResult(
            parsed=item.parsed,
            model=model,
            tier=tier,
            input_tokens=item.input_tokens,
            output_tokens=item.output_tokens,
            cached_input_tokens=item.cached_input_tokens,
            cost_usd=estimate_cost(
                model, item.input_tokens, item.output_tokens, item.cached_input_tokens
            ),
            latency_ms=100.0,
        )

    def calls_to(self, model: str) -> int:
        return sum(1 for m, _ in self.calls if m == model)


class FlakyStore:
    """A trace store whose first `failures` writes fail."""

    def __init__(self, inner, failures: int) -> None:
        self._inner = inner
        self.failures_left = failures

    def record(self, outcome, extracted, **kwargs) -> str:
        if self.failures_left > 0:
            self.failures_left -= 1
            raise UnloggedDecisionError("injected: trace store unavailable")
        return self._inner.record(outcome, extracted, **kwargs)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t
