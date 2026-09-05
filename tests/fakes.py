"""Test doubles.

`FakeLLM` is scripted, not random: each test states exactly what the model
returns. That keeps pipeline tests deterministic and free, and confines real
API spend to the handful of tests marked `live`.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel

from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.client import LLMCallError, LLMResult
from ticket_agent.llm.pricing import estimate_cost


class FakeCall(BaseModel):
    """One recorded call, so tests can assert what was actually sent."""

    model_config = {"arbitrary_types_allowed": True}

    system: str
    user: str
    model: str
    tier: ModelTier


class FakeLLM:
    """Returns queued responses in order.

    Queue an `Exception` instance to make that call raise, which is how the
    failure and escalation paths are exercised.
    """

    def __init__(
        self,
        responses: Iterable[BaseModel | Exception],
        *,
        input_tokens: int = 800,
        output_tokens: int = 120,
        cached_input_tokens: int = 0,
        latency_ms: float = 250.0,
    ) -> None:
        self._responses = list(responses)
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._cached_input_tokens = cached_input_tokens
        self._latency_ms = latency_ms
        self.calls: list[FakeCall] = []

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
        self.calls.append(FakeCall(system=system, user=user, model=model, tier=tier))

        if not self._responses:
            raise AssertionError(f"FakeLLM ran out of scripted responses on call {len(self.calls)}")

        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise LLMCallError(str(nxt)) from nxt

        return LLMResult(
            parsed=nxt,
            model=model,
            tier=tier,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            cached_input_tokens=self._cached_input_tokens,
            cost_usd=estimate_cost(
                model, self._input_tokens, self._output_tokens, self._cached_input_tokens
            ),
            latency_ms=self._latency_ms,
        )

    @property
    def models_used(self) -> list[str]:
        return [c.model for c in self.calls]

    @property
    def tiers_used(self) -> list[ModelTier]:
        return [c.tier for c in self.calls]
