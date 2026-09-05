"""Structured LLM calls with per-call cost and latency attribution.

Every call goes through this layer so that no model call anywhere in the
pipeline can happen without its tokens, cost, and latency being recorded. That
is a precondition for both the cost measurement and the per-ticket cost
ceiling.

The `StructuredLLM` protocol is what the pipeline depends on, never the OpenAI
client directly. Tests substitute a scripted fake, so pipeline logic is tested
deterministically and for free, and only a handful of tests actually spend
money.
"""

from __future__ import annotations

import time
from typing import Protocol, TypeVar

from pydantic import BaseModel

from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.pricing import estimate_cost

T = TypeVar("T", bound=BaseModel)


class LLMCallError(RuntimeError):
    """A model call failed or returned something unusable."""


class LLMResult[T: BaseModel](BaseModel):
    """A parsed response plus everything needed to account for the call."""

    model_config = {"frozen": True, "arbitrary_types_allowed": True}

    parsed: T
    model: str
    tier: ModelTier
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    @property
    def cache_hit_ratio(self) -> float:
        """Share of input tokens served from the prompt cache."""
        if self.input_tokens <= 0:
            return 0.0
        return self.cached_input_tokens / self.input_tokens


class StructuredLLM(Protocol):
    """What the pipeline needs from a model. Nothing more."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        model: str,
        tier: ModelTier,
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        """Return an instance of `schema`, or raise `LLMCallError`."""
        ...


class OpenAIStructuredLLM:
    """Calls OpenAI with a Pydantic schema enforced on the response.

    Schema enforcement is not decoration. It caps output token bloat, and it
    turns a hallucinated field or an out-of-taxonomy label into a parse failure
    at this boundary instead of a corrupt value reaching the decision layer.
    """

    def __init__(self, client=None, *, timeout: float = 30.0) -> None:
        if client is None:
            from openai import OpenAI

            from ticket_agent.config import get_settings

            settings = get_settings()
            if not settings.openai_api_key:
                raise LLMCallError("OPENAI_API_KEY is not set")
            kwargs = {"api_key": settings.openai_api_key, "timeout": timeout}
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            client = OpenAI(**kwargs)
        self._client = client
        self._timeout = timeout

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        model: str,
        tier: ModelTier,
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.parse(
                model=model,
                # The system prompt is static per node (taxonomy, rules, few-shot
                # examples) and sent first so the provider's prompt cache can
                # match on it across tickets.
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=schema,
                temperature=temperature,
            )
        except Exception as exc:
            raise LLMCallError(f"{model} call failed: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000

        choice = response.choices[0]
        parsed = choice.message.parsed
        if parsed is None:
            refusal = getattr(choice.message, "refusal", None)
            raise LLMCallError(
                f"{model} returned no parsed object" + (f", refusal: {refusal}" if refusal else "")
            )

        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0

        return LLMResult[schema](
            parsed=parsed,
            model=response.model or model,
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached,
            cost_usd=estimate_cost(response.model or model, input_tokens, output_tokens, cached),
            latency_ms=latency_ms,
        )
