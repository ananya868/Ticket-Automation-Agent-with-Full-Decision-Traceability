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

import re
import time
from typing import Protocol, TypeVar

from pydantic import BaseModel

from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.pricing import estimate_cost

T = TypeVar("T", bound=BaseModel)

#: A 429 that will never clear. An exhausted balance is reported with the
#: same status code as a rate limit, but waiting cannot fix it, so retrying
#: burns the whole backoff budget per ticket for nothing. Found in a live
#: run: three tickets each spent ~30s retrying an empty account.
_TERMINAL_429 = ("insufficient_quota", "credit_balance_exhausted", "no credits remaining")

#: OpenAI puts the wait in the message text, e.g. "Please try again in 1.846s".
_RETRY_IN = re.compile(r"try again in ([\d.]+)\s*(ms|s)\b", re.IGNORECASE)

#: OpenAI error text includes the organisation ID. It is not a credential, but
#: it identifies the account and has no business in traces, reports or logs.
_ORG_ID = re.compile(r"\borg-[A-Za-z0-9]{16,}\b")


def redact_identifiers(text: str) -> str:
    """Strip provider account identifiers from text before it is stored."""
    return _ORG_ID.sub("org-REDACTED", text)


class LLMCallError(RuntimeError):
    """A model call failed or returned something unusable.

    `retryable` separates a transient failure worth retrying (rate limit,
    timeout, server error, dropped connection) from one that fails the same way
    every time (malformed output, refusal, rejected credentials). Retrying the
    second kind only spends time and money on the same answer.

    `retry_after` carries the provider's own wait hint in seconds, when given.
    """

    def __init__(
        self, message: str, *, retryable: bool = False, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


def classify_failure(exc: BaseException) -> tuple[bool, float | None]:
    """Is this failure transient, and did the provider say when to retry?"""
    import openai

    transient = (
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.InternalServerError,
    )
    retryable = isinstance(exc, transient) or (
        isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", 0) >= 500
    )
    if retryable and any(marker in str(exc).lower() for marker in _TERMINAL_429):
        # Out of credit, not out of capacity. Fail fast so the ticket reaches a
        # human now instead of after a full retry budget per tier.
        return False, None
    return retryable, _retry_after_seconds(exc)


def _retry_after_seconds(exc: BaseException) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        for key, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
            raw = headers.get(key)
            if raw:
                try:
                    return float(raw) * scale
                except ValueError:
                    pass
    match = _RETRY_IN.search(str(exc))
    if match:
        value = float(match.group(1))
        return value / 1000 if match.group(2).lower() == "ms" else value
    return None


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
            # The SDK retries twice by default, silently. Those retries cannot
            # be counted, timed, or attributed, and in the first evaluation two
            # rate-limited tickets failed after them anyway. Retrying belongs to
            # the resilience layer, where every retry is visible.
            kwargs = {"api_key": settings.openai_api_key, "timeout": timeout, "max_retries": 0}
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
            retryable, retry_after = classify_failure(exc)
            raise LLMCallError(
                f"{model} call failed: {redact_identifiers(str(exc))}",
                retryable=retryable,
                retry_after=retry_after,
            ) from exc

        latency_ms = (time.perf_counter() - started) * 1000

        choice = response.choices[0]
        parsed = choice.message.parsed
        if parsed is None:
            # Not retryable on the same model: it would likely refuse or
            # misformat again. The escalation path tries a different model.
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
