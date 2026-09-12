"""Text embedding with the same accounting and resilience as model calls.

Embeddings are an LLM API call like any other: they cost money, they rate
limit, and they fail. Routing them through the same retry policy and the same
pricing table keeps one honest cost figure per ticket rather than a model cost
plus an invisible embedding cost.

Batching matters here. One request with 16 texts costs the same per token as
16 requests, but takes one round trip instead of sixteen, and counts once
against the request rate limit.
"""

from __future__ import annotations

import time
from typing import Protocol

from ticket_agent.config import get_settings
from ticket_agent.llm.client import LLMCallError, classify_failure, redact_identifiers
from ticket_agent.llm.pricing import estimate_cost
from ticket_agent.resilience.retry import RetryPolicy, retry_call

#: Same shape as the LLM policy. Embeddings are cheap, so a failure that
#: survives this is better handled by degrading retrieval than by waiting.
EMBEDDING_RETRY = RetryPolicy(max_attempts=3, base_delay=0.5, max_delay=8.0, max_total_delay=15.0)


class EmbeddingResult:
    """Vectors plus what they cost. A plain class to stay cheap to build."""

    __slots__ = ("vectors", "model", "input_tokens", "cost_usd", "latency_ms")

    def __init__(
        self,
        vectors: list[list[float]],
        model: str,
        input_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
    ) -> None:
        self.vectors = vectors
        self.model = model
        self.input_tokens = input_tokens
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms


class Embedder(Protocol):
    """What retrieval needs. Tests substitute a deterministic fake."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: list[str]) -> EmbeddingResult: ...


class OpenAIEmbedder:
    def __init__(self, client=None, *, model: str | None = None, timeout: float = 30.0) -> None:
        settings = get_settings()
        self._model = model or settings.embedding_model
        self._dimensions = settings.embedding_dim
        if client is None:
            from openai import OpenAI

            if not settings.openai_api_key:
                raise LLMCallError("OPENAI_API_KEY is not set")
            kwargs = {"api_key": settings.openai_api_key, "timeout": timeout, "max_retries": 0}
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            client = OpenAI(**kwargs)
        self._client = client
        #: Running total, so a ticket's retrieval cost can be attributed.
        self.total_cost_usd = 0.0

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult([], self._model)

        started = time.perf_counter()

        def once():
            try:
                return self._client.embeddings.create(model=self._model, input=texts)
            except Exception as exc:
                retryable, retry_after = classify_failure(exc)
                raise LLMCallError(
                    f"{self._model} embedding failed: {redact_identifiers(str(exc))}",
                    retryable=retryable,
                    retry_after=retry_after,
                ) from exc

        response = retry_call(
            once,
            policy=EMBEDDING_RETRY,
            is_retryable=lambda e: isinstance(e, LLMCallError) and e.retryable,
            retry_after=lambda e: getattr(e, "retry_after", None),
        )

        latency_ms = (time.perf_counter() - started) * 1000
        vectors = [item.embedding for item in response.data]
        tokens = getattr(getattr(response, "usage", None), "prompt_tokens", 0) or 0
        cost = estimate_cost(self._model, tokens, 0)
        self.total_cost_usd += cost
        return EmbeddingResult(vectors, self._model, tokens, cost, latency_ms)
