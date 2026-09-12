"""A local model behind the same interface as the OpenAI client.

Exists so the pipeline can be demonstrated without API credit, and so nothing
upstream has to know which provider it is talking to. The extraction node, the
resilience wrapper, the cost ceiling and the audit trail all see the same
`StructuredLLM` protocol and the same `LLMCallError`.

Chosen model: llama3.1:8b. On a spot check of the three tickets that exposed
earlier extraction bugs it was the only installed model to get all three
right: it named "Windows" in a password ticket where qwen2.5:7b returned no
system, and it read a vague English ticket as English where qwen2.5 said
German. That is three tickets, not an evaluation. The golden set is the place
for a real number.

Structured output uses Ollama's native `format` field with the Pydantic JSON
schema, and the reply is still validated here, because a local model honouring
a schema most of the time is not the same as always.
"""

from __future__ import annotations

import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.client import LLMCallError, LLMResult

T = TypeVar("T", bound=BaseModel)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_LOCAL_MODEL = "llama3.1:8b"


class OllamaStructuredLLM:
    """Calls a local Ollama model with a Pydantic schema enforced on the reply.

    Cost is recorded as zero, because there is no per-token price. That is not
    the same as free: local inference still costs hardware and time, and the
    latency here is real. Cost figures quoted from this project come from the
    OpenAI evaluation runs, never from local ones.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 180.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        # Generous by default: the first call after a model is unloaded pays
        # several seconds of load time before any tokens are produced.
        self._client = client or httpx.Client(timeout=timeout)

    def available_models(self) -> list[str]:
        """Models pulled into the local Ollama, or an empty list if it is down."""
        try:
            response = self._client.get(f"{self._base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except Exception:
            return []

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
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema.model_json_schema(),
            "stream": False,
            "options": {"temperature": temperature},
        }
        started = time.perf_counter()
        try:
            response = self._client.post(f"{self._base_url}/api/chat", json=payload)
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            # The server is down or still loading the model. Both clear on
            # their own, so they are worth a retry.
            raise LLMCallError(
                f"{model} local call failed: {type(exc).__name__}: {exc}", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMCallError(f"{model} local call failed: {exc}", retryable=False) from exc

        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code == 404:
            # Model not pulled. Retrying will not pull it.
            raise LLMCallError(
                f"{model} is not available in the local Ollama. Run: ollama pull {model}",
                retryable=False,
            )
        if response.status_code >= 500:
            raise LLMCallError(
                f"{model} local server error {response.status_code}: {response.text[:200]}",
                retryable=True,
            )
        if response.status_code >= 400:
            raise LLMCallError(
                f"{model} rejected the request {response.status_code}: {response.text[:200]}",
                retryable=False,
            )

        try:
            body = response.json()
            content = body["message"]["content"]
            parsed = schema.model_validate_json(content)
        except (ValueError, KeyError, ValidationError) as exc:
            # Not retryable on the same model at temperature 0: it would most
            # likely produce the same malformed reply. Escalation tries again.
            raise LLMCallError(
                f"{model} returned output that does not match the schema: {str(exc)[:300]}",
                retryable=False,
            ) from exc

        return LLMResult[schema](
            parsed=parsed,
            model=model,
            tier=tier,
            input_tokens=body.get("prompt_eval_count", 0) or 0,
            output_tokens=body.get("eval_count", 0) or 0,
            cached_input_tokens=0,
            cost_usd=0.0,
            latency_ms=latency_ms,
        )
