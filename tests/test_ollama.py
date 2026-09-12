"""Local model adapter tests.

The HTTP layer is replaced with httpx's MockTransport, so these run without an
Ollama server: what is tested is the translation between Ollama's replies and
the pipeline's contract, especially which failures are worth retrying.

One test is marked `ollama` and runs the real local model through the whole
graph. It is opt-in, because CI has no GPU and no model weights:

    pytest -m ollama
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from ticket_agent.config import get_settings
from ticket_agent.domain.enums import IssueCategory, Language, ModelTier, SourceChannel, Urgency
from ticket_agent.domain.ticket import RawTicket
from ticket_agent.llm.client import LLMCallError
from ticket_agent.llm.ollama import DEFAULT_LOCAL_MODEL, OllamaStructuredLLM
from ticket_agent.llm.pricing import UnknownModelPriceError, estimate_cost, price_for
from ticket_agent.llm.router import ModelRouter
from ticket_agent.pipeline.extraction import TicketExtraction

VALID = {
    "category": "software_bug",
    "affected_system": "SAP",
    "urgency": "blocking",
    "summary": "SAP is down for the accounting team.",
    "first_occurrence_iso": None,
    "error_code": "SAP-ERR-1042",
    "symptom_keywords": ["sap", "outage"],
    "language": "de",
    "ambiguous": False,
}


def adapter(handler) -> OllamaStructuredLLM:
    return OllamaStructuredLLM(client=httpx.Client(transport=httpx.MockTransport(handler)))


def chat_reply(content, *, status: int = 200, prompt_tokens: int = 1171, output_tokens: int = 140):
    def handler(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status, text="error body")
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": prompt_tokens,
                "eval_count": output_tokens,
            },
        )

    return handler


def call(llm: OllamaStructuredLLM):
    return llm.complete(
        system="system prompt",
        user="ticket",
        schema=TicketExtraction,
        model=DEFAULT_LOCAL_MODEL,
        tier=ModelTier.CHEAP,
    )


class TestSuccessfulReply:
    def test_parses_into_the_schema(self):
        result = call(adapter(chat_reply(json.dumps(VALID))))
        assert result.parsed.category is IssueCategory.SOFTWARE_BUG
        assert result.parsed.urgency is Urgency.BLOCKING
        assert result.parsed.language is Language.DE

    def test_records_tokens_latency_and_zero_cost(self):
        result = call(adapter(chat_reply(json.dumps(VALID), prompt_tokens=900, output_tokens=120)))
        assert result.input_tokens == 900
        assert result.output_tokens == 120
        assert result.cost_usd == 0.0
        assert result.latency_ms >= 0.0
        assert result.tier is ModelTier.CHEAP

    def test_sends_the_schema_and_temperature_zero(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return chat_reply(json.dumps(VALID))(request)

        call(adapter(handler))
        assert seen["format"]["properties"]["category"]
        assert seen["options"]["temperature"] == 0.0
        assert seen["stream"] is False


class TestFailureClassification:
    def test_output_that_breaks_the_schema_is_not_retried(self):
        """Same model, temperature 0: it would produce the same bad reply."""
        bad = dict(VALID, category="coffee_machine")
        with pytest.raises(LLMCallError) as info:
            call(adapter(chat_reply(json.dumps(bad))))
        assert info.value.retryable is False

    def test_non_json_output_is_not_retried(self):
        with pytest.raises(LLMCallError) as info:
            call(adapter(chat_reply("sorry, I cannot help with that")))
        assert info.value.retryable is False

    def test_a_missing_model_is_not_retried_and_says_how_to_fix_it(self):
        with pytest.raises(LLMCallError) as info:
            call(adapter(chat_reply("", status=404)))
        assert info.value.retryable is False
        assert "ollama pull" in str(info.value)

    def test_a_server_error_is_retried(self):
        with pytest.raises(LLMCallError) as info:
            call(adapter(chat_reply("", status=500)))
        assert info.value.retryable is True

    def test_a_server_that_is_down_is_retried(self):
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        with pytest.raises(LLMCallError) as info:
            call(adapter(refuse))
        assert info.value.retryable is True

    def test_a_timeout_is_retried(self):
        """The first call after a model unloads can take a while to start."""

        def slow(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        with pytest.raises(LLMCallError) as info:
            call(adapter(slow))
        assert info.value.retryable is True


class TestModelDiscovery:
    def test_lists_pulled_models(self):
        def tags(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"models": [{"name": "llama3.1:8b"}, {"name": "qwen2.5:7b"}]}
            )

        assert adapter(tags).available_models() == ["llama3.1:8b", "qwen2.5:7b"]

    def test_a_down_server_lists_nothing_rather_than_raising(self):
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        assert adapter(refuse).available_models() == []


class TestLocalPricing:
    def test_local_models_are_priced_explicitly_at_zero(self):
        assert estimate_cost(DEFAULT_LOCAL_MODEL, 10_000, 1_000) == 0.0

    def test_an_unpriced_local_model_still_raises(self):
        """Zero is an explicit entry, not a loophole: a typo must not become free."""
        with pytest.raises(UnknownModelPriceError):
            price_for("llama3.1:70b")


def local_router(model: str = DEFAULT_LOCAL_MODEL) -> ModelRouter:
    return ModelRouter(
        get_settings().model_copy(update={"model_cheap": model, "model_premium": model})
    )


@pytest.mark.ollama
@pytest.mark.integration
def test_a_german_ticket_runs_through_the_graph_on_the_local_model(store):
    """The demo path, end to end: real local model, real graph, real audit record."""
    llm = OllamaStructuredLLM()
    if DEFAULT_LOCAL_MODEL not in llm.available_models():
        pytest.skip(f"{DEFAULT_LOCAL_MODEL} is not pulled into the local Ollama")

    from ticket_agent.pipeline.process import ProcessingPath, process_ticket

    now = datetime(2026, 9, 12, 12, 0, tzinfo=UTC)
    raw = RawTicket(
        ticket_id=f"OL-{uuid.uuid4().hex[:6]}",
        body=(
            "SAP ist komplett ausgefallen, Fehlermeldung SAP-ERR-1042. "
            "Die Buchhaltung steht still."
        ),
        requester_identity="sophie.becker@corp.de",
        source_channel=SourceChannel.EMAIL,
        created_at=now - timedelta(minutes=4),
    )
    result = process_ticket(raw, llm=llm, store=store, now=now, router=local_router())

    assert result.path is ProcessingPath.NORMAL
    assert result.extracted.language is Language.DE
    assert result.extracted.error_code == "SAP-ERR-1042"
    assert result.outcome.cost_usd == 0.0
    assert store.for_ticket(raw.ticket_id)
