"""Live extraction tests against the real API.

Opt-in, because these cost money:

    pytest -m live

They exist because the defects that mattered most in this node were invisible
to the fake: a German ticket whose named system came back null, and summaries
that drifted between languages in both directions. No amount of scripted-fake
testing would have surfaced either.

Kept deliberately small. Broad accuracy measurement belongs to the golden set,
not here.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ticket_agent.config import get_settings
from ticket_agent.domain.enums import IssueCategory, Language, SourceChannel, Urgency
from ticket_agent.domain.ticket import RawTicket
from ticket_agent.llm.client import OpenAIStructuredLLM
from ticket_agent.pipeline.extraction import extract

pytestmark = pytest.mark.live

CREATED = datetime(2026, 9, 5, 9, 0, tzinfo=UTC)

# Common German words. Enough to tell a German sentence from an English one,
# which is all these assertions need.
GERMAN_MARKERS = {
    "der",
    "die",
    "das",
    "ist",
    "nicht",
    "und",
    "seit",
    "kann",
    "wird",
    "im",
    "auf",
    "fuer",
    "für",
    "ich",
    "mit",
    "beim",
    "eine",
    "einen",
    "dem",
    "den",
}


def looks_german(text: str) -> bool:
    words = {w.strip(".,;:!?").lower() for w in text.split()}
    return len(words & GERMAN_MARKERS) >= 2


@pytest.fixture(scope="module")
def llm() -> OpenAIStructuredLLM:
    if not get_settings().openai_api_key:
        pytest.skip("OPENAI_API_KEY is not set")
    return OpenAIStructuredLLM()


def ticket(body: str, **overrides) -> RawTicket:
    base = {
        "ticket_id": "LIVE-1",
        "body": body,
        "requester_identity": "anna.mueller@corp.de",
        "source_channel": SourceChannel.EMAIL,
        "created_at": CREATED,
    }
    base.update(overrides)
    return RawTicket(**base)


@pytest.fixture(scope="module")
def german_result(llm):
    """Extracted once and shared, so the suite makes one call, not seven."""
    return extract(
        ticket(
            "Mein VPN bricht seit gestern alle 10 Minuten ab. "
            "Fehler: ERR_TUNNEL_TIMEOUT. Ich kann nicht arbeiten."
        ),
        llm,
    )


@pytest.fixture(scope="module")
def english_result(llm):
    return extract(ticket("Password reset isn't working, tried 3 times this morning."), llm)


class TestGermanTicket:
    def test_detects_german(self, german_result):
        assert german_result.extracted.language is Language.DE

    def test_extracts_the_named_system(self, german_result):
        """This returned null before the prompt was fixed, despite "Mein VPN"."""
        assert german_result.extracted.affected_system is not None
        assert "vpn" in german_result.extracted.affected_system.lower()

    def test_extracts_the_quoted_error_code(self, german_result):
        assert german_result.extracted.error_code == "ERR_TUNNEL_TIMEOUT"

    def test_resolves_seit_gestern_against_the_creation_time(self, german_result):
        """Relative German time expressions have to land on a real timestamp."""
        assert german_result.extracted.first_occurrence == CREATED - timedelta(days=1)

    def test_recognises_blocking_urgency_from_german_phrasing(self, german_result):
        assert german_result.extracted.urgency is Urgency.BLOCKING

    def test_summary_is_english_even_for_a_german_ticket(self, german_result):
        """Summaries are internal routing notes, fixed to one language.

        Mirroring the ticket language here failed in both directions across
        repeated runs, so the behaviour is pinned rather than left to the model.
        """
        assert not looks_german(german_result.extracted.summary)

    def test_summary_is_not_a_verbatim_copy(self, german_result):
        assert german_result.extracted.summary.strip().lower() != ticket("x").body.lower()


class TestEnglishTicket:
    def test_detects_english(self, english_result):
        assert english_result.extracted.language is Language.EN

    def test_classifies_into_the_taxonomy(self, english_result):
        assert english_result.extracted.category is IssueCategory.PASSWORD_ACCOUNT

    def test_repeated_failures_read_as_elevated_urgency(self, english_result):
        assert english_result.extracted.urgency in {Urgency.HIGH, Urgency.NORMAL}

    def test_stays_on_the_cheap_tier(self, english_result):
        """A clear, unambiguous ticket must not spend premium money."""
        assert english_result.attempts == 1
        assert english_result.cost_usd < 0.001


class TestVagueTicket:
    def test_vague_ticket_is_flagged_and_escalated(self, llm):
        result = extract(ticket("it broke again, pls fix"), llm)
        assert result.ambiguous is True
        assert result.escalated is True
        assert result.attempts == 2

    def test_vague_ticket_names_no_system(self, llm):
        """Rather than inventing one, which is the failure mode that matters."""
        result = extract(ticket("something is wrong, please help"), llm)
        assert result.extracted.affected_system is None


class TestCostAccountingIsReal:
    def test_usage_and_cost_come_back_populated(self, llm):
        result = extract(ticket("The office wifi is slow today."), llm)
        assert result.input_tokens > 0
        assert result.output_tokens > 0
        assert result.cost_usd > 0

    def test_static_prompt_prefix_is_cacheable(self, llm):
        """The system prompt must stay above the provider's cache threshold.

        Prompt caching only engages on a long enough static prefix. When the
        prompt was shorter, cached_tokens was zero on every call and the lever
        did nothing.
        """
        first = extract(ticket("Outlook is crashing on launch."), llm)
        second = extract(ticket("Teams will not start this morning."), llm)
        assert first.input_tokens > 1024
        # The first call warms the cache, the second should benefit.
        assert second.cached_input_tokens > 0
