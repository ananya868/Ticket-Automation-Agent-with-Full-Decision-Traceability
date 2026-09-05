"""Extraction node tests, all against a scripted fake model.

These cover the parts that are ours: what we ask the model for, what we refuse
to take from it, how tiers escalate, and how cost is accumulated. Whether the
real model extracts well is a separate question, answered by the golden set.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tests.fakes import FakeLLM
from ticket_agent.domain.enums import (
    IssueCategory,
    Language,
    ModelTier,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import RawTicket, normalize_requester_id
from ticket_agent.llm.router import ModelRouter
from ticket_agent.pipeline.extraction import (
    SYSTEM_PROMPT,
    ExtractionOutcome,
    TicketExtraction,
    build_user_prompt,
    extract,
    to_extracted_ticket,
)

CREATED = datetime(2026, 9, 5, 9, 0, tzinfo=UTC)


def raw(**overrides) -> RawTicket:
    base = {
        "ticket_id": "TCK-1",
        "body": "My VPN keeps disconnecting every 10 minutes since yesterday.",
        "requester_identity": "anna.mueller@corp.de",
        "source_channel": SourceChannel.EMAIL,
        "created_at": CREATED,
        "has_attachment": False,
    }
    base.update(overrides)
    return RawTicket(**base)


def extraction(**overrides) -> TicketExtraction:
    base = {
        "category": IssueCategory.NETWORK_CONNECTIVITY,
        "affected_system": "VPN",
        "urgency": Urgency.NORMAL,
        "summary": "VPN drops every ten minutes.",
        "first_occurrence_iso": None,
        "error_code": None,
        "symptom_keywords": ["vpn", "disconnect"],
        "language": Language.EN,
        "ambiguous": False,
    }
    base.update(overrides)
    return TicketExtraction(**base)


class TestPromptConstruction:
    def test_system_prompt_is_static_across_tickets(self):
        """Prompt caching depends on the static half being byte-identical."""
        llm = FakeLLM([extraction(), extraction()])
        extract(raw(ticket_id="A"), llm)
        extract(raw(ticket_id="B", body="Different text entirely"), llm)
        assert llm.calls[0].system == llm.calls[1].system == SYSTEM_PROMPT

    def test_user_prompt_carries_the_creation_time(self):
        """The model needs it to resolve "since yesterday" into a timestamp."""
        assert CREATED.isoformat() in build_user_prompt(raw())

    def test_user_prompt_carries_the_ticket_body(self):
        assert "VPN keeps disconnecting" in build_user_prompt(raw())


class TestFieldProvenance:
    def test_system_known_facts_are_not_taken_from_the_model(self):
        """Channel, timestamp, attachment and identity are already known."""
        ticket = raw(
            source_channel=SourceChannel.CHAT_WIDGET,
            has_attachment=True,
            requester_identity="jonas.weber@corp.de",
        )
        result = to_extracted_ticket(extraction(), ticket)
        assert result.source_channel is SourceChannel.CHAT_WIDGET
        assert result.has_attachment is True
        assert result.created_at == CREATED
        assert result.requester_identity == "jonas.weber@corp.de"

    def test_requester_id_is_computed_not_generated(self):
        result = to_extracted_ticket(extraction(), raw())
        assert result.requester_id == normalize_requester_id("anna.mueller@corp.de")

    def test_text_derived_fields_come_from_the_model(self):
        result = to_extracted_ticket(
            extraction(category=IssueCategory.HARDWARE_FAULT, affected_system="Laptop"),
            raw(),
        )
        assert result.category is IssueCategory.HARDWARE_FAULT
        assert result.affected_system == "Laptop"


class TestFirstOccurrenceParsing:
    def test_valid_timestamp_before_creation_is_kept(self):
        yesterday = (CREATED - timedelta(days=1)).isoformat()
        result = to_extracted_ticket(extraction(first_occurrence_iso=yesterday), raw())
        assert result.first_occurrence == CREATED - timedelta(days=1)

    def test_timestamp_after_creation_is_discarded(self):
        """A problem cannot start after the ticket about it was filed."""
        future = (CREATED + timedelta(days=1)).isoformat()
        result = to_extracted_ticket(extraction(first_occurrence_iso=future), raw())
        assert result.first_occurrence is None

    def test_unparseable_timestamp_is_discarded_not_raised(self):
        """A bad timestamp must not fail the whole ticket."""
        result = to_extracted_ticket(extraction(first_occurrence_iso="last Tuesday-ish"), raw())
        assert result.first_occurrence is None

    def test_zulu_suffix_is_accepted(self):
        result = to_extracted_ticket(extraction(first_occurrence_iso="2026-09-04T09:00:00Z"), raw())
        assert result.first_occurrence is not None

    def test_naive_timestamp_inherits_the_ticket_timezone(self):
        """Otherwise SLA arithmetic hits a naive vs aware comparison."""
        result = to_extracted_ticket(extraction(first_occurrence_iso="2026-09-04T09:00:00"), raw())
        assert result.first_occurrence is not None
        assert result.first_occurrence.tzinfo is not None

    def test_null_stays_null(self):
        assert to_extracted_ticket(extraction(), raw()).first_occurrence is None


class TestTierRouting:
    def test_normal_ticket_stays_on_the_cheap_tier(self):
        llm = FakeLLM([extraction()])
        outcome = extract(raw(), llm)
        assert outcome.model_tier is ModelTier.CHEAP
        assert outcome.escalated is False
        assert outcome.attempts == 1

    def test_ambiguous_flag_escalates_to_premium(self):
        llm = FakeLLM([extraction(ambiguous=True), extraction(ambiguous=False)])
        outcome = extract(raw(), llm)
        assert outcome.escalated is True
        assert outcome.model_tier is ModelTier.PREMIUM
        assert outcome.attempts == 2
        assert "ambiguous" in outcome.routing_reason

    def test_blocking_urgency_escalates_to_premium(self):
        llm = FakeLLM([extraction(urgency=Urgency.BLOCKING), extraction(urgency=Urgency.BLOCKING)])
        outcome = extract(raw(), llm)
        assert outcome.escalated is True
        assert "high stakes" in outcome.routing_reason

    def test_high_urgency_alone_does_not_escalate(self):
        """Only blocking is high stakes. Escalating on high would erase the saving."""
        llm = FakeLLM([extraction(urgency=Urgency.HIGH)])
        outcome = extract(raw(), llm)
        assert outcome.escalated is False

    def test_cheap_tier_failure_escalates_and_recovers(self):
        llm = FakeLLM([RuntimeError("timeout"), extraction()])
        outcome = extract(raw(), llm)
        assert outcome.escalated is True
        assert outcome.attempts == 2
        assert outcome.extracted.category is IssueCategory.NETWORK_CONNECTIVITY

    def test_first_call_is_always_cheap(self):
        llm = FakeLLM([extraction(urgency=Urgency.BLOCKING), extraction()])
        extract(raw(), llm)
        assert llm.tiers_used[0] is ModelTier.CHEAP

    def test_baseline_mode_uses_premium_once_with_no_escalation(self):
        """The comparison run for the cost claim."""
        llm = FakeLLM([extraction(ambiguous=True)])
        outcome = extract(raw(), llm, force_baseline=True)
        assert outcome.model_tier is ModelTier.PREMIUM
        assert outcome.attempts == 1
        assert outcome.escalated is False


class TestCostAccounting:
    def test_single_call_cost_is_recorded(self):
        llm = FakeLLM([extraction()], input_tokens=800, output_tokens=120)
        outcome = extract(raw(), llm)
        assert outcome.cost_usd == pytest.approx(0.000192)

    def test_escalation_charges_both_attempts(self):
        """Charging only the winning call would flatter the optimized pipeline."""
        llm = FakeLLM([extraction(ambiguous=True), extraction()])
        outcome = extract(raw(), llm)
        single = FakeLLM([extraction()])
        baseline = extract(raw(), single)
        assert outcome.cost_usd > baseline.cost_usd
        assert outcome.input_tokens == baseline.input_tokens * 2

    def test_failed_attempt_costs_nothing_but_still_escalates(self):
        """A call that raised produced no billable usage we can observe."""
        llm = FakeLLM([RuntimeError("boom"), extraction()])
        outcome = extract(raw(), llm)
        assert outcome.attempts == 2
        assert outcome.cost_usd > 0

    def test_latency_accumulates_across_attempts(self):
        llm = FakeLLM([extraction(ambiguous=True), extraction()], latency_ms=300.0)
        outcome = extract(raw(), llm)
        assert outcome.latency_ms == pytest.approx(600.0)

    def test_cached_tokens_are_carried_through(self):
        llm = FakeLLM([extraction()], input_tokens=1000, cached_input_tokens=700)
        outcome = extract(raw(), llm)
        assert outcome.cached_input_tokens == 700

    def test_optimized_routing_beats_the_premium_baseline(self):
        """The cost lever, demonstrated on identical token counts."""
        optimized = extract(raw(), FakeLLM([extraction()]))
        baseline = extract(raw(), FakeLLM([extraction()]), force_baseline=True)
        assert optimized.cost_usd < baseline.cost_usd


class TestOutcomeShape:
    def test_outcome_feeds_the_decision_layer_directly(
        self,
    ):
        outcome = extract(raw(), FakeLLM([extraction()]))
        assert isinstance(outcome, ExtractionOutcome)
        # The decision layer takes an ExtractedTicket, so this must be complete.
        assert outcome.extracted.summary
        assert outcome.extracted.requester_id.startswith("req_")

    def test_router_is_injectable(self):
        llm = FakeLLM([extraction()])
        outcome = extract(raw(), llm, ModelRouter())
        assert outcome.model_name
