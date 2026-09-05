from __future__ import annotations

from datetime import UTC, datetime

import pytest

from ticket_agent.domain.decision import DecisionOutcome, FactorResult, RetrievedItem
from ticket_agent.domain.enums import (
    AgentAction,
    DecisionFactor,
    IssueCategory,
    Language,
    ModelTier,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import ExtractedTicket, normalize_requester_id


def all_factors(triggered: set[DecisionFactor] | None = None) -> list[FactorResult]:
    """Every factor evaluated exactly once, which is what the store requires."""
    fired = triggered or set()
    return [
        FactorResult(
            factor=factor,
            triggered=factor in fired,
            confidence=0.9 if factor in fired else 0.1,
            evidence=f"{factor.value} evaluated",
        )
        for factor in DecisionFactor
    ]


@pytest.fixture
def extracted() -> ExtractedTicket:
    return ExtractedTicket(
        requester_identity="anna.mueller@corp.de",
        requester_id=normalize_requester_id("anna.mueller@corp.de"),
        category=IssueCategory.NETWORK_CONNECTIVITY,
        affected_system="VPN",
        urgency=Urgency.HIGH,
        summary="VPN disconnects roughly every 10 minutes since yesterday.",
        first_occurrence=datetime(2026, 9, 4, 9, 0, tzinfo=UTC),
        created_at=datetime(2026, 9, 5, 8, 30, tzinfo=UTC),
        error_code=None,
        symptom_keywords=["vpn", "disconnect", "intermittent"],
        source_channel=SourceChannel.EMAIL,
        has_attachment=False,
        language=Language.EN,
    )


@pytest.fixture
def outcome() -> DecisionOutcome:
    return DecisionOutcome(
        ticket_id="TCK-1234",
        action=AgentAction.ROUTE_WITH_CONTEXT,
        confidence=0.82,
        rationale=(
            "No templated fix matches an intermittent VPN drop, and severity is "
            "below the escalation threshold, so route to Network with the summary."
        ),
        factor_results=all_factors({DecisionFactor.KB_SIMILARITY}),
        retrieved_context=[
            RetrievedItem(
                source="kb_articles",
                item_id="KB-311",
                score=0.71,
                excerpt="VPN client drops on unstable Wi-Fi.",
            )
        ],
        model_tier=ModelTier.CHEAP,
        model_name="gpt-4o-mini",
        input_tokens=820,
        output_tokens=140,
        cost_usd=0.00021,
        latency_ms=940.0,
    )
