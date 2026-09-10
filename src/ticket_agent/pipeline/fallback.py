"""The safe default when a ticket cannot be processed normally.

A ticket whose extraction failed still gets a decision and an audit record: it
is routed to a human with the raw text, and the record says plainly that no
factor was evaluated and why. The alternatives are both worse. Dropping the
ticket loses it. Guessing fields for it produces a confident decision on
invented data, which is exactly what an audit is meant to catch.

Everything here is defensive by construction. The fallback runs when something
has already gone wrong, so it must not be able to fail itself.
"""

from __future__ import annotations

from ticket_agent.domain.decision import DecisionOutcome, FactorResult
from ticket_agent.domain.enums import (
    AgentAction,
    DecisionFactor,
    IssueCategory,
    Language,
    ModelTier,
    Urgency,
)
from ticket_agent.domain.ticket import ExtractedTicket, RawTicket, normalize_requester_id

FALLBACK_SUMMARY = (
    "Automatic extraction did not complete. The raw ticket is attached for manual triage."
)
UNKNOWN_REQUESTER_ID = "req_unknown"

_GERMAN_HINTS = {
    "ich",
    "nicht",
    "und",
    "der",
    "die",
    "das",
    "ist",
    "mein",
    "meine",
    "bitte",
    "seit",
    "kann",
    "geht",
    "funktioniert",
    "keine",
    "mit",
}


def guess_language(text: str) -> Language:
    """Crude, but enough to address the requester in the right language."""
    words = {w.strip(".,;:!?").lower() for w in text.split()}
    return Language.DE if len(words & _GERMAN_HINTS) >= 2 else Language.EN


def _safe_requester_id(identity: str) -> str:
    try:
        return normalize_requester_id(identity)
    except ValueError:
        return UNKNOWN_REQUESTER_ID


def fallback_extraction(raw: RawTicket) -> ExtractedTicket:
    """Only facts the system already knows. Nothing inferred from the text."""
    return ExtractedTicket(
        requester_identity=raw.requester_identity,
        requester_id=_safe_requester_id(raw.requester_identity),
        category=IssueCategory.OTHER,
        affected_system=None,
        urgency=Urgency.NORMAL,
        summary=FALLBACK_SUMMARY,
        first_occurrence=None,
        created_at=raw.created_at,
        error_code=None,
        symptom_keywords=[],
        source_channel=raw.source_channel,
        has_attachment=raw.has_attachment,
        language=guess_language(raw.body),
    )


def fallback_decision(
    ticket_id: str,
    *,
    reason: str,
    cost_ceiling_hit: bool = False,
    cost_usd: float = 0.0,
) -> DecisionOutcome:
    """Route to a human, recording every factor as unevaluated and why.

    All 8 factors are still present, because the trace store refuses an
    incomplete decision. Each says it was not evaluated rather than pretending
    to a verdict.
    """
    short = " ".join(reason.split())[:300]
    return DecisionOutcome(
        ticket_id=ticket_id,
        action=AgentAction.ROUTE_WITH_CONTEXT,
        confidence=0.0,
        rationale=(
            f"Chose {AgentAction.ROUTE_WITH_CONTEXT.value} as the safe default because "
            f"{short[:1000]}. No decision factor was evaluated, so a human must triage "
            f"this ticket from the raw text."
        ),
        factor_results=[
            FactorResult(
                factor=factor,
                triggered=False,
                confidence=0.0,
                evidence=f"Not evaluated, {short}.",
            )
            for factor in DecisionFactor
        ],
        model_tier=ModelTier.NONE,
        cost_usd=cost_usd,
        cost_ceiling_hit=cost_ceiling_hit,
        fallback_used=True,
    )
