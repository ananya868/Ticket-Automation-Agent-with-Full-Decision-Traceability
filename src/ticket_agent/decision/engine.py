"""Turns 8 factor results into exactly one action.

Action selection is a fixed precedence ladder, not a model call. That is a
deliberate choice: the rule that decides whether a ticket gets closed
automatically or escalated to a human is the part of this system most likely to
be questioned by Legal or Risk, so it needs to be inspectable, diffable, and
identical on every replay. The LLM's job is extraction and classification, not
adjudication.

Precedence, highest first, with the reason each sits where it does:

1. Priority escalation. Severity overrides everything by policy.
2. Potential incident. An outage affecting several people outranks anything
   done about one ticket in isolation.
3. Duplicate. Link to the existing thread before opening new work.
4. Request clarification. Never guess a fix from an underspecified ticket.
5. Auto-resolve. A known templated fix closes it outright.
6. Self-service deflection. No template, but a good enough article to send.
7. SLA risk. Nothing above applied, and the clock is running out.
8. Route with context. The residual path, a human picks it up.

`TREND_REPORTING` is intentionally absent. It is an aggregate, dashboard-level
action over resolved tickets, not an outcome any single ticket can select.
"""

from __future__ import annotations

from ticket_agent.decision.context import DecisionContext
from ticket_agent.decision.factors import ALL_FACTORS
from ticket_agent.decision.policy import DEFAULT_POLICY, DecisionPolicy
from ticket_agent.domain.decision import DecisionOutcome, FactorResult, RetrievedItem
from ticket_agent.domain.enums import AgentAction, DecisionFactor, ModelTier

#: Factor to action, in precedence order. The first triggered factor decides.
PRECEDENCE: tuple[tuple[DecisionFactor, AgentAction], ...] = (
    (DecisionFactor.SEVERITY_THRESHOLD, AgentAction.PRIORITY_ESCALATION),
    (DecisionFactor.RECENT_PATTERN_MATCH, AgentAction.FLAG_POTENTIAL_INCIDENT),
    (DecisionFactor.CATEGORY_VOLUME_SPIKE, AgentAction.FLAG_POTENTIAL_INCIDENT),
    (DecisionFactor.REQUESTER_DUPLICATE, AgentAction.DUPLICATE_DETECTION),
    (DecisionFactor.MISSING_REQUIRED_INFO, AgentAction.REQUEST_CLARIFICATION),
    (DecisionFactor.KNOWN_TEMPLATED_ISSUE, AgentAction.AUTO_RESOLVE),
    (DecisionFactor.KB_SIMILARITY, AgentAction.SELF_SERVICE_DEFLECTION),
    (DecisionFactor.SLA_RISK, AgentAction.SLA_RISK_FLAGGING),
)

DEFAULT_ACTION = AgentAction.ROUTE_WITH_CONTEXT


def evaluate_factors(
    ctx: DecisionContext, policy: DecisionPolicy = DEFAULT_POLICY
) -> list[FactorResult]:
    """Run all 8 factors. Always returns 8 results, one per factor."""
    return [check(ctx, policy) for check in ALL_FACTORS]


def select_action(
    results: list[FactorResult],
) -> tuple[AgentAction, FactorResult | None]:
    """Walk the precedence ladder. Returns the action and the factor that won.

    The deciding factor is returned alongside the action because the audit
    record has to say which rule fired, not just what happened.
    """
    by_factor = {r.factor: r for r in results}
    for factor, action in PRECEDENCE:
        result = by_factor.get(factor)
        if result is not None and result.triggered:
            return action, result
    return DEFAULT_ACTION, None


def build_rationale(
    action: AgentAction,
    deciding: FactorResult | None,
    results: list[FactorResult],
    ctx: DecisionContext,
) -> str:
    """Compose the human-readable justification stored in the audit record.

    Written for someone reading it months later with no memory of the ticket,
    so it states the rule that fired, the evidence behind it, and what else was
    competing for the decision.
    """
    if deciding is None:
        parts = [
            f"Chose {action.value} because no decision factor fired. "
            f"Ticket falls through to a human with the extracted summary "
            f"attached: {ctx.extracted.summary}"
        ]
    else:
        parts = [f"Chose {action.value} because {deciding.factor.value} fired. {deciding.evidence}"]

    others = [
        r.factor.value
        for r in results
        if r.triggered and (deciding is None or r.factor is not deciding.factor)
    ]
    if others:
        parts.append("Also triggered but outranked by precedence: " + ", ".join(others) + ".")

    unevaluated = [r.factor.value for r in results if r.evidence.startswith("Not evaluated")]
    if unevaluated:
        parts.append(
            "Could not be evaluated because retrieval was degraded: "
            + ", ".join(unevaluated)
            + ". The decision was made on the remaining evidence."
        )

    return " ".join(parts)


def collect_retrieved_context(ctx: DecisionContext) -> list[RetrievedItem]:
    """Flatten everything the decision looked at into audit-record shape."""
    items = [
        RetrievedItem(
            source="kb_articles",
            item_id=m.article_id,
            score=m.score,
            excerpt=m.excerpt or m.title,
        )
        for m in ctx.kb_matches
    ]
    items += [
        RetrievedItem(
            source="similar_recent_tickets",
            item_id=t.ticket_id,
            score=t.score,
            excerpt=t.summary,
        )
        for t in ctx.similar_recent
    ]
    items += [
        RetrievedItem(
            source="requester_history",
            item_id=t.ticket_id,
            score=t.score,
            excerpt=t.summary,
        )
        for t in ctx.requester_history
    ]
    if ctx.templated_fix is not None:
        items.append(
            RetrievedItem(
                source="templated_fixes",
                item_id=ctx.templated_fix.template_id,
                score=ctx.templated_fix.score,
                excerpt=ctx.templated_fix.body[:500],
            )
        )
    return items


def decide(ctx: DecisionContext, policy: DecisionPolicy = DEFAULT_POLICY) -> DecisionOutcome:
    """Evaluate every factor and select one action.

    The returned outcome carries the complete reasoning surface, so the
    traceability store can persist it without the caller assembling anything.
    """
    results = evaluate_factors(ctx, policy)
    action, deciding = select_action(results)

    confidence = deciding.confidence if deciding is not None else policy.default_route_confidence

    return DecisionOutcome(
        ticket_id=ctx.ticket_id,
        action=action,
        confidence=confidence,
        rationale=build_rationale(action, deciding, results, ctx),
        factor_results=results,
        retrieved_context=collect_retrieved_context(ctx),
        # No model call is made here. Cost attribution for the extraction and
        # classification nodes is recorded by those nodes.
        model_tier=ModelTier.NONE,
        fallback_used=ctx.degraded,
    )
