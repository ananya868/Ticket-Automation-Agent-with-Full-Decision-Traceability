"""The 8 decision factors.

Each evaluator is a pure function of the context and the policy, and each
always returns a `FactorResult`, including when it does not fire. Recording the
negative results is the point: an auditor asking why a ticket was not escalated
needs to see that severity was checked, what it was, and why it fell short.

Where a factor depends on retrieved evidence and the context is degraded, the
factor reports that explicitly instead of returning a confident False. Absent
evidence is not evidence of absence.
"""

from __future__ import annotations

from ticket_agent.decision.context import DecisionContext
from ticket_agent.decision.policy import DecisionPolicy
from ticket_agent.domain.decision import FactorResult
from ticket_agent.domain.enums import URGENCY_RANK, DecisionFactor


def _degraded_result(factor: DecisionFactor, detail: str) -> FactorResult:
    """A factor that could not be evaluated because evidence was unavailable."""
    return FactorResult(
        factor=factor,
        triggered=False,
        confidence=0.0,
        evidence=f"Not evaluated, {detail}. Retrieval was degraded for this ticket.",
    )


def check_known_templated_issue(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 1. Is there a standard fix this agent may apply unattended?"""
    factor = DecisionFactor.KNOWN_TEMPLATED_ISSUE
    fix = ctx.templated_fix
    category = ctx.extracted.category

    if fix is None:
        if ctx.degraded:
            return _degraded_result(factor, "no templated fix lookup available")
        return FactorResult(
            factor=factor,
            triggered=False,
            confidence=0.9,
            evidence=f"No templated fix matched category {category.value}.",
        )

    allowed = category in policy.auto_resolvable
    confident = fix.score >= policy.auto_resolve_threshold

    if not allowed:
        return FactorResult(
            factor=factor,
            triggered=False,
            confidence=0.95,
            evidence=(
                f"Template {fix.template_id} matched at {fix.score:.2f}, but "
                f"category {category.value} is not approved for unattended "
                f"auto-resolution."
            ),
        )
    if not confident:
        return FactorResult(
            factor=factor,
            triggered=False,
            confidence=fix.score,
            evidence=(
                f"Template {fix.template_id} matched at {fix.score:.2f}, below "
                f"the {policy.auto_resolve_threshold:.2f} auto-resolve threshold."
            ),
        )
    return FactorResult(
        factor=factor,
        triggered=True,
        confidence=fix.score,
        evidence=(
            f"Template {fix.template_id} matched category {category.value} at "
            f"{fix.score:.2f}, at or above the "
            f"{policy.auto_resolve_threshold:.2f} threshold."
        ),
    )


def check_severity_threshold(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 2. Severity above the bar forces escalation regardless of category."""
    factor = DecisionFactor.SEVERITY_THRESHOLD
    urgency = ctx.extracted.urgency
    minimum = policy.severity_escalation_min
    triggered = URGENCY_RANK[urgency] >= URGENCY_RANK[minimum]
    return FactorResult(
        factor=factor,
        triggered=triggered,
        # Severity is read off a validated enum, not inferred here, so this
        # check is certain either way.
        confidence=1.0,
        evidence=(
            f"Urgency is {urgency.value}, "
            f"{'at or above' if triggered else 'below'} the "
            f"{minimum.value} escalation threshold."
        ),
    )


def check_missing_required_info(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 3. Without a named system or an error code, ask rather than guess."""
    factor = DecisionFactor.MISSING_REQUIRED_INFO
    extracted = ctx.extracted
    missing = not extracted.has_enough_info
    if missing:
        evidence = (
            "Neither an affected system nor an error code was extracted, so "
            "there is nothing concrete to act on."
        )
    else:
        present = []
        if extracted.affected_system:
            present.append(f"affected system {extracted.affected_system!r}")
        if extracted.error_code:
            present.append(f"error code {extracted.error_code!r}")
        evidence = "Ticket names " + " and ".join(present) + "."
    return FactorResult(factor=factor, triggered=missing, confidence=1.0, evidence=evidence)


def check_recent_pattern_match(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 4. Several requesters hitting the same thing at once is an incident.

    Distinct requesters is the test, not ticket count. One person filing five
    tickets about their own laptop is a duplicate, not an outage.
    """
    factor = DecisionFactor.RECENT_PATTERN_MATCH
    if ctx.degraded and not ctx.similar_recent:
        return _degraded_result(factor, "no similar-ticket search available")

    cutoff = ctx.now - policy.incident_window
    matches = [
        t
        for t in ctx.similar_recent
        if t.created_at >= cutoff and t.score >= policy.incident_similarity_threshold
    ]
    requesters = {t.requester_id for t in matches}
    requesters.add(ctx.extracted.requester_id)
    needed = policy.incident_min_distinct_requesters
    triggered = len(requesters) >= needed

    return FactorResult(
        factor=factor,
        triggered=triggered,
        confidence=min(1.0, len(requesters) / needed) if needed else 0.0,
        evidence=(
            f"{len(requesters)} distinct requester(s) filed a similar ticket "
            f"within {_hours(policy.incident_window)}, against a threshold of "
            f"{needed}."
        ),
    )


def check_sla_risk(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 5. Flag before the target is breached, not after."""
    factor = DecisionFactor.SLA_RISK
    target = policy.sla_target_for(ctx.extracted.category)
    age = ctx.now - ctx.extracted.created_at
    elapsed = age / target if target else 0.0
    triggered = elapsed >= policy.sla_risk_fraction

    remaining = target - age
    if remaining.total_seconds() >= 0:
        remaining_text = f"{_hours(remaining)} remaining"
    else:
        remaining_text = f"already breached by {_hours(-remaining)}"

    return FactorResult(
        factor=factor,
        triggered=triggered,
        confidence=min(1.0, max(0.0, elapsed)),
        evidence=(
            f"Age {_hours(age)} against a {_hours(target)} target for "
            f"{ctx.extracted.category.value} ({elapsed:.0%} elapsed, "
            f"{remaining_text}). Flag at {policy.sla_risk_fraction:.0%}."
        ),
    )


def check_kb_similarity(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 6. A close enough article can resolve this without a ticket."""
    factor = DecisionFactor.KB_SIMILARITY
    if not ctx.kb_matches:
        if ctx.degraded:
            return _degraded_result(factor, "knowledge-base search unavailable")
        return FactorResult(
            factor=factor,
            triggered=False,
            confidence=0.9,
            evidence="No knowledge-base article matched this ticket.",
        )

    best = max(ctx.kb_matches, key=lambda m: m.score)
    triggered = best.score >= policy.kb_deflection_threshold
    return FactorResult(
        factor=factor,
        triggered=triggered,
        confidence=best.score,
        evidence=(
            f"Best article {best.article_id} scored {best.score:.2f}, "
            f"{'at or above' if triggered else 'below'} the "
            f"{policy.kb_deflection_threshold:.2f} deflection threshold "
            f"({len(ctx.kb_matches)} candidate(s) considered)."
        ),
    )


def check_requester_duplicate(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 7. Same person, same symptoms, recently. Link rather than restart."""
    factor = DecisionFactor.REQUESTER_DUPLICATE
    if ctx.degraded and not ctx.requester_history:
        return _degraded_result(factor, "requester history unavailable")

    cutoff = ctx.now - policy.duplicate_window
    requester_id = ctx.extracted.requester_id
    matches = [
        t
        for t in ctx.requester_history
        if t.requester_id == requester_id
        and t.ticket_id != ctx.ticket_id
        and t.created_at >= cutoff
        and t.score >= policy.duplicate_similarity_threshold
    ]
    triggered = bool(matches)
    best = max((t.score for t in matches), default=0.0)

    if triggered:
        ids = ", ".join(t.ticket_id for t in matches[:3])
        evidence = (
            f"{len(matches)} prior ticket(s) from the same requester within "
            f"{policy.duplicate_window.days} days above "
            f"{policy.duplicate_similarity_threshold:.2f} similarity: {ids}."
        )
    else:
        evidence = (
            f"No prior ticket from this requester within "
            f"{policy.duplicate_window.days} days exceeded "
            f"{policy.duplicate_similarity_threshold:.2f} similarity "
            f"({len(ctx.requester_history)} candidate(s) considered)."
        )

    return FactorResult(
        factor=factor,
        triggered=triggered,
        confidence=best if triggered else 0.85,
        evidence=evidence,
    )


def check_category_volume_spike(ctx: DecisionContext, policy: DecisionPolicy) -> FactorResult:
    """Factor 8. Aggregate signal feeding incident detection and the dashboard."""
    factor = DecisionFactor.CATEGORY_VOLUME_SPIKE
    volume = ctx.volume
    if volume is None:
        if ctx.degraded:
            return _degraded_result(factor, "volume statistics unavailable")
        return FactorResult(
            factor=factor,
            triggered=False,
            confidence=0.5,
            evidence="No volume statistics were supplied for this category.",
        )

    ratio = volume.ratio
    # The count floor stops a jump from 1 ticket to 3 reading as a 3x outage.
    triggered = (
        ratio >= policy.volume_spike_multiplier
        and volume.recent_count >= policy.volume_spike_min_count
    )
    ratio_text = "unbounded (no baseline)" if ratio == float("inf") else f"{ratio:.1f}x"

    return FactorResult(
        factor=factor,
        triggered=triggered,
        confidence=min(1.0, ratio / policy.volume_spike_multiplier)
        if ratio != float("inf")
        else 1.0,
        evidence=(
            f"{volume.category.value} at {volume.recent_count} recent vs "
            f"{volume.baseline_count:.1f} baseline ({ratio_text}). Needs "
            f"{policy.volume_spike_multiplier:.1f}x and at least "
            f"{policy.volume_spike_min_count} tickets."
        ),
    )


def _hours(delta) -> str:
    """Render a timedelta compactly for audit evidence."""
    total = delta.total_seconds()
    if total < 60:
        return f"{int(total)}s"
    if total < 3600:
        return f"{total / 60:.0f}m"
    if total < 86400:
        return f"{total / 3600:.1f}h"
    return f"{total / 86400:.1f}d"


#: Evaluated in this order. The order does not affect the outcome, since every
#: factor is independent, but it fixes the order they appear in an audit record.
ALL_FACTORS = (
    check_known_templated_issue,
    check_severity_threshold,
    check_missing_required_info,
    check_recent_pattern_match,
    check_sla_risk,
    check_kb_similarity,
    check_requester_duplicate,
    check_category_volume_spike,
)
