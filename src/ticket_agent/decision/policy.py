"""Thresholds and reference tables the decision layer checks against.

Everything tunable lives here rather than being scattered as literals through
the factor code. Two reasons: an auditor can read the policy that was in force
without reading the implementation, and the evaluation harness can sweep
thresholds without touching logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from ticket_agent.domain.enums import IssueCategory, Urgency

# Category to target resolution time. These are the SLA commitments the desk
# is measured against, not guesses about how long work takes.
SLA_TARGETS: dict[IssueCategory, timedelta] = {
    IssueCategory.PASSWORD_ACCOUNT: timedelta(hours=2),
    IssueCategory.NETWORK_CONNECTIVITY: timedelta(hours=4),
    IssueCategory.ACCESS_REQUEST: timedelta(hours=8),
    IssueCategory.SOFTWARE_BUG: timedelta(hours=24),
    IssueCategory.HARDWARE_FAULT: timedelta(hours=24),
    # Uncategorized work gets the most generous target, because nobody has
    # committed to a number for something the taxonomy does not cover.
    IssueCategory.OTHER: timedelta(hours=24),
}

# Categories with a standard fix the agent is allowed to apply unattended.
# Deliberately narrow. Adding a category here expands what the agent closes
# without a human, so it is a policy decision, not a tuning decision.
AUTO_RESOLVABLE_CATEGORIES: frozenset[IssueCategory] = frozenset({IssueCategory.PASSWORD_ACCOUNT})


@dataclass(frozen=True)
class DecisionPolicy:
    """Thresholds governing when each factor fires."""

    # Factor 2. At or above this urgency, escalate regardless of category.
    severity_escalation_min: Urgency = Urgency.BLOCKING

    # Factor 5. Flag before the breach, not at it. At 0.75 a 2 hour password
    # reset is flagged with 30 minutes left to act.
    sla_risk_fraction: float = 0.75

    # Factor 6. Deflection replies to the requester without human review, so
    # the bar is high. Below this the article is a routing hint, not an answer.
    kb_deflection_threshold: float = 0.85

    # Factor 1. Auto-resolve closes the ticket outright, so it needs both a
    # whitelisted category and a confident templated match.
    auto_resolve_threshold: float = 0.80

    # Factor 7. Same requester, same symptoms, inside this window.
    duplicate_similarity_threshold: float = 0.80
    duplicate_window: timedelta = timedelta(days=7)

    # Factor 4. Several requesters hitting the same thing at once is an
    # incident, not a queue of unrelated tickets.
    incident_min_distinct_requesters: int = 3
    incident_window: timedelta = timedelta(hours=1)
    incident_similarity_threshold: float = 0.75

    # Factor 8. Rolling-baseline comparison feeding incident detection and
    # the trend dashboard.
    volume_spike_multiplier: float = 2.0
    volume_spike_min_count: int = 5

    # Confidence attached to the residual path, where no factor fired and the
    # ticket is simply routed to a human. It is deliberately moderate: nothing
    # positively justified this action, it is what remains after the others
    # declined.
    default_route_confidence: float = 0.60

    sla_targets: dict[IssueCategory, timedelta] = field(default_factory=lambda: dict(SLA_TARGETS))
    auto_resolvable: frozenset[IssueCategory] = AUTO_RESOLVABLE_CATEGORIES

    def sla_target_for(self, category: IssueCategory) -> timedelta:
        return self.sla_targets.get(category, SLA_TARGETS[IssueCategory.OTHER])


DEFAULT_POLICY = DecisionPolicy()
