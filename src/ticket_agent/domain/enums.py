"""Closed vocabularies for the pipeline.

These are deliberately enums, not free strings. The LLM nodes emit these values
through structured outputs, so an out-of-taxonomy classification fails schema
validation at the extraction boundary instead of silently reaching the decision
layer as a hallucinated label.
"""

from __future__ import annotations

from enum import StrEnum


class Language(StrEnum):
    """Ticket text language. The pipeline is bilingual by requirement."""

    DE = "de"
    EN = "en"


class SourceChannel(StrEnum):
    EMAIL = "email"
    WEB_FORM = "web_form"
    CHAT_WIDGET = "chat_widget"


class IssueCategory(StrEnum):
    ACCESS_REQUEST = "access_request"
    HARDWARE_FAULT = "hardware_fault"
    SOFTWARE_BUG = "software_bug"
    PASSWORD_ACCOUNT = "password_account"
    NETWORK_CONNECTIVITY = "network_connectivity"
    # Explicit escape hatch. A ticket the taxonomy does not cover must land here
    # and be routed to a human, never be forced into a wrong category.
    OTHER = "other"


class Urgency(StrEnum):
    """Ordered low to high. BLOCKING is the forced-escalation threshold."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    BLOCKING = "blocking"


#: StrEnum members are not ordered, so severity comparisons use this explicitly
#: rather than relying on declaration order.
URGENCY_RANK: dict[str, int] = {
    Urgency.LOW: 0,
    Urgency.NORMAL: 1,
    Urgency.HIGH: 2,
    Urgency.BLOCKING: 3,
}


class AgentAction(StrEnum):
    """The 9 locked actions. This set does not grow without a scope change."""

    AUTO_RESOLVE = "auto_resolve"
    ROUTE_WITH_CONTEXT = "route_with_context"
    PRIORITY_ESCALATION = "priority_escalation"
    REQUEST_CLARIFICATION = "request_clarification"
    FLAG_POTENTIAL_INCIDENT = "flag_potential_incident"
    SLA_RISK_FLAGGING = "sla_risk_flagging"
    SELF_SERVICE_DEFLECTION = "self_service_deflection"
    DUPLICATE_DETECTION = "duplicate_detection"
    TREND_REPORTING = "trend_reporting"


class DecisionFactor(StrEnum):
    """The 8 locked decision factors, evaluated on every ticket.

    Every factor is evaluated and recorded even when it does not fire, so an
    auditor can see what was considered and rejected, not only what triggered.
    """

    KNOWN_TEMPLATED_ISSUE = "known_templated_issue"
    SEVERITY_THRESHOLD = "severity_threshold"
    MISSING_REQUIRED_INFO = "missing_required_info"
    RECENT_PATTERN_MATCH = "recent_pattern_match"
    SLA_RISK = "sla_risk"
    KB_SIMILARITY = "kb_similarity"
    REQUESTER_DUPLICATE = "requester_duplicate"
    CATEGORY_VOLUME_SPIKE = "category_volume_spike"


class ModelTier(StrEnum):
    """Which tier served a call. Recorded per decision for cost attribution."""

    CHEAP = "cheap"
    PREMIUM = "premium"
    CACHED = "cached"
    NONE = "none"
