"""Tiered model routing, the largest single cost lever in the pipeline.

The rule is simple and deliberately conservative: everything starts on the
cheap tier, and the premium tier is reached only when the cheap tier says it
struggled, or when the stakes are high enough that being wrong is expensive.

Routing decisions are recorded per call, so the cost comparison against a
premium-everywhere baseline is a measurement rather than an assertion.
"""

from __future__ import annotations

from dataclasses import dataclass

from ticket_agent.config import Settings, get_settings
from ticket_agent.domain.enums import ModelTier, Urgency

#: Urgencies where a wrong extraction is expensive enough to justify the
#: premium tier immediately, without waiting for the cheap tier to fail.
HIGH_STAKES_URGENCY: frozenset[Urgency] = frozenset({Urgency.BLOCKING})


@dataclass(frozen=True)
class RoutingDecision:
    model: str
    tier: ModelTier
    reason: str


class ModelRouter:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def initial(self) -> RoutingDecision:
        """Every ticket starts cheap. No exceptions on the first attempt.

        Even a blocking ticket is read by the cheap tier first, because urgency
        is a field the extraction has not produced yet. Escalation happens
        after, once there is something to judge.
        """
        return RoutingDecision(
            model=self._settings.model_cheap,
            tier=ModelTier.CHEAP,
            reason="first attempt, cheap tier by default",
        )

    def escalation(
        self,
        *,
        parse_failed: bool = False,
        model_flagged_ambiguous: bool = False,
        urgency: Urgency | None = None,
    ) -> RoutingDecision | None:
        """Whether to re-run on the premium tier, and why.

        Returns None when the cheap result stands, which is the common case and
        the reason the pipeline is cheap on average.
        """
        if parse_failed:
            reason = "cheap tier returned an unusable or schema-invalid response"
        elif model_flagged_ambiguous:
            reason = "cheap tier flagged the ticket as ambiguous"
        elif urgency is not None and urgency in HIGH_STAKES_URGENCY:
            reason = f"urgency {urgency.value} is high stakes, confirming on the premium tier"
        else:
            return None

        return RoutingDecision(
            model=self._settings.model_premium, tier=ModelTier.PREMIUM, reason=reason
        )

    def baseline(self) -> RoutingDecision:
        """Premium for everything.

        Used only by the evaluation harness to produce the cost baseline the
        optimized pipeline is compared against. Never used in normal operation.
        """
        return RoutingDecision(
            model=self._settings.model_premium,
            tier=ModelTier.PREMIUM,
            reason="baseline run, premium tier for every call",
        )
