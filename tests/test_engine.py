"""Engine tests: precedence, completeness, and the audit surface.

The precedence tests matter most. They pin down what happens when several
factors fire at once, which is the case a reviewer will actually ask about.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ticket_agent.decision.context import (
    DecisionContext,
    KBMatch,
    SimilarTicket,
    TemplatedFix,
    VolumeStats,
)
from ticket_agent.decision.engine import PRECEDENCE, decide, evaluate_factors, select_action
from ticket_agent.decision.policy import DEFAULT_POLICY
from ticket_agent.domain.enums import (
    AgentAction,
    DecisionFactor,
    IssueCategory,
    Urgency,
)

NOW = datetime(2026, 9, 5, 12, 0, tzinfo=UTC)
P = DEFAULT_POLICY


def build_ctx(extracted, **kwargs) -> DecisionContext:
    return DecisionContext(
        ticket_id=kwargs.pop("ticket_id", "TCK-1"),
        extracted=extracted,
        now=kwargs.pop("now", NOW),
        **kwargs,
    )


def quiet(extracted):
    """A freshly filed ticket, so the SLA clock has not started to bite.

    The shared fixture ticket is 3.5 hours old against a 4 hour target, which
    legitimately trips the SLA factor. Tests about the residual path need a
    ticket where genuinely nothing fires.
    """
    return extracted.model_copy(update={"created_at": NOW - timedelta(minutes=5)})


def strong_kb() -> list[KBMatch]:
    return [KBMatch(article_id="KB-1", score=0.95, title="Reset your password")]


def approved_fix() -> TemplatedFix:
    return TemplatedFix(template_id="TPL-1", category=IssueCategory.PASSWORD_ACCOUNT, score=0.95)


def outage(n: int = 2) -> list[SimilarTicket]:
    return [
        SimilarTicket(
            ticket_id=f"T-{i}",
            requester_id=f"req_{i}",
            category=IssueCategory.NETWORK_CONNECTIVITY,
            created_at=NOW - timedelta(minutes=5),
            score=0.9,
            summary="VPN down",
        )
        for i in range(n)
    ]


class TestCompleteness:
    def test_every_decision_evaluates_all_eight_factors(self, extracted):
        outcome = decide(build_ctx(extracted))
        assert len(outcome.factor_results) == 8
        assert {r.factor for r in outcome.factor_results} == set(DecisionFactor)

    def test_outcome_is_always_recordable(self, extracted):
        """The store refuses incomplete decisions, so the engine must never make one."""
        assert decide(build_ctx(extracted)).factors_are_complete() is True

    def test_empty_context_still_produces_a_decision(self, extracted):
        """No retrieval, no history, no stats. It must still decide something."""
        outcome = decide(build_ctx(extracted))
        assert outcome.action in set(AgentAction)


class TestPrecedence:
    def test_severity_beats_everything(self, extracted):
        """A blocking ticket escalates even when it is auto-resolvable."""
        blocking = extracted.model_copy(
            update={
                "urgency": Urgency.BLOCKING,
                "category": IssueCategory.PASSWORD_ACCOUNT,
            }
        )
        outcome = decide(
            build_ctx(
                blocking,
                templated_fix=approved_fix(),
                kb_matches=strong_kb(),
                similar_recent=outage(),
            )
        )
        assert outcome.action is AgentAction.PRIORITY_ESCALATION

    def test_incident_beats_duplicate_and_auto_resolve(self, extracted):
        """An outage affecting several people outranks per-ticket handling."""
        password = extracted.model_copy(update={"category": IssueCategory.PASSWORD_ACCOUNT})
        outcome = decide(
            build_ctx(
                password,
                similar_recent=outage(),
                templated_fix=approved_fix(),
                requester_history=[
                    SimilarTicket(
                        ticket_id="T-OLD",
                        requester_id=password.requester_id,
                        category=IssueCategory.PASSWORD_ACCOUNT,
                        created_at=NOW - timedelta(days=1),
                        score=0.95,
                    )
                ],
            )
        )
        assert outcome.action is AgentAction.FLAG_POTENTIAL_INCIDENT

    def test_missing_info_beats_auto_resolve(self, extracted):
        """Never close a ticket from a template when the ticket says nothing concrete."""
        vague = extracted.model_copy(
            update={
                "category": IssueCategory.PASSWORD_ACCOUNT,
                "affected_system": None,
                "error_code": None,
            }
        )
        outcome = decide(build_ctx(vague, templated_fix=approved_fix()))
        assert outcome.action is AgentAction.REQUEST_CLARIFICATION

    def test_auto_resolve_beats_deflection(self, extracted):
        """Applying the fix outranks suggesting an article about it."""
        password = extracted.model_copy(update={"category": IssueCategory.PASSWORD_ACCOUNT})
        outcome = decide(build_ctx(password, templated_fix=approved_fix(), kb_matches=strong_kb()))
        assert outcome.action is AgentAction.AUTO_RESOLVE

    def test_deflection_when_no_template_applies(self, extracted):
        outcome = decide(build_ctx(extracted, kb_matches=strong_kb()))
        assert outcome.action is AgentAction.SELF_SERVICE_DEFLECTION

    def test_sla_flagging_is_the_last_resort_before_routing(self, extracted):
        aging = extracted.model_copy(
            update={
                "category": IssueCategory.PASSWORD_ACCOUNT,
                "created_at": NOW - timedelta(hours=1.9),
            }
        )
        outcome = decide(build_ctx(aging))
        assert outcome.action is AgentAction.SLA_RISK_FLAGGING

    def test_routes_to_a_human_when_nothing_fires(self, extracted):
        outcome = decide(build_ctx(quiet(extracted)))
        assert outcome.action is AgentAction.ROUTE_WITH_CONTEXT
        assert outcome.confidence == pytest.approx(P.default_route_confidence)

    def test_trend_reporting_is_never_a_per_ticket_outcome(self, extracted):
        """It is a dashboard aggregate, not something one ticket can select."""
        assert AgentAction.TREND_REPORTING not in {a for _, a in PRECEDENCE}

    def test_precedence_covers_every_factor(self):
        assert {f for f, _ in PRECEDENCE} == set(DecisionFactor)


class TestRationale:
    def test_names_the_deciding_factor_and_its_evidence(self, extracted):
        blocking = extracted.model_copy(update={"urgency": Urgency.BLOCKING})
        outcome = decide(build_ctx(blocking))
        assert "priority_escalation" in outcome.rationale
        assert "severity_threshold" in outcome.rationale
        assert "blocking" in outcome.rationale

    def test_reports_outranked_factors(self, extracted):
        blocking = extracted.model_copy(
            update={
                "urgency": Urgency.BLOCKING,
                "category": IssueCategory.PASSWORD_ACCOUNT,
            }
        )
        outcome = decide(build_ctx(blocking, templated_fix=approved_fix()))
        assert "outranked by precedence" in outcome.rationale
        assert "known_templated_issue" in outcome.rationale

    def test_explains_the_residual_path(self, extracted):
        outcome = decide(build_ctx(quiet(extracted)))
        assert "no decision factor fired" in outcome.rationale

    def test_flags_degraded_evaluation(self, extracted):
        outcome = decide(build_ctx(extracted, degraded=True))
        assert "retrieval was degraded" in outcome.rationale.lower()
        assert outcome.fallback_used is True


class TestAuditSurface:
    def test_retrieved_context_captures_every_source(self, extracted):
        outcome = decide(
            build_ctx(
                extracted,
                kb_matches=strong_kb(),
                similar_recent=outage(1),
                requester_history=[
                    SimilarTicket(
                        ticket_id="T-HIST",
                        requester_id=extracted.requester_id,
                        category=IssueCategory.NETWORK_CONNECTIVITY,
                        created_at=NOW - timedelta(days=1),
                        score=0.5,
                    )
                ],
                templated_fix=approved_fix(),
            )
        )
        sources = {item.source for item in outcome.retrieved_context}
        assert sources == {
            "kb_articles",
            "similar_recent_tickets",
            "requester_history",
            "templated_fixes",
        }

    def test_scores_are_preserved_for_replay(self, extracted):
        outcome = decide(build_ctx(extracted, kb_matches=strong_kb()))
        kb = [i for i in outcome.retrieved_context if i.source == "kb_articles"]
        assert kb[0].score == pytest.approx(0.95)

    def test_non_triggered_factors_carry_evidence_too(self, extracted):
        outcome = decide(build_ctx(extracted))
        not_fired = [r for r in outcome.factor_results if not r.triggered]
        assert not_fired
        assert all(r.evidence for r in not_fired)


class TestDeterminism:
    def test_same_context_yields_the_same_decision(self, extracted):
        """Replayability is the whole basis of the audit claim."""
        ctx = build_ctx(extracted, kb_matches=strong_kb())
        first, second = decide(ctx), decide(ctx)
        assert first.action is second.action
        assert first.rationale == second.rationale
        assert first.confidence == second.confidence

    def test_clock_is_injected_not_read_from_the_wall(self, extracted):
        """The same ticket decided at two times can legitimately differ."""
        password = extracted.model_copy(
            update={
                "category": IssueCategory.PASSWORD_ACCOUNT,
                "created_at": NOW,
            }
        )
        fresh = decide(build_ctx(password, now=NOW + timedelta(minutes=1)))
        aged = decide(build_ctx(password, now=NOW + timedelta(hours=1.9)))
        assert fresh.action is AgentAction.ROUTE_WITH_CONTEXT
        assert aged.action is AgentAction.SLA_RISK_FLAGGING


class TestSelectAction:
    def test_returns_the_deciding_factor(self, extracted):
        blocking = extracted.model_copy(update={"urgency": Urgency.BLOCKING})
        results = evaluate_factors(build_ctx(blocking), P)
        action, deciding = select_action(results)
        assert action is AgentAction.PRIORITY_ESCALATION
        assert deciding is not None
        assert deciding.factor is DecisionFactor.SEVERITY_THRESHOLD

    def test_returns_none_for_the_residual_path(self, extracted):
        action, deciding = select_action(evaluate_factors(build_ctx(quiet(extracted)), P))
        assert action is AgentAction.ROUTE_WITH_CONTEXT
        assert deciding is None


class TestVolumeSpikeRoutesToIncident:
    def test_spike_alone_raises_an_incident(self, extracted):
        volume = VolumeStats(
            category=IssueCategory.NETWORK_CONNECTIVITY,
            recent_count=20,
            baseline_count=4.0,
        )
        outcome = decide(build_ctx(extracted, volume=volume))
        assert outcome.action is AgentAction.FLAG_POTENTIAL_INCIDENT
