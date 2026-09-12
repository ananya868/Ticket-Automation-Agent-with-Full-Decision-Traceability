"""Per-factor tests.

Each factor is tested for the boundary in both directions, because a threshold
that fires one ticket early or late is the difference between an auto-closed
ticket and an escalation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ticket_agent.decision import factors
from ticket_agent.decision.context import (
    DecisionContext,
    KBMatch,
    SimilarTicket,
    TemplatedFix,
    VolumeStats,
)
from ticket_agent.decision.policy import DEFAULT_POLICY
from ticket_agent.domain.enums import IssueCategory, Urgency

NOW = datetime(2026, 9, 5, 12, 0, tzinfo=UTC)
P = DEFAULT_POLICY


def ctx(extracted, **kwargs) -> DecisionContext:
    return DecisionContext(
        ticket_id=kwargs.pop("ticket_id", "TCK-1"),
        extracted=extracted,
        now=kwargs.pop("now", NOW),
        **kwargs,
    )


def similar(ticket_id, requester_id, *, score=0.9, minutes_ago=10) -> SimilarTicket:
    return SimilarTicket(
        ticket_id=ticket_id,
        requester_id=requester_id,
        category=IssueCategory.NETWORK_CONNECTIVITY,
        created_at=NOW - timedelta(minutes=minutes_ago),
        score=score,
        summary="VPN drops",
    )


class TestKnownTemplatedIssue:
    def test_fires_for_approved_category_above_threshold(self, extracted):
        password = extracted.model_copy(update={"category": IssueCategory.PASSWORD_ACCOUNT})
        fix = TemplatedFix(template_id="TPL-1", category=IssueCategory.PASSWORD_ACCOUNT, score=0.91)
        result = factors.check_known_templated_issue(ctx(password, templated_fix=fix), P)
        assert result.triggered is True

    def test_refuses_unapproved_category_even_on_a_perfect_match(self, extracted):
        """A confident template must not auto-close a category nobody approved."""
        fix = TemplatedFix(template_id="TPL-9", category=IssueCategory.HARDWARE_FAULT, score=1.0)
        hardware = extracted.model_copy(update={"category": IssueCategory.HARDWARE_FAULT})
        result = factors.check_known_templated_issue(ctx(hardware, templated_fix=fix), P)
        assert result.triggered is False
        assert "not approved" in result.evidence

    @pytest.mark.parametrize(
        ("delta", "expected"),
        # Relative to the calibrated threshold, so recalibrating the policy
        # cannot silently invalidate this test. The boundary is inclusive.
        [(-0.01, False), (0.0, True), (0.01, True)],
    )
    def test_threshold_boundary(self, extracted, delta, expected):
        password = extracted.model_copy(update={"category": IssueCategory.PASSWORD_ACCOUNT})
        fix = TemplatedFix(
            template_id="TPL-1",
            category=IssueCategory.PASSWORD_ACCOUNT,
            score=P.auto_resolve_threshold + delta,
        )
        result = factors.check_known_templated_issue(ctx(password, templated_fix=fix), P)
        assert result.triggered is expected

    def test_no_fix_available_does_not_fire(self, extracted):
        result = factors.check_known_templated_issue(ctx(extracted), P)
        assert result.triggered is False
        assert "No templated fix" in result.evidence

    def test_degraded_lookup_is_reported_not_denied(self, extracted):
        result = factors.check_known_templated_issue(ctx(extracted, degraded=True), P)
        assert result.triggered is False
        assert result.evidence.startswith("Not evaluated")


class TestSeverityThreshold:
    @pytest.mark.parametrize(
        ("urgency", "expected"),
        [
            (Urgency.LOW, False),
            (Urgency.NORMAL, False),
            (Urgency.HIGH, False),
            (Urgency.BLOCKING, True),
        ],
    )
    def test_only_blocking_forces_escalation(self, extracted, urgency, expected):
        result = factors.check_severity_threshold(
            ctx(extracted.model_copy(update={"urgency": urgency})), P
        )
        assert result.triggered is expected

    def test_evidence_names_the_actual_urgency(self, extracted):
        result = factors.check_severity_threshold(
            ctx(extracted.model_copy(update={"urgency": Urgency.LOW})), P
        )
        assert "low" in result.evidence and "below" in result.evidence


class TestMissingRequiredInfo:
    def test_fires_when_neither_system_nor_error_present(self, extracted):
        bare = extracted.model_copy(update={"affected_system": None, "error_code": None})
        assert factors.check_missing_required_info(ctx(bare), P).triggered is True

    def test_error_code_alone_is_enough(self, extracted):
        only_error = extracted.model_copy(update={"affected_system": None, "error_code": "ERR_401"})
        result = factors.check_missing_required_info(ctx(only_error), P)
        assert result.triggered is False
        assert "ERR_401" in result.evidence

    def test_system_alone_is_enough(self, extracted):
        assert factors.check_missing_required_info(ctx(extracted), P).triggered is False


class TestRecentPatternMatch:
    def test_fires_on_three_distinct_requesters(self, extracted):
        others = [similar("T-1", "req_a"), similar("T-2", "req_b")]
        result = factors.check_recent_pattern_match(ctx(extracted, similar_recent=others), P)
        # Two others plus this requester makes three.
        assert result.triggered is True

    def test_one_person_filing_repeatedly_is_not_an_incident(self, extracted):
        """The distinct-requester rule is what separates an outage from a repeat."""
        same = [similar(f"T-{i}", "req_a") for i in range(6)]
        result = factors.check_recent_pattern_match(ctx(extracted, similar_recent=same), P)
        assert result.triggered is False

    def test_matches_outside_the_window_are_ignored(self, extracted):
        stale = [
            similar("T-1", "req_a", minutes_ago=90),
            similar("T-2", "req_b", minutes_ago=120),
        ]
        result = factors.check_recent_pattern_match(ctx(extracted, similar_recent=stale), P)
        assert result.triggered is False

    def test_weak_similarity_is_ignored(self, extracted):
        weak = [similar("T-1", "req_a", score=0.5), similar("T-2", "req_b", score=0.6)]
        result = factors.check_recent_pattern_match(ctx(extracted, similar_recent=weak), P)
        assert result.triggered is False


class TestSlaRisk:
    @pytest.mark.parametrize(
        ("hours_old", "expected"),
        # Password reset target is 2h, flag at 75%, so 1.5h.
        [(1.0, False), (1.49, False), (1.5, True), (3.0, True)],
    )
    def test_threshold_boundary(self, extracted, hours_old, expected):
        password = extracted.model_copy(
            update={
                "category": IssueCategory.PASSWORD_ACCOUNT,
                "created_at": NOW - timedelta(hours=hours_old),
            }
        )
        assert factors.check_sla_risk(ctx(password), P).triggered is expected

    def test_categories_have_different_targets(self, extracted):
        """6 hours is critical for a password reset and fine for a hardware fault."""
        created = NOW - timedelta(hours=6)
        password = extracted.model_copy(
            update={
                "category": IssueCategory.PASSWORD_ACCOUNT,
                "created_at": created,
            }
        )
        hardware = extracted.model_copy(
            update={"category": IssueCategory.HARDWARE_FAULT, "created_at": created}
        )
        assert factors.check_sla_risk(ctx(password), P).triggered is True
        assert factors.check_sla_risk(ctx(hardware), P).triggered is False

    def test_breached_ticket_reports_the_overrun(self, extracted):
        password = extracted.model_copy(
            update={
                "category": IssueCategory.PASSWORD_ACCOUNT,
                "created_at": NOW - timedelta(hours=5),
            }
        )
        result = factors.check_sla_risk(ctx(password), P)
        assert result.triggered is True
        assert "already breached" in result.evidence

    def test_confidence_is_capped_at_one(self, extracted):
        ancient = extracted.model_copy(update={"created_at": NOW - timedelta(days=30)})
        assert factors.check_sla_risk(ctx(ancient), P).confidence == 1.0


class TestKbSimilarity:
    @pytest.mark.parametrize(("delta", "expected"), [(-0.01, False), (0.0, True), (0.2, True)])
    def test_threshold_boundary(self, extracted, delta, expected):
        match = KBMatch(article_id="KB-1", score=P.kb_deflection_threshold + delta, title="VPN")
        result = factors.check_kb_similarity(ctx(extracted, kb_matches=[match]), P)
        assert result.triggered is expected

    def test_uses_the_best_match_not_the_first(self, extracted):
        matches = [
            KBMatch(article_id="KB-low", score=0.30),
            KBMatch(article_id="KB-high", score=0.95),
        ]
        result = factors.check_kb_similarity(ctx(extracted, kb_matches=matches), P)
        assert result.triggered is True
        assert "KB-high" in result.evidence

    def test_no_matches_does_not_fire(self, extracted):
        assert factors.check_kb_similarity(ctx(extracted), P).triggered is False

    def test_degraded_search_is_reported_not_denied(self, extracted):
        result = factors.check_kb_similarity(ctx(extracted, degraded=True), P)
        assert result.evidence.startswith("Not evaluated")
        assert result.confidence == 0.0


class TestRequesterDuplicate:
    def test_fires_on_same_requester_recent_and_similar(self, extracted):
        history = [
            SimilarTicket(
                ticket_id="T-OLD",
                requester_id=extracted.requester_id,
                category=IssueCategory.NETWORK_CONNECTIVITY,
                created_at=NOW - timedelta(days=2),
                score=0.92,
            )
        ]
        result = factors.check_requester_duplicate(ctx(extracted, requester_history=history), P)
        assert result.triggered is True
        assert "T-OLD" in result.evidence

    def test_a_different_requester_is_not_a_duplicate(self, extracted):
        history = [
            SimilarTicket(
                ticket_id="T-OTHER",
                requester_id="req_someone_else",
                category=IssueCategory.NETWORK_CONNECTIVITY,
                created_at=NOW - timedelta(days=1),
                score=0.99,
            )
        ]
        result = factors.check_requester_duplicate(ctx(extracted, requester_history=history), P)
        assert result.triggered is False

    def test_outside_the_window_is_not_a_duplicate(self, extracted):
        history = [
            SimilarTicket(
                ticket_id="T-ANCIENT",
                requester_id=extracted.requester_id,
                category=IssueCategory.NETWORK_CONNECTIVITY,
                created_at=NOW - timedelta(days=30),
                score=0.99,
            )
        ]
        result = factors.check_requester_duplicate(ctx(extracted, requester_history=history), P)
        assert result.triggered is False

    def test_the_ticket_does_not_duplicate_itself(self, extracted):
        """Retrieval can return the ticket under evaluation. It must be excluded."""
        history = [
            SimilarTicket(
                ticket_id="TCK-1",
                requester_id=extracted.requester_id,
                category=IssueCategory.NETWORK_CONNECTIVITY,
                created_at=NOW,
                score=1.0,
            )
        ]
        result = factors.check_requester_duplicate(
            ctx(extracted, ticket_id="TCK-1", requester_history=history), P
        )
        assert result.triggered is False


class TestCategoryVolumeSpike:
    def test_fires_above_multiplier_and_count_floor(self, extracted):
        volume = VolumeStats(
            category=IssueCategory.NETWORK_CONNECTIVITY,
            recent_count=12,
            baseline_count=4.0,
        )
        result = factors.check_category_volume_spike(ctx(extracted, volume=volume), P)
        assert result.triggered is True

    def test_small_absolute_numbers_do_not_spike(self, extracted):
        """1 to 3 tickets is a 3x ratio but not an outage."""
        volume = VolumeStats(
            category=IssueCategory.NETWORK_CONNECTIVITY,
            recent_count=3,
            baseline_count=1.0,
        )
        result = factors.check_category_volume_spike(ctx(extracted, volume=volume), P)
        assert result.triggered is False

    def test_zero_baseline_with_traffic_is_an_unbounded_spike(self, extracted):
        volume = VolumeStats(
            category=IssueCategory.NETWORK_CONNECTIVITY,
            recent_count=9,
            baseline_count=0.0,
        )
        result = factors.check_category_volume_spike(ctx(extracted, volume=volume), P)
        assert result.triggered is True
        assert "no baseline" in result.evidence

    def test_zero_baseline_and_zero_traffic_is_quiet(self, extracted):
        volume = VolumeStats(
            category=IssueCategory.NETWORK_CONNECTIVITY,
            recent_count=0,
            baseline_count=0.0,
        )
        result = factors.check_category_volume_spike(ctx(extracted, volume=volume), P)
        assert result.triggered is False

    def test_missing_stats_do_not_fire(self, extracted):
        assert factors.check_category_volume_spike(ctx(extracted), P).triggered is False
