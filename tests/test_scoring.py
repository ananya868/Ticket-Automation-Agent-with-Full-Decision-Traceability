"""Scoring rule tests.

Every accuracy number comes out of these comparisons, so they are tested for
the cases where a sloppy rule would silently mark a wrong answer right.
"""

from __future__ import annotations

from ticket_agent.domain.enums import AgentAction, IssueCategory, Language, Urgency
from ticket_agent.evaluation.golden import ExpectedOutcome
from ticket_agent.evaluation.scoring import (
    ActionConfusion,
    Tally,
    error_code_matches,
    score_extraction,
    system_matches,
)


def expected(**overrides) -> ExpectedOutcome:
    base = {
        "category": IssueCategory.NETWORK_CONNECTIVITY,
        "affected_system_any": ["vpn"],
        "urgency": Urgency.NORMAL,
        "language": Language.EN,
        "error_code": None,
        "has_first_occurrence": False,
        "ambiguous": False,
        "action": AgentAction.ROUTE_WITH_CONTEXT,
    }
    base.update(overrides)
    return ExpectedOutcome(**base)


class TestSystemMatching:
    def test_null_expected_requires_null(self):
        """Inventing a system for a vague ticket is the failure that matters."""
        assert system_matches(None, []) is True
        assert system_matches("laptop", []) is False

    def test_missing_extraction_fails_when_a_system_was_named(self):
        assert system_matches(None, ["vpn"]) is False

    def test_case_insensitive_containment(self):
        assert system_matches("Cisco VPN client", ["vpn"]) is True
        assert system_matches("SAP", ["sap"]) is True

    def test_alias_containing_the_extraction_matches(self):
        assert system_matches("Laufwerk", ["laufwerk p"]) is True

    def test_unrelated_system_fails(self):
        assert system_matches("Outlook", ["vpn", "cisco"]) is False


class TestErrorCodeMatching:
    def test_exact_after_case_folding(self):
        assert error_code_matches("sap-err-1042", "SAP-ERR-1042") is True

    def test_paraphrase_fails(self):
        """A paraphrased code cannot be searched for in logs."""
        assert error_code_matches("SAP error 1042", "SAP-ERR-1042") is False

    def test_invented_code_fails(self):
        assert error_code_matches("ERR-1", None) is False

    def test_null_matches_null(self):
        assert error_code_matches(None, None) is True


class TestScoreExtraction:
    def test_perfect_extraction_scores_all_correct(self, extracted):
        exp = expected(
            affected_system_any=["vpn"],
            urgency=Urgency.HIGH,
            has_first_occurrence=True,
        )
        scores = score_extraction("G1", extracted, False, exp)
        assert scores.all_correct, scores.fields

    def test_adjacent_urgency_is_wrong_but_flagged_as_close(self, extracted):
        exp = expected(urgency=Urgency.BLOCKING, has_first_occurrence=True)
        scores = score_extraction("G1", extracted, False, exp)
        assert scores.fields["urgency"] is False
        assert scores.urgency_within_one is True

    def test_distant_urgency_is_not_close(self, extracted):
        exp = expected(urgency=Urgency.LOW, has_first_occurrence=True)
        low = extracted.model_copy(update={"urgency": Urgency.BLOCKING})
        scores = score_extraction("G1", low, False, exp)
        assert scores.urgency_within_one is False

    def test_ambiguity_is_scored(self, extracted):
        exp = expected(ambiguous=True, urgency=Urgency.HIGH, has_first_occurrence=True)
        assert score_extraction("G1", extracted, False, exp).fields["ambiguous"] is False


class TestTallies:
    def test_rate(self):
        t = Tally()
        for ok in (True, True, False, True):
            t.add(ok)
        assert t.rate == 0.75
        assert str(t) == "3/4 (75.0%)"

    def test_empty_tally_is_zero_not_an_error(self):
        assert Tally().rate == 0.0

    def test_confusion_lists_only_mistakes(self):
        c = ActionConfusion()
        c.add(AgentAction.AUTO_RESOLVE, AgentAction.AUTO_RESOLVE)
        c.add(AgentAction.AUTO_RESOLVE, AgentAction.REQUEST_CLARIFICATION)
        c.add(AgentAction.AUTO_RESOLVE, AgentAction.REQUEST_CLARIFICATION)
        assert c.mistakes() == {("auto_resolve", "request_clarification"): 2}
        assert c.per_action()["auto_resolve"].correct == 1
