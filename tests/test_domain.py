from __future__ import annotations

import pytest
from pydantic import ValidationError

from tests.conftest import all_factors
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.enums import AgentAction, DecisionFactor
from ticket_agent.domain.ticket import ExtractedTicket, normalize_requester_id


class TestRequesterId:
    def test_naming_variants_collapse_to_one_id(self):
        """Duplicate detection depends on this holding."""
        variants = [
            "anna.mueller@corp.de",
            "Anna.Mueller@corp.de",
            "  ANNA MUELLER  ",
            "anna-mueller",
        ]
        ids = {normalize_requester_id(v) for v in variants}
        assert len(ids) == 1

    def test_umlaut_folds_to_ascii_equivalent(self):
        assert normalize_requester_id("Anna Müller") == normalize_requester_id("Anna Mueller")

    def test_different_people_get_different_ids(self):
        assert normalize_requester_id("anna.mueller") != normalize_requester_id("jonas.weber")

    def test_empty_identity_is_rejected(self):
        with pytest.raises(ValueError):
            normalize_requester_id("!!!")


class TestExtractedTicket:
    def test_keywords_are_deduplicated_and_lowercased(self, extracted: ExtractedTicket):
        ticket = extracted.model_copy(
            update={"symptom_keywords": ["VPN", "vpn", " Disconnect ", ""]}
        )
        revalidated = ExtractedTicket.model_validate(ticket.model_dump())
        assert revalidated.symptom_keywords == ["vpn", "disconnect"]

    def test_out_of_taxonomy_category_is_rejected(self, extracted: ExtractedTicket):
        payload = extracted.model_dump()
        payload["category"] = "coffee_machine_broken"
        with pytest.raises(ValidationError):
            ExtractedTicket.model_validate(payload)

    def test_blank_summary_is_rejected(self, extracted: ExtractedTicket):
        payload = extracted.model_dump()
        payload["summary"] = "   "
        with pytest.raises(ValidationError):
            ExtractedTicket.model_validate(payload)

    def test_has_enough_info_requires_system_or_error_code(self, extracted: ExtractedTicket):
        assert extracted.has_enough_info is True
        bare = extracted.model_copy(update={"affected_system": None, "error_code": None})
        assert bare.has_enough_info is False
        with_error = bare.model_copy(update={"error_code": "ERR_AUTH_401"})
        assert with_error.has_enough_info is True


class TestDecisionOutcome:
    def test_complete_when_all_eight_factors_evaluated(self, outcome: DecisionOutcome):
        assert len(DecisionFactor) == 8
        assert outcome.factors_are_complete() is True

    def test_incomplete_when_a_factor_is_missing(self, outcome: DecisionOutcome):
        partial = outcome.model_copy(update={"factor_results": outcome.factor_results[:-1]})
        assert partial.factors_are_complete() is False

    def test_incomplete_when_a_factor_is_duplicated(self, outcome: DecisionOutcome):
        duplicated = outcome.model_copy(
            update={"factor_results": [*outcome.factor_results[:-1], outcome.factor_results[0]]}
        )
        assert duplicated.factors_are_complete() is False

    def test_triggered_factors_lists_only_fired_ones(self):
        outcome = DecisionOutcome(
            ticket_id="TCK-1",
            action=AgentAction.PRIORITY_ESCALATION,
            confidence=0.95,
            rationale="Production is down.",
            factor_results=all_factors({DecisionFactor.SEVERITY_THRESHOLD}),
        )
        assert outcome.triggered_factors == [DecisionFactor.SEVERITY_THRESHOLD]

    def test_confidence_outside_zero_to_one_is_rejected(self):
        with pytest.raises(ValidationError):
            DecisionOutcome(
                ticket_id="TCK-1",
                action=AgentAction.AUTO_RESOLVE,
                confidence=1.4,
                rationale="x",
                factor_results=all_factors(),
            )

    def test_nine_actions_are_locked(self):
        assert len(AgentAction) == 9

    def test_first_occurrence_may_precede_creation(self, extracted: ExtractedTicket):
        """ "since yesterday" is normal, the ticket is filed after the problem starts."""
        assert extracted.first_occurrence is not None
        assert extracted.first_occurrence < extracted.created_at
        # Timestamps stay timezone-aware, so SLA age arithmetic cannot silently
        # compare a naive datetime against an aware one.
        assert extracted.created_at.tzinfo is not None
        assert extracted.first_occurrence.tzinfo is not None
