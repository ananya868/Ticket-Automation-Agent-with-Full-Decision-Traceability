"""Per-ticket cost ceiling tests."""

from __future__ import annotations

import pytest

from ticket_agent.resilience.budget import CostBudget, CostCeilingExceeded, estimate_call_cost


class TestCostBudget:
    def test_affordable_call_passes(self):
        CostBudget(0.05).ensure_affordable(0.01)

    def test_call_that_would_breach_is_refused(self):
        with pytest.raises(CostCeilingExceeded, match="ceiling"):
            CostBudget(0.05).ensure_affordable(0.06)

    def test_spend_accumulates_toward_the_ceiling(self):
        budget = CostBudget(0.05)
        budget.charge(0.03)
        budget.ensure_affordable(0.02)
        with pytest.raises(CostCeilingExceeded):
            budget.ensure_affordable(0.021)

    def test_remaining_never_goes_negative(self):
        budget = CostBudget(0.01)
        budget.charge(0.5)
        assert budget.remaining_usd == 0.0

    def test_non_positive_ceiling_is_rejected(self):
        with pytest.raises(ValueError):
            CostBudget(0.0)


class TestEstimate:
    def test_estimate_is_positive_for_a_real_prompt(self):
        assert estimate_call_cost("gpt-4o-mini", "system " * 500, "user text") > 0

    def test_premium_estimate_exceeds_cheap(self):
        prompt = "x" * 3000
        assert estimate_call_cost("gpt-4o", prompt, "u") > estimate_call_cost(
            "gpt-4o-mini", prompt, "u"
        )

    def test_estimate_is_pessimistic_against_real_usage(self):
        """The guard must overestimate, or it lets real calls slip past.

        A real cheap-tier extraction measured about 1,250 input and 150 output
        tokens for a prompt of about 3,900 characters.
        """
        from ticket_agent.llm.pricing import estimate_cost

        real = estimate_cost("gpt-4o-mini", 1250, 150)
        estimated = estimate_call_cost("gpt-4o-mini", "x" * 3600, "y" * 300)
        assert estimated >= real
