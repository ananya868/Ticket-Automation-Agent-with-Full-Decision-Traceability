"""Cost arithmetic tests.

Every reported cost number in this project comes out of these functions, so an
error here silently corrupts the headline claim.
"""

from __future__ import annotations

import pytest

from ticket_agent.llm.pricing import (
    MODEL_PRICING,
    UnknownModelPriceError,
    estimate_cost,
    price_for,
)


class TestPriceLookup:
    def test_known_model(self):
        assert price_for("gpt-4o-mini").input_per_1m == pytest.approx(0.15)

    def test_dated_snapshot_prices_as_its_base_model(self):
        """OpenAI returns names like gpt-4o-2026-05-13 for pinned snapshots."""
        assert price_for("gpt-4o-2026-05-13") == price_for("gpt-4o")

    def test_mini_snapshot_does_not_match_the_larger_model(self):
        """gpt-4o-mini must not be priced as gpt-4o, which is 16x more."""
        assert price_for("gpt-4o-mini-2026-07-18") == price_for("gpt-4o-mini")

    def test_unknown_model_raises_rather_than_costing_zero(self):
        """A silent zero would understate the baseline and inflate the saving."""
        with pytest.raises(UnknownModelPriceError):
            price_for("some-model-we-never-priced")


class TestEstimateCost:
    def test_known_arithmetic(self):
        # 1M input at 0.15 plus 1M output at 0.60.
        assert estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)

    def test_typical_call_is_a_fraction_of_a_cent(self):
        cost = estimate_cost("gpt-4o-mini", 800, 120)
        assert cost == pytest.approx(0.000192)

    def test_premium_is_materially_more_expensive(self):
        """The whole routing lever depends on this gap being real."""
        cheap = estimate_cost("gpt-4o-mini", 1000, 200)
        premium = estimate_cost("gpt-4o", 1000, 200)
        assert premium > cheap * 10

    def test_cached_tokens_are_discounted(self):
        full = estimate_cost("gpt-4o-mini", 1000, 100, cached_input_tokens=0)
        cached = estimate_cost("gpt-4o-mini", 1000, 100, cached_input_tokens=1000)
        assert cached < full

    def test_cached_tokens_are_a_subset_not_an_addition(self):
        """Cached tokens are part of input_tokens, not extra tokens on top."""
        half = estimate_cost("gpt-4o-mini", 1000, 0, cached_input_tokens=500)
        expected = (500 * 0.15 + 500 * 0.075) / 1_000_000
        assert half == pytest.approx(expected)

    def test_zero_tokens_costs_nothing(self):
        assert estimate_cost("gpt-4o", 0, 0) == 0.0

    def test_cached_exceeding_input_is_rejected(self):
        with pytest.raises(ValueError):
            estimate_cost("gpt-4o-mini", 100, 0, cached_input_tokens=500)

    def test_negative_tokens_are_rejected(self):
        with pytest.raises(ValueError):
            estimate_cost("gpt-4o-mini", -1, 0)

    def test_every_configured_model_is_priced(self):
        """The models in .env must all be priced, or cost tracking breaks."""
        from ticket_agent.config import get_settings

        settings = get_settings()
        for model in (settings.model_cheap, settings.model_premium):
            assert price_for(model) is not None, f"{model} has no price entry"

    def test_pricing_table_is_not_empty(self):
        assert MODEL_PRICING
