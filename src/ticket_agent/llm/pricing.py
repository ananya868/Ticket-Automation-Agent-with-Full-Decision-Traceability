"""Token pricing and per-call cost arithmetic.

The cost-reduction claim for this project is measured, not estimated, so the
arithmetic behind it has to be explicit and auditable rather than buried in a
call site.

Two rules this module enforces:

* An unpriced model raises rather than costing zero. A silent zero would
  understate the baseline and inflate the reported saving, which is exactly the
  kind of unverifiable number this project is meant to avoid.
* Cached input tokens are priced separately, because prompt caching is one of
  the cost levers being measured and folding it into the normal input rate
  would hide its effect.

Prices are USD per 1,000,000 tokens, recorded as of 2026-09-05. They are a
published external number that changes without notice, so verify against
OpenAI's pricing page before quoting a cost figure anywhere it matters, and
update `PRICING_LAST_VERIFIED` when you do.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICING_LAST_VERIFIED = "2026-09-05"


class UnknownModelPriceError(KeyError):
    """Raised when a model has no price entry.

    Deliberately fatal. Guessing a price, or defaulting to zero, corrupts every
    cost number downstream.
    """


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""

    input_per_1m: float
    output_per_1m: float
    #: Cached input is billed at a discount. None means the model has no
    #: separate cached rate, so cached tokens bill at the normal input rate.
    cached_input_per_1m: float | None = None


MODEL_PRICING: dict[str, ModelPrice] = {
    "gpt-4o": ModelPrice(input_per_1m=2.50, output_per_1m=10.00, cached_input_per_1m=1.25),
    "gpt-4o-mini": ModelPrice(input_per_1m=0.15, output_per_1m=0.60, cached_input_per_1m=0.075),
    "text-embedding-3-small": ModelPrice(input_per_1m=0.02, output_per_1m=0.0),
    # Local Ollama models, used for the demo. Priced explicitly at zero rather
    # than let through unpriced: an unknown model still raises, so a typo in a
    # model name cannot quietly become free. Zero here means no per-token API
    # charge, not no cost. Local inference still costs hardware and time, and
    # no cost figure quoted from this project comes from a local run.
    "llama3.1:8b": ModelPrice(input_per_1m=0.0, output_per_1m=0.0),
    "qwen2.5:7b": ModelPrice(input_per_1m=0.0, output_per_1m=0.0),
    "mistral:7b": ModelPrice(input_per_1m=0.0, output_per_1m=0.0),
}


def price_for(model: str) -> ModelPrice:
    """Look up a model's price, tolerating dated snapshot suffixes.

    OpenAI returns names like `gpt-4o-2026-05-13` for a pinned snapshot, which
    prices the same as its base model.
    """
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    # Longest prefix first, otherwise "gpt-4o-mini-2026-07-18" matches the
    # "gpt-4o" entry and prices a cheap call at 16x its real cost.
    for base in sorted(MODEL_PRICING, key=len, reverse=True):
        if model.startswith(base + "-"):
            return MODEL_PRICING[base]
    raise UnknownModelPriceError(
        f"no price recorded for model {model!r}. Add it to MODEL_PRICING rather "
        f"than letting it cost zero, which would corrupt the cost baseline."
    )


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float:
    """Cost of one call in USD.

    `cached_input_tokens` is the subset of `input_tokens` served from the
    prompt cache, which is how OpenAI reports it, so it is subtracted from the
    full-rate portion rather than added on top.
    """
    if input_tokens < 0 or output_tokens < 0 or cached_input_tokens < 0:
        raise ValueError("token counts cannot be negative")
    if cached_input_tokens > input_tokens:
        raise ValueError(
            f"cached input tokens ({cached_input_tokens}) cannot exceed total "
            f"input tokens ({input_tokens})"
        )

    price = price_for(model)
    uncached = input_tokens - cached_input_tokens
    cached_rate = (
        price.cached_input_per_1m if price.cached_input_per_1m is not None else price.input_per_1m
    )

    return (
        uncached * price.input_per_1m
        + cached_input_tokens * cached_rate
        + output_tokens * price.output_per_1m
    ) / 1_000_000
