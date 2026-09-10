"""Per-ticket cost ceiling.

The kill-switch for runaway spend. Before every model call the budget checks
whether the call could push this ticket past its ceiling, and if so the call is
never made: the ticket is handed to a human instead. Checking before rather
than after matters, because an after-the-fact check only tells you the money
is already gone.

Today's pipeline makes at most two model calls per ticket, so nothing can run
away yet. The ceiling exists because the moment any node gains a loop (a
retry-with-feedback, an agentic tool call), a malformed response can drive it
indefinitely, and that failure is expensive and invisible without a guard.
"""

from __future__ import annotations

from dataclasses import dataclass

from ticket_agent.llm.pricing import estimate_cost

#: Deliberately pessimistic. German text and JSON schemas tokenize denser than
#: the usual four characters per token, and underestimating defeats the guard.
CHARS_PER_TOKEN = 3
#: Output allowance for one structured extraction. Real responses run around
#: 100 to 200 tokens.
DEFAULT_OUTPUT_ALLOWANCE = 400


class CostCeilingExceeded(RuntimeError):
    """A call was refused because it could exceed the ticket's cost ceiling."""


def estimate_call_cost(
    model: str,
    system: str,
    user: str,
    output_allowance: int = DEFAULT_OUTPUT_ALLOWANCE,
) -> float:
    """Worst-case cost of one call, estimated from prompt length.

    Ignores prompt caching on purpose. The guard should assume the expensive
    case, not the lucky one.
    """
    input_tokens = (len(system) + len(user)) // CHARS_PER_TOKEN + 1
    return estimate_cost(model, input_tokens, output_allowance)


@dataclass
class CostBudget:
    ceiling_usd: float
    spent_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.ceiling_usd <= 0:
            raise ValueError("cost ceiling must be positive")

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.ceiling_usd - self.spent_usd)

    def ensure_affordable(self, estimate_usd: float, *, what: str = "call") -> None:
        if self.spent_usd + estimate_usd > self.ceiling_usd:
            raise CostCeilingExceeded(
                f"{what} refused: ${self.spent_usd:.6f} already spent plus an estimated "
                f"${estimate_usd:.6f} would exceed the ${self.ceiling_usd:.6f} "
                f"per-ticket ceiling"
            )

    def charge(self, amount_usd: float) -> None:
        self.spent_usd += amount_usd
