"""Decision schemas.

The decision node produces exactly one `DecisionOutcome` per ticket. That
outcome carries the full reasoning surface (every factor considered, the
context retrieved, the confidence, the rationale), which is what the
traceability layer persists. Nothing about a decision is reconstructed later
from logs, it is captured here at the moment the decision is made.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ticket_agent.domain.enums import AgentAction, DecisionFactor, ModelTier


class RetrievedItem(BaseModel):
    """One piece of evidence pulled from Qdrant.

    Recorded per decision so an audit can reproduce what the agent was looking
    at, including the similarity score that made it relevant.
    """

    model_config = ConfigDict(frozen=True)

    source: str = Field(description="Collection queried, for example kb_articles")
    item_id: str
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str = Field(default="", max_length=500)


class FactorResult(BaseModel):
    """The evaluation of one of the 8 factors.

    `triggered=False` results are kept deliberately. An auditor asking why a
    ticket was not escalated needs to see that the severity factor was checked
    and did not fire, with the evidence behind that.
    """

    model_config = ConfigDict(frozen=True)

    factor: DecisionFactor
    triggered: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(default="", max_length=1000)


class DecisionOutcome(BaseModel):
    """The chosen action plus everything that justified it."""

    model_config = ConfigDict(frozen=True)

    ticket_id: str
    action: AgentAction
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=2000)

    factor_results: list[FactorResult]
    retrieved_context: list[RetrievedItem] = Field(default_factory=list)

    # Cost and routing attribution, per decision.
    model_tier: ModelTier = ModelTier.NONE
    model_name: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    # True when the per-ticket cost ceiling forced a human handoff rather than
    # the pipeline choosing this action on the merits.
    cost_ceiling_hit: bool = False
    # True when a dependency failed and the fallback path picked the action.
    fallback_used: bool = False

    @property
    def triggered_factors(self) -> list[DecisionFactor]:
        return [r.factor for r in self.factor_results if r.triggered]

    def factors_are_complete(self) -> bool:
        """All 8 factors must be evaluated, exactly once each.

        A decision that skipped factors is not auditable, so the traceability
        store refuses to record one.
        """
        seen = [r.factor for r in self.factor_results]
        return len(seen) == len(set(seen)) == len(DecisionFactor)
