"""Everything the decision layer is allowed to look at.

The decision engine is a pure function of this context. It performs no I/O of
its own, which is what makes the 8 factors testable without Qdrant, Redis, or
an LLM, and what makes a recorded decision reproducible: replay the same
context, get the same outcome.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ticket_agent.domain.enums import IssueCategory
from ticket_agent.domain.ticket import ExtractedTicket


class KBMatch(BaseModel):
    """A knowledge-base article retrieved for this ticket."""

    model_config = ConfigDict(frozen=True)

    article_id: str
    title: str = ""
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str = Field(default="", max_length=500)


class SimilarTicket(BaseModel):
    """A previously seen ticket that resembles this one."""

    model_config = ConfigDict(frozen=True)

    ticket_id: str
    requester_id: str
    category: IssueCategory
    created_at: datetime
    score: float = Field(ge=0.0, le=1.0)
    summary: str = Field(default="", max_length=400)


class VolumeStats(BaseModel):
    """Category volume now versus its rolling baseline."""

    model_config = ConfigDict(frozen=True)

    category: IssueCategory
    recent_count: int = Field(ge=0, description="Tickets in the current window")
    baseline_count: float = Field(
        ge=0.0, description="Mean tickets per window over the rolling baseline"
    )

    @property
    def ratio(self) -> float:
        """How many times the baseline the current window is running at.

        A zero baseline with live traffic is treated as an unbounded spike
        rather than a division error, since a category that never fired before
        and is firing now is exactly the signal we want.
        """
        if self.baseline_count <= 0:
            return float("inf") if self.recent_count > 0 else 0.0
        return self.recent_count / self.baseline_count


class TemplatedFix(BaseModel):
    """A standard fix the agent can apply without a human."""

    model_config = ConfigDict(frozen=True)

    template_id: str
    category: IssueCategory
    score: float = Field(ge=0.0, le=1.0)
    body: str = Field(default="", max_length=2000)


class DecisionContext(BaseModel):
    """The full input to a decision."""

    model_config = ConfigDict(frozen=True)

    ticket_id: str
    extracted: ExtractedTicket

    # Retrieved evidence. Empty lists are normal and must not break anything:
    # a retrieval outage degrades the decision, it does not stop it.
    kb_matches: list[KBMatch] = Field(default_factory=list)
    similar_recent: list[SimilarTicket] = Field(default_factory=list)
    requester_history: list[SimilarTicket] = Field(default_factory=list)
    templated_fix: TemplatedFix | None = None
    volume: VolumeStats | None = None

    # Evaluation clock. Injected rather than read from the wall clock so SLA
    # arithmetic is deterministic in tests and reproducible in an audit.
    now: datetime

    # True when a dependency failed and this context is missing evidence it
    # would normally carry. Factors must not treat absent evidence as proof of
    # absence when this is set.
    degraded: bool = False
