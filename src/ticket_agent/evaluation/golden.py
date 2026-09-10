"""The golden test set: schema, loader, and conversion into pipeline inputs.

Each case carries three things:

* the raw ticket, exactly as a requester would submit it
* the expected outcome, labelled by hand against `data/golden/LABELING_GUIDE.md`
* the retrieval context the decision layer would see for it

The context is part of the case because the correct action depends on more
than the ticket text. The same "VPN is down" message is an incident when four
colleagues sent it in the last hour and a routine route when nobody else did.

Until live Qdrant retrieval exists, the context is fixed per case, which means
action accuracy measured today is accuracy given correct retrieval. That caveat
belongs next to any number this module produces.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ticket_agent.config import PROJECT_ROOT
from ticket_agent.decision.context import (
    DecisionContext,
    KBMatch,
    SimilarTicket,
    TemplatedFix,
    VolumeStats,
)
from ticket_agent.domain.enums import (
    AgentAction,
    IssueCategory,
    Language,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import ExtractedTicket, RawTicket, normalize_requester_id

GOLDEN_PATH = PROJECT_ROOT / "data" / "golden" / "golden_v1.json"

#: Every case is evaluated as if it were this moment. Fixed, so SLA ages and
#: relative dates in ticket text resolve identically on every run. It is a
#: Thursday, which matters for tickets that say "since Monday".
EVAL_NOW = datetime(2026, 9, 10, 10, 0, tzinfo=UTC)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExpectedOutcome(_Strict):
    category: IssueCategory
    #: Acceptable spellings of the affected system, lowercase. An empty list
    #: means the ticket names no system and the extraction must return null.
    affected_system_any: list[str]
    urgency: Urgency
    language: Language
    error_code: str | None
    has_first_occurrence: bool
    ambiguous: bool
    action: AgentAction


class KBMatchSpec(_Strict):
    article_id: str
    score: float = Field(ge=0.0, le=1.0)
    title: str = ""


class TemplatedFixSpec(_Strict):
    template_id: str
    score: float = Field(ge=0.0, le=1.0)


class PriorTicketSpec(_Strict):
    ticket_id: str
    requester_identity: str
    minutes_ago: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    category: IssueCategory


class VolumeSpec(_Strict):
    recent: int = Field(ge=0)
    baseline: float = Field(ge=0.0)


class CaseContext(_Strict):
    kb_matches: list[KBMatchSpec] = Field(default_factory=list)
    templated_fix: TemplatedFixSpec | None = None
    requester_history: list[PriorTicketSpec] = Field(default_factory=list)
    similar_recent: list[PriorTicketSpec] = Field(default_factory=list)
    volume: VolumeSpec | None = None


class GoldenCase(_Strict):
    id: str = Field(pattern=r"^G\d{3}$")
    body: str = Field(min_length=1)
    requester_identity: str
    channel: SourceChannel
    has_attachment: bool = False
    age_minutes: int = Field(ge=0, description="How long before EVAL_NOW it was filed")
    expected: ExpectedOutcome
    context: CaseContext = Field(default_factory=CaseContext)
    notes: str = Field(min_length=1, description="Why this label, for a human reviewer")

    @model_validator(mode="after")
    def _aliases_are_lowercase(self) -> GoldenCase:
        for alias in self.expected.affected_system_any:
            if alias != alias.lower().strip():
                raise ValueError(f"{self.id}: alias {alias!r} must be lowercase and trimmed")
        return self

    @property
    def created_at(self) -> datetime:
        return EVAL_NOW - timedelta(minutes=self.age_minutes)

    def raw_ticket(self, run_prefix: str = "") -> RawTicket:
        return RawTicket(
            ticket_id=f"{run_prefix}{self.id}",
            body=self.body,
            requester_identity=self.requester_identity,
            source_channel=self.channel,
            created_at=self.created_at,
            has_attachment=self.has_attachment,
        )

    def oracle_extraction(self) -> ExtractedTicket:
        """What a perfect extraction of this ticket looks like.

        Used to test the labels against the decision engine with no model in
        the loop. If the engine cannot reach the expected action from perfect
        fields, the label or the engine is wrong, and that has to be settled
        before any model is blamed.
        """
        aliases = self.expected.affected_system_any
        return ExtractedTicket(
            requester_identity=self.requester_identity,
            requester_id=normalize_requester_id(self.requester_identity),
            category=self.expected.category,
            affected_system=aliases[0] if aliases else None,
            urgency=self.expected.urgency,
            summary=f"Oracle extraction for {self.id}.",
            first_occurrence=(
                self.created_at - timedelta(hours=1) if self.expected.has_first_occurrence else None
            ),
            created_at=self.created_at,
            error_code=self.expected.error_code,
            symptom_keywords=[],
            source_channel=self.channel,
            has_attachment=self.has_attachment,
            language=self.expected.language,
        )

    def decision_context(self, extracted: ExtractedTicket, run_prefix: str = "") -> DecisionContext:
        """Build the decision input from this case's fixed retrieval context."""
        ctx = self.context

        def prior(spec: PriorTicketSpec) -> SimilarTicket:
            return SimilarTicket(
                ticket_id=spec.ticket_id,
                requester_id=normalize_requester_id(spec.requester_identity),
                category=spec.category,
                created_at=EVAL_NOW - timedelta(minutes=spec.minutes_ago),
                score=spec.score,
            )

        return DecisionContext(
            ticket_id=f"{run_prefix}{self.id}",
            extracted=extracted,
            kb_matches=[
                KBMatch(article_id=k.article_id, score=k.score, title=k.title)
                for k in ctx.kb_matches
            ],
            templated_fix=(
                TemplatedFix(
                    template_id=ctx.templated_fix.template_id,
                    category=self.expected.category,
                    score=ctx.templated_fix.score,
                )
                if ctx.templated_fix
                else None
            ),
            requester_history=[prior(p) for p in ctx.requester_history],
            similar_recent=[prior(p) for p in ctx.similar_recent],
            volume=(
                VolumeStats(
                    category=extracted.category,
                    recent_count=ctx.volume.recent,
                    baseline_count=ctx.volume.baseline,
                )
                if ctx.volume
                else None
            ),
            now=EVAL_NOW,
        )


class GoldenSet(_Strict):
    version: str
    description: str
    cases: list[GoldenCase]

    @model_validator(mode="after")
    def _ids_are_unique(self) -> GoldenSet:
        ids = [c.id for c in self.cases]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate case ids: {sorted(dupes)}")
        return self


def load_golden_set(path: Path = GOLDEN_PATH) -> GoldenSet:
    return GoldenSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
