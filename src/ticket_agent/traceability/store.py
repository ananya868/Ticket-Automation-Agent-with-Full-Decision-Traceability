"""The decision-audit store.

The goal metric for this layer is zero unlogged decisions. Two things enforce
that structurally rather than by convention:

* `record()` rejects a decision whose 8 factors were not all evaluated, so an
  incomplete decision cannot be quietly persisted as if it were complete.
* `UnloggedDecisionError` exists so the action layer can require a trace ID
  before it is allowed to execute. A decision that cannot be logged does not
  get acted on.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from ticket_agent.config import get_settings
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.enums import AgentAction
from ticket_agent.domain.ticket import ExtractedTicket
from ticket_agent.traceability.models import (
    TRACE_SCHEMA_VERSION,
    Base,
    DecisionTrace,
)

PIPELINE_VERSION = "0.1.0"


class UnloggedDecisionError(RuntimeError):
    """Raised when a decision could not be recorded.

    Callers must treat this as fatal for the ticket and escalate to a human.
    Swallowing it would produce exactly the silent, unauditable automation this
    project exists to rule out.
    """


class IncompleteDecisionError(ValueError):
    """Raised when a decision did not evaluate all 8 factors exactly once."""


@dataclass(frozen=True)
class AuditRecord:
    """A trace record in the shape an auditor reads it."""

    trace_id: str
    ticket_id: str
    recorded_at: datetime
    action: AgentAction
    confidence: float
    rationale: str
    factor_results: list[dict]
    retrieved_context: list[dict]
    extracted_fields: dict
    model_tier: str
    model_name: str | None
    cost_usd: float
    latency_ms: float
    cost_ceiling_hit: bool
    fallback_used: bool
    pipeline_version: str
    schema_version: int

    @classmethod
    def from_row(cls, row: DecisionTrace) -> AuditRecord:
        return cls(
            trace_id=row.trace_id,
            ticket_id=row.ticket_id,
            recorded_at=row.recorded_at,
            action=AgentAction(row.action),
            confidence=row.confidence,
            rationale=row.rationale,
            factor_results=row.factor_results,
            retrieved_context=row.retrieved_context,
            extracted_fields=row.extracted_fields,
            model_tier=row.model_tier,
            model_name=row.model_name,
            cost_usd=row.cost_usd,
            latency_ms=row.latency_ms,
            cost_ceiling_hit=row.cost_ceiling_hit,
            fallback_used=row.fallback_used,
            pipeline_version=row.pipeline_version,
            schema_version=row.schema_version,
        )


class TraceStore:
    """Append-only store for decision audit records."""

    def __init__(self, engine: Engine | None = None) -> None:
        # Explicit connect timeout: the driver default blocks for about two
        # minutes on an unreachable host, which would stall every ticket long
        # after a retry or breaker should have taken over.
        self._engine = engine or create_engine(
            get_settings().trace_db_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5},
        )
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

    @property
    def engine(self) -> Engine:
        return self._engine

    def create_schema(self) -> None:
        Base.metadata.create_all(self._engine)

    def record(
        self,
        outcome: DecisionOutcome,
        extracted: ExtractedTicket,
        *,
        pipeline_version: str = PIPELINE_VERSION,
    ) -> str:
        """Persist one decision. Returns the trace ID.

        Raises `IncompleteDecisionError` if the decision is not auditable, and
        `UnloggedDecisionError` if it could not be written.
        """
        if not outcome.factors_are_complete():
            raise IncompleteDecisionError(
                f"ticket {outcome.ticket_id}: expected all 8 factors evaluated "
                f"exactly once, got {len(outcome.factor_results)}"
            )

        trace_id = str(uuid.uuid4())
        row = DecisionTrace(
            trace_id=trace_id,
            ticket_id=outcome.ticket_id,
            action=outcome.action.value,
            confidence=outcome.confidence,
            rationale=outcome.rationale,
            factor_results=[r.model_dump(mode="json") for r in outcome.factor_results],
            retrieved_context=[r.model_dump(mode="json") for r in outcome.retrieved_context],
            extracted_fields=extracted.model_dump(mode="json"),
            model_tier=outcome.model_tier.value,
            model_name=outcome.model_name,
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            cost_usd=outcome.cost_usd,
            latency_ms=outcome.latency_ms,
            cost_ceiling_hit=outcome.cost_ceiling_hit,
            fallback_used=outcome.fallback_used,
            pipeline_version=pipeline_version,
            schema_version=TRACE_SCHEMA_VERSION,
        )

        try:
            with self._session_factory() as session:
                session.add(row)
                session.commit()
        except Exception as exc:
            raise UnloggedDecisionError(
                f"could not record decision for ticket {outcome.ticket_id}: {exc}"
            ) from exc

        return trace_id

    def get(self, trace_id: str) -> AuditRecord | None:
        with self._session_factory() as session:
            row = session.get(DecisionTrace, trace_id)
            return AuditRecord.from_row(row) if row else None

    def for_ticket(self, ticket_id: str) -> list[AuditRecord]:
        """Every decision recorded for one ticket, newest first.

        This is the primary audit query: "show me why ticket #1234 was
        auto-resolved".
        """
        stmt = (
            select(DecisionTrace)
            .where(DecisionTrace.ticket_id == ticket_id)
            .order_by(DecisionTrace.recorded_at.desc())
        )
        with self._session_factory() as session:
            return [AuditRecord.from_row(row) for row in session.scalars(stmt)]

    def query(
        self,
        *,
        action: AgentAction | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 100,
    ) -> list[AuditRecord]:
        """Filtered audit query over actions and time."""
        stmt = select(DecisionTrace)
        if action is not None:
            stmt = stmt.where(DecisionTrace.action == action.value)
        if since is not None:
            stmt = stmt.where(DecisionTrace.recorded_at >= since)
        if until is not None:
            stmt = stmt.where(DecisionTrace.recorded_at <= until)
        stmt = stmt.order_by(DecisionTrace.recorded_at.desc()).limit(limit)
        with self._session_factory() as session:
            return [AuditRecord.from_row(row) for row in session.scalars(stmt)]

    def count(self) -> int:
        with self._session_factory() as session:
            return session.query(DecisionTrace).count()

    def ticket_ids_without_traces(self, ticket_ids: Sequence[str]) -> list[str]:
        """Which of these tickets have no trace record.

        The evaluation harness calls this to prove the zero-unlogged-decisions
        claim over a full run, rather than asserting it.
        """
        if not ticket_ids:
            return []
        stmt = select(DecisionTrace.ticket_id).where(DecisionTrace.ticket_id.in_(list(ticket_ids)))
        with self._session_factory() as session:
            logged = set(session.scalars(stmt))
        return [t for t in ticket_ids if t not in logged]
