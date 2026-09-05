"""Persistence model for decision audit records.

Design notes that matter for the Article 50 claim:

* One row per decision, written at decision time. Trace records are never
  derived after the fact from application logs.
* Rows are append-only. There is no update path in the store API, because an
  audit record that can be edited is not evidence.
* The reasoning surface (factors, retrieved context) is JSONB, so it stays
  queryable rather than becoming an opaque blob, while the fields an auditor
  filters on (ticket, action, time) are real indexed columns.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Bumped when the trace record shape changes. Stored on every row so records
# written by different pipeline versions stay interpretable years later.
TRACE_SCHEMA_VERSION = 1


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(UTC)


class DecisionTrace(Base):
    __tablename__ = "decision_traces"

    trace_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    ticket_id: Mapped[str] = mapped_column(String(64), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    # The decision itself.
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)

    # The reasoning surface, queryable.
    factor_results: Mapped[list] = mapped_column(JSONB, nullable=False)
    retrieved_context: Mapped[list] = mapped_column(JSONB, nullable=False)
    extracted_fields: Mapped[dict] = mapped_column(JSONB, nullable=False)

    # Cost and routing attribution.
    model_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Safety-path markers, so degraded decisions are visible in an audit
    # rather than indistinguishable from clean ones.
    cost_ceiling_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Provenance.
    pipeline_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=TRACE_SCHEMA_VERSION
    )

    __table_args__ = (
        # The audit query is "show me why ticket #1234 was auto-resolved",
        # so ticket lookup is the path that has to stay fast.
        Index("ix_decision_traces_ticket_id", "ticket_id"),
        Index("ix_decision_traces_recorded_at", "recorded_at"),
        Index("ix_decision_traces_action", "action"),
    )
