"""Record of what the agent did, kept apart from what it decided.

Two tables, because they answer two different questions and have different
truth conditions:

* `decision_traces` is a judgement. It is append-only, replayable, and true
  regardless of what happened next.
* `action_executions` is a side effect on the world. It either happened or it
  did not, and it can fail after a perfectly good decision.

Merging them would mean either mutating an audit record when an action later
fails, or losing the fact that a decision was made but never carried out. An
execution row points at the decision it came from, so "why did this happen"
and "what actually happened" are both answerable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Index, String, Text, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, mapped_column, sessionmaker

from ticket_agent.actions.executors import ActionResult
from ticket_agent.domain.enums import AgentAction
from ticket_agent.traceability.models import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ActionExecution(Base):
    __tablename__ = "action_executions"

    execution_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    #: The decision this carried out. Not a foreign key on purpose: the audit
    #: table must never be blocked from writing by this one.
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    ticket_id: Mapped[str] = mapped_column(String(64), nullable=False)
    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    action: Mapped[str] = mapped_column(String(64), nullable=False)
    executed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False)
    target: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reply_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    reply_language: Mapped[str | None] = mapped_column(String(8), nullable=True)
    requires_human: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    linked_ticket_ids: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    #: Set when the executor raised. The decision still stands, the action did
    #: not happen, and both facts are visible.
    failure: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("ix_action_executions_ticket_id", "ticket_id"),
        Index("ix_action_executions_trace_id", "trace_id"),
    )


@dataclass(frozen=True)
class ExecutionRecord:
    execution_id: str
    trace_id: str
    ticket_id: str
    executed_at: datetime
    action: AgentAction
    executed: bool
    detail: str
    target: str | None
    reply_text: str | None
    reply_language: str | None
    requires_human: bool
    linked_ticket_ids: list
    failure: str | None

    @classmethod
    def from_row(cls, row: ActionExecution) -> ExecutionRecord:
        return cls(
            execution_id=row.execution_id,
            trace_id=row.trace_id,
            ticket_id=row.ticket_id,
            executed_at=row.executed_at,
            action=AgentAction(row.action),
            executed=row.executed,
            detail=row.detail,
            target=row.target,
            reply_text=row.reply_text,
            reply_language=row.reply_language,
            requires_human=row.requires_human,
            linked_ticket_ids=row.linked_ticket_ids,
            failure=row.failure,
        )


class ExecutionStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    def create_schema(self) -> None:
        Base.metadata.create_all(self._engine, tables=[ActionExecution.__table__])

    def record(
        self,
        *,
        trace_id: str,
        ticket_id: str,
        result: ActionResult | None,
        action: AgentAction,
        failure: str | None = None,
    ) -> str:
        """Store one execution, including one that failed.

        A failed execution is recorded rather than dropped: "decided but not
        done" is a state someone has to be able to find.
        """
        execution_id = str(uuid.uuid4())
        row = ActionExecution(
            execution_id=execution_id,
            trace_id=trace_id,
            ticket_id=ticket_id,
            action=(result.action if result else action).value,
            executed=bool(result and result.executed),
            detail=result.detail if result else "Action did not run",
            target=result.target if result else None,
            reply_text=result.reply_text if result else None,
            reply_language=(
                result.reply_language.value if result and result.reply_language else None
            ),
            requires_human=result.requires_human if result else True,
            linked_ticket_ids=list(result.linked_ticket_ids) if result else [],
            failure=failure,
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()
        return execution_id

    def for_ticket(self, ticket_id: str) -> list[ExecutionRecord]:
        stmt = (
            select(ActionExecution)
            .where(ActionExecution.ticket_id == ticket_id)
            .order_by(ActionExecution.executed_at.desc())
        )
        with self._session_factory() as session:
            return [ExecutionRecord.from_row(row) for row in session.scalars(stmt)]

    def for_trace(self, trace_id: str) -> list[ExecutionRecord]:
        stmt = select(ActionExecution).where(ActionExecution.trace_id == trace_id)
        with self._session_factory() as session:
            return [ExecutionRecord.from_row(row) for row in session.scalars(stmt)]
