"""Engine plus store, joined.

Both halves pass their own tests. This checks the seam between them, which is
where the Article 50 claim actually lives: a decision the engine made must come
back out of the database complete enough for someone to reconstruct the
reasoning without the original ticket in front of them.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, text

from ticket_agent.config import get_settings
from ticket_agent.decision.context import (
    DecisionContext,
    KBMatch,
    SimilarTicket,
    TemplatedFix,
)
from ticket_agent.decision.engine import decide
from ticket_agent.domain.enums import AgentAction, DecisionFactor, IssueCategory, Urgency
from ticket_agent.traceability.store import TraceStore

pytestmark = pytest.mark.integration

NOW = datetime(2026, 9, 5, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def store() -> TraceStore:
    schema = f"test_e2e_{uuid.uuid4().hex[:8]}"
    url = get_settings().trace_db_url
    admin = create_engine(url, pool_pre_ping=True)
    try:
        with admin.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"traceability Postgres not reachable: {exc}")

    scoped = create_engine(
        url, connect_args={"options": f"-csearch_path={schema}"}, pool_pre_ping=True
    )
    trace_store = TraceStore(engine=scoped)
    trace_store.create_schema()
    yield trace_store
    scoped.dispose()
    with admin.begin() as conn:
        conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    admin.dispose()


def test_every_action_the_engine_can_pick_is_recordable(store, extracted):
    """Walk each reachable action through decide, record, and read back.

    This is the concrete form of the zero-unlogged-decisions goal: there is no
    action the engine can select that the store will refuse.
    """
    fresh = extracted.model_copy(update={"created_at": NOW - timedelta(minutes=5)})
    scenarios = {
        AgentAction.PRIORITY_ESCALATION: DecisionContext(
            ticket_id="E2E-ESC",
            extracted=fresh.model_copy(update={"urgency": Urgency.BLOCKING}),
            now=NOW,
        ),
        AgentAction.FLAG_POTENTIAL_INCIDENT: DecisionContext(
            ticket_id="E2E-INC",
            extracted=fresh,
            similar_recent=[
                SimilarTicket(
                    ticket_id=f"T-{i}",
                    requester_id=f"req_{i}",
                    category=IssueCategory.NETWORK_CONNECTIVITY,
                    created_at=NOW - timedelta(minutes=3),
                    score=0.9,
                )
                for i in range(2)
            ],
            now=NOW,
        ),
        AgentAction.DUPLICATE_DETECTION: DecisionContext(
            ticket_id="E2E-DUP",
            extracted=fresh,
            requester_history=[
                SimilarTicket(
                    ticket_id="T-PRIOR",
                    requester_id=fresh.requester_id,
                    category=IssueCategory.NETWORK_CONNECTIVITY,
                    created_at=NOW - timedelta(days=1),
                    score=0.93,
                )
            ],
            now=NOW,
        ),
        AgentAction.REQUEST_CLARIFICATION: DecisionContext(
            ticket_id="E2E-CLAR",
            extracted=fresh.model_copy(update={"affected_system": None, "error_code": None}),
            now=NOW,
        ),
        AgentAction.SELF_SERVICE_DEFLECTION: DecisionContext(
            ticket_id="E2E-DEF",
            extracted=fresh,
            kb_matches=[KBMatch(article_id="KB-7", score=0.93)],
            now=NOW,
        ),
        AgentAction.SLA_RISK_FLAGGING: DecisionContext(
            ticket_id="E2E-SLA",
            extracted=fresh.model_copy(
                update={
                    "category": IssueCategory.PASSWORD_ACCOUNT,
                    "created_at": NOW - timedelta(hours=1.9),
                }
            ),
            now=NOW,
        ),
        AgentAction.AUTO_RESOLVE: DecisionContext(
            ticket_id="E2E-AUTO",
            extracted=fresh.model_copy(update={"category": IssueCategory.PASSWORD_ACCOUNT}),
            templated_fix=TemplatedFix(
                template_id="TPL-PW",
                category=IssueCategory.PASSWORD_ACCOUNT,
                score=0.94,
                body="Reset link sent.",
            ),
            now=NOW,
        ),
        AgentAction.ROUTE_WITH_CONTEXT: DecisionContext(
            ticket_id="E2E-ROUTE", extracted=fresh, now=NOW
        ),
    }

    # Keeps this test honest: every action except the dashboard aggregate must
    # appear above, so adding an action to the engine fails here until it is
    # covered.
    assert set(scenarios) == set(AgentAction) - {AgentAction.TREND_REPORTING}

    for expected_action, ctx in scenarios.items():
        outcome = decide(ctx)
        assert outcome.action is expected_action, (
            f"{ctx.ticket_id} chose {outcome.action.value}, expected {expected_action.value}"
        )
        trace_id = store.record(outcome, ctx.extracted)
        record = store.get(trace_id)
        assert record is not None
        assert record.action is expected_action
        assert len(record.factor_results) == len(DecisionFactor)

    assert store.ticket_ids_without_traces([c.ticket_id for c in scenarios.values()]) == []


def test_an_auditor_can_reconstruct_the_reasoning_months_later(store, extracted):
    """The scenario in the resume bullet: why was ticket X handled this way?"""
    ctx = DecisionContext(
        ticket_id="AUDIT-1",
        extracted=extracted.model_copy(update={"created_at": NOW - timedelta(minutes=5)}),
        kb_matches=[
            KBMatch(article_id="KB-311", score=0.91, excerpt="VPN drops on weak Wi-Fi"),
            KBMatch(article_id="KB-050", score=0.40, excerpt="Unrelated"),
        ],
        now=NOW,
    )
    store.record(decide(ctx), ctx.extracted)

    (record,) = store.for_ticket("AUDIT-1")

    # What was retrieved, including the candidate that lost.
    retrieved = {i["item_id"]: i["score"] for i in record.retrieved_context}
    assert retrieved["KB-311"] == pytest.approx(0.91)
    assert retrieved["KB-050"] == pytest.approx(0.40)

    # The confidence that drove it, and the rule that fired.
    assert record.confidence == pytest.approx(0.91)
    assert record.action is AgentAction.SELF_SERVICE_DEFLECTION
    assert "kb_similarity" in record.rationale
    assert "KB-311" in record.rationale

    # Every factor considered, including the seven that did not fire.
    evaluated = {f["factor"] for f in record.factor_results}
    assert evaluated == {f.value for f in DecisionFactor}

    # And the policy version that was in force.
    assert record.pipeline_version
    assert record.schema_version == 1


def test_degraded_decisions_are_marked_in_the_audit_record(store, extracted):
    """A decision made on partial evidence must not look like a clean one."""
    ctx = DecisionContext(
        ticket_id="AUDIT-DEGRADED",
        extracted=extracted.model_copy(update={"created_at": NOW - timedelta(minutes=5)}),
        now=NOW,
        degraded=True,
    )
    store.record(decide(ctx), ctx.extracted)

    (record,) = store.for_ticket("AUDIT-DEGRADED")
    assert record.fallback_used is True
    unevaluated = [f for f in record.factor_results if f["evidence"].startswith("Not evaluated")]
    assert unevaluated, "degraded retrieval should leave factors explicitly unevaluated"
