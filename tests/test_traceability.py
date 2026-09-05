"""Traceability store tests.

Marked `integration` because they run against the compose Postgres. They use a
throwaway schema-per-run so repeated runs stay isolated.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, text

from ticket_agent.config import get_settings
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.enums import AgentAction, DecisionFactor
from ticket_agent.domain.ticket import ExtractedTicket
from ticket_agent.traceability.store import (
    IncompleteDecisionError,
    TraceStore,
    UnloggedDecisionError,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def store() -> TraceStore:
    """A store bound to a temporary schema, dropped when the module finishes."""
    schema = f"test_trace_{uuid.uuid4().hex[:8]}"
    url = get_settings().trace_db_url
    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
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
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    engine.dispose()


class TestRecording:
    def test_record_returns_a_trace_id(self, store, outcome, extracted):
        trace_id = store.record(outcome, extracted)
        assert uuid.UUID(trace_id)

    def test_recorded_decision_round_trips_with_full_lineage(self, store, outcome, extracted):
        trace_id = store.record(outcome, extracted)
        record = store.get(trace_id)

        assert record is not None
        assert record.ticket_id == outcome.ticket_id
        assert record.action is AgentAction.ROUTE_WITH_CONTEXT
        assert record.confidence == pytest.approx(outcome.confidence)
        assert record.rationale == outcome.rationale

        # The three things Article 50 traceability requires: what was
        # retrieved, the confidence, and the rationale.
        assert record.retrieved_context[0]["item_id"] == "KB-311"
        assert record.retrieved_context[0]["score"] == pytest.approx(0.71)
        assert len(record.factor_results) == len(DecisionFactor)
        assert record.extracted_fields["affected_system"] == "VPN"

    def test_non_triggered_factors_are_retained(self, store, outcome, extracted):
        """An auditor must see what was considered and rejected, not only what fired."""
        record = store.get(store.record(outcome, extracted))
        not_triggered = [f for f in record.factor_results if not f["triggered"]]
        assert len(not_triggered) == len(DecisionFactor) - 1

    def test_cost_attribution_is_persisted(self, store, outcome, extracted):
        record = store.get(store.record(outcome, extracted))
        assert record.model_tier == "cheap"
        assert record.model_name == "gpt-4o-mini"
        assert record.cost_usd == pytest.approx(0.00021)

    def test_degraded_paths_are_visible(self, store, outcome, extracted):
        degraded = outcome.model_copy(
            update={"ticket_id": "TCK-DEGRADED", "fallback_used": True, "cost_ceiling_hit": True}
        )
        record = store.get(store.record(degraded, extracted))
        assert record.fallback_used is True
        assert record.cost_ceiling_hit is True

    def test_incomplete_decision_is_refused(self, store, outcome, extracted):
        partial = outcome.model_copy(update={"factor_results": outcome.factor_results[:3]})
        with pytest.raises(IncompleteDecisionError):
            store.record(partial, extracted)

    def test_write_failure_raises_unlogged_decision_error(self, outcome, extracted):
        """A store that cannot write must fail loudly, never silently drop."""
        # connect_timeout is explicit: psycopg's default blocks for roughly two
        # minutes on an unreachable host, which is also why the resilience layer
        # must set timeouts rather than inherit driver defaults.
        broken = TraceStore(
            engine=create_engine(
                "postgresql+psycopg://x:x@127.0.0.1:1/none",
                connect_args={"connect_timeout": 1},
            )
        )
        with pytest.raises(UnloggedDecisionError):
            broken.record(outcome, extracted)


class TestAuditQueries:
    def test_for_ticket_returns_newest_first(self, store, outcome, extracted):
        ticket_id = f"TCK-{uuid.uuid4().hex[:6]}"
        first = outcome.model_copy(update={"ticket_id": ticket_id})
        store.record(first, extracted)
        time.sleep(0.01)
        store.record(
            first.model_copy(update={"action": AgentAction.PRIORITY_ESCALATION}),
            extracted,
        )

        records = store.for_ticket(ticket_id)
        assert len(records) == 2
        assert records[0].action is AgentAction.PRIORITY_ESCALATION

    def test_query_filters_by_action(self, store, outcome, extracted):
        store.record(
            outcome.model_copy(update={"ticket_id": "TCK-AR", "action": AgentAction.AUTO_RESOLVE}),
            extracted,
        )
        results = store.query(action=AgentAction.AUTO_RESOLVE, limit=50)
        assert results
        assert all(r.action is AgentAction.AUTO_RESOLVE for r in results)

    def test_query_filters_by_time_window(self, store, outcome, extracted):
        store.record(outcome.model_copy(update={"ticket_id": "TCK-TIME"}), extracted)
        future = datetime.now(UTC) + timedelta(minutes=5)
        assert store.query(since=future) == []
        assert store.query(since=datetime.now(UTC) - timedelta(minutes=5))

    def test_unknown_trace_id_returns_none(self, store):
        assert store.get(str(uuid.uuid4())) is None


class TestZeroUnloggedDecisions:
    def test_gap_detection_finds_tickets_without_traces(
        self, store, outcome: DecisionOutcome, extracted: ExtractedTicket
    ):
        """This is how the eval run proves the claim instead of asserting it."""
        logged = f"TCK-{uuid.uuid4().hex[:6]}"
        missing = f"TCK-{uuid.uuid4().hex[:6]}"
        store.record(outcome.model_copy(update={"ticket_id": logged}), extracted)

        gaps = store.ticket_ids_without_traces([logged, missing])
        assert gaps == [missing]

    def test_no_gaps_when_every_ticket_logged(self, store, outcome, extracted):
        ids = [f"TCK-{uuid.uuid4().hex[:6]}" for _ in range(3)]
        for ticket_id in ids:
            store.record(outcome.model_copy(update={"ticket_id": ticket_id}), extracted)
        assert store.ticket_ids_without_traces(ids) == []

    def test_empty_input_is_handled(self, store):
        assert store.ticket_ids_without_traces([]) == []


class TestRetrievalLatency:
    def test_audit_lookup_latency_is_measured_not_assumed(self, store, outcome, extracted):
        """Times the primary audit query so the resume number comes from a real run.

        No threshold is asserted here. The reported figure comes from the
        evaluation harness over the full golden set, not from this smoke test.
        """
        ticket_id = f"TCK-{uuid.uuid4().hex[:6]}"
        store.record(outcome.model_copy(update={"ticket_id": ticket_id}), extracted)

        samples = []
        for _ in range(20):
            start = time.perf_counter()
            store.for_ticket(ticket_id)
            samples.append((time.perf_counter() - start) * 1000)

        median = sorted(samples)[len(samples) // 2]
        print(f"\naudit lookup median: {median:.2f} ms over {len(samples)} samples")
        assert median > 0
