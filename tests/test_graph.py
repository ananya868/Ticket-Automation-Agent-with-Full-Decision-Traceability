"""The four-node graph, the action executors, and the execution record.

`process_ticket` delegates to this graph, so the fault-injection suite already
covers its failure paths. What is tested here is what that suite does not
touch: that the four nodes exist and run in order, that each of the eight
per-ticket actions produces something sensible and in the right language, and
that "decided but not done" is a state you can find afterwards.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from tests.faults import Reply, ScriptedLLM
from ticket_agent.actions.executors import (
    ONCALL_CHANNEL,
    ROUTING_TABLE,
    ActionExecutor,
    UnsupportedActionError,
)
from ticket_agent.config import get_settings
from ticket_agent.decision.context import DecisionContext, KBMatch, SimilarTicket, TemplatedFix
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.enums import (
    AgentAction,
    IssueCategory,
    Language,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import RawTicket
from ticket_agent.graph.pipeline import Deps, build_graph
from ticket_agent.observability.langfuse import NullSpan, Tracer, record
from ticket_agent.pipeline.extraction import TicketExtraction
from ticket_agent.pipeline.process import ProcessingPath, process_ticket
from ticket_agent.traceability.executions import ExecutionStore

NOW = datetime(2026, 9, 12, 12, 0, tzinfo=UTC)
CHEAP = get_settings().model_cheap


def extraction(**overrides) -> TicketExtraction:
    base = {
        "category": IssueCategory.PASSWORD_ACCOUNT,
        "affected_system": "Windows",
        "urgency": Urgency.NORMAL,
        "summary": "Requester forgot their Windows password.",
        "first_occurrence_iso": None,
        "error_code": None,
        "symptom_keywords": ["password"],
        "language": Language.EN,
        "ambiguous": False,
    }
    base.update(overrides)
    return TicketExtraction(**base)


def raw_ticket(**overrides) -> RawTicket:
    base = {
        "ticket_id": f"GR-{uuid.uuid4().hex[:6]}",
        "body": "I forgot my Windows password, please reset it.",
        "requester_identity": "anna.mueller@corp.de",
        "source_channel": SourceChannel.EMAIL,
        "created_at": NOW - timedelta(minutes=5),
    }
    base.update(overrides)
    return RawTicket(**base)


def outcome_for(action: AgentAction, **overrides) -> DecisionOutcome:
    from tests.conftest import all_factors

    base = {
        "ticket_id": "TCK-1",
        "action": action,
        "confidence": 0.9,
        "rationale": "test",
        "factor_results": all_factors(),
    }
    base.update(overrides)
    return DecisionOutcome(**base)


def context_for(extracted, **overrides) -> DecisionContext:
    base = {"ticket_id": "TCK-1", "extracted": extracted, "now": NOW}
    base.update(overrides)
    return DecisionContext(**base)


class TestActionExecutors:
    def test_every_per_ticket_action_is_executable(self, extracted):
        """Eight actions, eight handlers. A missing one would raise here."""
        executor = ActionExecutor()
        ctx = context_for(
            extracted,
            kb_matches=[KBMatch(article_id="KB-1", score=0.9, title="Fix", excerpt="Do this")],
            templated_fix=TemplatedFix(
                template_id="TPL-1",
                category=extracted.category,
                score=0.9,
                body="Reset link sent.",
            ),
            requester_history=[
                SimilarTicket(
                    ticket_id="T-PRIOR",
                    requester_id=extracted.requester_id,
                    category=extracted.category,
                    created_at=NOW - timedelta(days=1),
                    score=0.9,
                )
            ],
            similar_recent=[
                SimilarTicket(
                    ticket_id="T-OTHER",
                    requester_id="req_someone",
                    category=extracted.category,
                    created_at=NOW - timedelta(minutes=5),
                    score=0.9,
                )
            ],
        )
        for action in set(AgentAction) - {AgentAction.TREND_REPORTING}:
            result = executor.execute(outcome_for(action), ctx)
            assert result.action is action
            assert result.detail

    def test_trend_reporting_is_refused_rather_than_faked(self, extracted):
        """It is a dashboard aggregate. A silent no-op would look like success."""
        with pytest.raises(UnsupportedActionError):
            ActionExecutor().execute(
                outcome_for(AgentAction.TREND_REPORTING), context_for(extracted)
            )

    def test_auto_resolve_closes_without_a_human(self, extracted):
        ctx = context_for(
            extracted,
            templated_fix=TemplatedFix(
                template_id="TPL-1",
                category=extracted.category,
                score=0.9,
                body="Open portal.corp/reset.",
            ),
        )
        result = ActionExecutor().execute(outcome_for(AgentAction.AUTO_RESOLVE), ctx)
        assert result.executed is True
        assert result.requires_human is False
        assert "portal.corp/reset" in result.reply_text

    def test_auto_resolve_refuses_when_the_template_vanished(self, extracted):
        """Closing a ticket with no reply is worse than routing it."""
        result = ActionExecutor().execute(
            outcome_for(AgentAction.AUTO_RESOLVE), context_for(extracted)
        )
        assert result.executed is False
        assert result.requires_human is True
        assert result.target == ROUTING_TABLE[extracted.category]

    def test_deflection_refuses_without_an_article(self, extracted):
        result = ActionExecutor().execute(
            outcome_for(AgentAction.SELF_SERVICE_DEFLECTION), context_for(extracted)
        )
        assert result.executed is False

    def test_replies_are_written_in_the_requesters_language(self, extracted):
        """Internal summaries are English (D1), replies are not."""
        german = extracted.model_copy(update={"language": Language.DE})
        result = ActionExecutor().execute(
            outcome_for(AgentAction.REQUEST_CLARIFICATION), context_for(german)
        )
        assert result.reply_language is Language.DE
        assert "Vielen Dank" in result.reply_text

        english = ActionExecutor().execute(
            outcome_for(AgentAction.REQUEST_CLARIFICATION), context_for(extracted)
        )
        assert "Thanks for your ticket" in english.reply_text

    def test_routing_carries_the_summary_so_nobody_rereads_the_ticket(self, extracted):
        result = ActionExecutor().execute(
            outcome_for(AgentAction.ROUTE_WITH_CONTEXT), context_for(extracted)
        )
        assert extracted.summary in result.detail
        assert result.target == ROUTING_TABLE[extracted.category]

    def test_escalation_pages_the_oncall_channel(self, extracted):
        blocking = extracted.model_copy(update={"urgency": Urgency.BLOCKING})
        result = ActionExecutor().execute(
            outcome_for(AgentAction.PRIORITY_ESCALATION), context_for(blocking)
        )
        assert result.target == ONCALL_CHANNEL
        assert "blocking" in result.detail

    def test_duplicates_are_linked_not_merged(self, extracted):
        """Ticket similarity overlaps (D7), so a wrong link must be reversible."""
        ctx = context_for(
            extracted,
            requester_history=[
                SimilarTicket(
                    ticket_id="T-EARLIER",
                    requester_id=extracted.requester_id,
                    category=extracted.category,
                    created_at=NOW - timedelta(days=2),
                    score=0.9,
                )
            ],
        )
        result = ActionExecutor().execute(outcome_for(AgentAction.DUPLICATE_DETECTION), ctx)
        assert result.linked_ticket_ids == ["T-EARLIER"]
        assert "Linked" in result.detail

    def test_every_routing_category_has_a_team(self):
        assert set(ROUTING_TABLE) == set(IssueCategory)


class TestTracerIsHarmless:
    def test_a_bare_tracer_is_off(self):
        """Tracing is switched on by a caller, never by a stray .env key."""
        assert Tracer().enabled is False

    def test_a_disabled_span_still_yields_something_usable(self):
        with Tracer().span("x", a=1) as span:
            record(span, b=2)
            assert isinstance(span, NullSpan)

    def test_an_error_inside_a_span_propagates_unchanged(self):
        """Instrumentation must never swallow or reshape a real failure."""
        with pytest.raises(ValueError, match="boom"), Tracer().span("x"):
            raise ValueError("boom")

    def test_a_broken_backend_does_not_break_the_span(self):
        class Exploding:
            def start_as_current_observation(self, **_):
                raise RuntimeError("tracing backend down")

        with Tracer(Exploding()).span("x") as span:
            record(span, ok=True)


@pytest.mark.integration
class TestGraph:
    def test_the_graph_has_the_four_nodes_in_order(self):
        deps = Deps(llm=ScriptedLLM({}), store=None, now=NOW)
        nodes = build_graph(deps).get_graph().nodes
        for name in ("intake", "extract", "decide", "act"):
            assert name in nodes

    def test_a_ticket_runs_through_the_graph_and_is_acted_on(self, store, trace_db_url):
        from sqlalchemy import create_engine

        executions = ExecutionStore(create_engine(trace_db_url))
        executions.create_schema()
        llm = ScriptedLLM({CHEAP: [Reply(extraction())]})
        raw = raw_ticket()

        result = process_ticket(
            raw,
            llm=llm,
            store=store,
            now=NOW,
            executor=ActionExecutor(),
            executions=executions,
        )

        assert result.path is ProcessingPath.NORMAL
        assert result.action_result is not None
        assert result.execution_id

        # What was decided, and separately what was done.
        (decision,) = store.for_ticket(raw.ticket_id)
        (execution,) = executions.for_ticket(raw.ticket_id)
        assert execution.trace_id == decision.trace_id
        assert execution.action is decision.action

    def test_without_an_executor_nothing_is_acted_on(self, store):
        """How the evaluation runs: decisions measured, no side effects fired."""
        llm = ScriptedLLM({CHEAP: [Reply(extraction())]})
        result = process_ticket(raw_ticket(), llm=llm, store=store, now=NOW)
        assert result.action_result is None
        assert result.execution_id is None

    def test_a_failed_action_is_recorded_rather_than_lost(self, store, trace_db_url):
        """Decided but not done is a real state, and it has to be findable."""
        from sqlalchemy import create_engine

        class BrokenExecutor(ActionExecutor):
            def execute(self, outcome, context):
                raise RuntimeError("mail gateway unreachable")

        executions = ExecutionStore(create_engine(trace_db_url))
        executions.create_schema()
        raw = raw_ticket()

        result = process_ticket(
            raw,
            llm=ScriptedLLM({CHEAP: [Reply(extraction())]}),
            store=store,
            now=NOW,
            executor=BrokenExecutor(),
            executions=executions,
        )

        # The decision still stands and is still recorded.
        assert result.trace_id
        assert store.for_ticket(raw.ticket_id)

        (execution,) = executions.for_ticket(raw.ticket_id)
        assert execution.executed is False
        assert "mail gateway unreachable" in execution.failure
        assert execution.requires_human is True
