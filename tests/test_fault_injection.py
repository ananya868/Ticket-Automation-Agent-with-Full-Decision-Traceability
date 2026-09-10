"""Fault-injection suite: zero silent failures.

Every scenario breaks something on purpose: rate limits, timeouts, server
errors, dropped connections, rejected keys, refusals, malformed and oversized
output, both tiers down at once, a runaway spend, a retrieval outage, a flaky
or dead trace store, an unforeseen exception, an unparseable requester.

One invariant is checked for every scenario, and it is the whole point:

    the ticket ends with a decision recorded in the trace store and readable
    back, or processing raises UnloggedDecisionError so it cannot be acted on

Nothing else is acceptable. A ticket that disappears, or a decision made
without a record, fails the suite.

Runs against the real trace store (a throwaway schema), with scripted model
faults and a fake clock, so it is deterministic and never sleeps for real.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pytest

from tests.faults import (
    FakeClock,
    FlakyStore,
    Reply,
    ScriptedLLM,
    auth_rejected,
    connection_dropped,
    malformed,
    rate_limited,
    refused,
    server_error,
    timed_out,
)
from ticket_agent.config import get_settings
from ticket_agent.domain.enums import (
    AgentAction,
    IssueCategory,
    Language,
    ModelTier,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import ExtractedTicket, RawTicket
from ticket_agent.pipeline.extraction import TicketExtraction
from ticket_agent.pipeline.fallback import UNKNOWN_REQUESTER_ID
from ticket_agent.pipeline.process import ProcessingPath, ProcessResult, process_ticket
from ticket_agent.resilience.breaker import CircuitState
from ticket_agent.resilience.resilient_llm import ResilientLLM
from ticket_agent.traceability.store import TraceStore, UnloggedDecisionError

pytestmark = pytest.mark.integration

NOW = datetime(2026, 9, 10, 10, 0, tzinfo=UTC)
CHEAP = get_settings().model_cheap
PREMIUM = get_settings().model_premium
N = ProcessingPath

OK = TicketExtraction(
    category=IssueCategory.SOFTWARE_BUG,
    affected_system="Outlook",
    urgency=Urgency.NORMAL,
    summary="Outlook crashes when opening attachments.",
    first_occurrence_iso=None,
    error_code=None,
    symptom_keywords=["outlook", "crash", "attachment"],
    language=Language.EN,
    ambiguous=False,
)


def ext(**overrides) -> TicketExtraction:
    return OK.model_copy(update=overrides)


def times(n: int, factory) -> list:
    return [factory() for _ in range(n)]


@dataclass
class Run:
    ticket_id: str
    result: ProcessResult | None
    error: BaseException | None
    llm: ScriptedLLM
    resilient: ResilientLLM
    sleeps: list[float]
    store_sleeps: list[float]


@dataclass
class Scenario:
    name: str
    script: Callable[[], dict]
    expect_path: ProcessingPath | None = None
    expect_action: AgentAction | None = None
    body: str = "Outlook crashes whenever I open an attachment."
    requester: str = "anna.mueller@corp.de"
    ceiling: float | None = None
    store_failures: int = 0
    retrieval: Callable[[str, ExtractedTicket], object] | None = None
    expect_unlogged: bool = False
    checks: list[Callable[[Run], None]] = field(default_factory=list)


def execute(scenario: Scenario, store: TraceStore) -> Run:
    scripted = ScriptedLLM(scenario.script())
    sleeps: list[float] = []
    resilient = ResilientLLM(scripted, sleep=sleeps.append, clock=FakeClock(), rng=random.Random(0))
    store_sleeps: list[float] = []
    target = FlakyStore(store, scenario.store_failures) if scenario.store_failures else store
    ticket_id = f"FI-{scenario.name}-{uuid.uuid4().hex[:6]}"
    raw = RawTicket(
        ticket_id=ticket_id,
        body=scenario.body,
        requester_identity=scenario.requester,
        source_channel=SourceChannel.EMAIL,
        created_at=NOW - timedelta(minutes=5),
    )
    build = (lambda x: scenario.retrieval(ticket_id, x)) if scenario.retrieval else None
    result = error = None
    try:
        result = process_ticket(
            raw,
            llm=resilient,
            store=target,
            now=NOW,
            build_context=build,
            cost_ceiling_usd=scenario.ceiling,
            sleep=store_sleeps.append,
        )
    except UnloggedDecisionError as exc:
        error = exc
    return Run(ticket_id, result, error, scripted, resilient, sleeps, store_sleeps)


def retrieval_down(_ticket_id, _extracted):
    raise ConnectionError("qdrant unreachable")


SCENARIOS = [
    Scenario(
        "clean_ticket",
        lambda: {CHEAP: [Reply(OK)]},
        N.NORMAL,
        AgentAction.ROUTE_WITH_CONTEXT,
        checks=[lambda r: r.sleeps == [], lambda r: r.llm.calls_to(CHEAP) == 1],
    ),
    Scenario(
        "cheap_rate_limited_once",
        lambda: {CHEAP: [rate_limited(1.8), Reply(OK)]},
        N.NORMAL,
        checks=[
            lambda r: len(r.sleeps) == 1 and r.sleeps[0] >= 1.8,
            lambda r: r.result.extraction.model_tier is ModelTier.CHEAP,
            lambda r: r.resilient.retries == 1,
        ],
    ),
    Scenario(
        "cheap_timed_out_twice",
        lambda: {CHEAP: [timed_out(), timed_out(), Reply(OK)]},
        N.NORMAL,
        checks=[lambda r: len(r.sleeps) == 2],
    ),
    Scenario(
        "cheap_server_error",
        lambda: {CHEAP: [server_error(), Reply(OK)]},
        N.NORMAL,
        checks=[lambda r: r.result.extraction.model_tier is ModelTier.CHEAP],
    ),
    Scenario(
        "cheap_connection_dropped",
        lambda: {CHEAP: [connection_dropped(), Reply(OK)]},
        N.NORMAL,
    ),
    Scenario(
        "cheap_rate_limit_exhausted_escalates",
        lambda: {CHEAP: times(4, rate_limited), PREMIUM: [Reply(OK)]},
        N.NORMAL,
        checks=[
            lambda r: r.result.extraction.model_tier is ModelTier.PREMIUM,
            lambda r: r.result.extraction.escalated is True,
            lambda r: len(r.sleeps) == 3,
        ],
    ),
    Scenario(
        "cheap_auth_rejected_not_retried",
        lambda: {CHEAP: [auth_rejected()], PREMIUM: [Reply(OK)]},
        N.NORMAL,
        checks=[lambda r: r.sleeps == [], lambda r: r.llm.calls_to(CHEAP) == 1],
    ),
    Scenario(
        "cheap_malformed_output",
        lambda: {CHEAP: [malformed()], PREMIUM: [Reply(OK)]},
        N.NORMAL,
        checks=[lambda r: r.result.extraction.model_tier is ModelTier.PREMIUM],
    ),
    Scenario(
        "cheap_refused",
        lambda: {CHEAP: [refused()], PREMIUM: [Reply(OK)]},
        N.NORMAL,
    ),
    Scenario(
        "both_tiers_rate_limited",
        lambda: {CHEAP: times(4, rate_limited), PREMIUM: times(4, rate_limited)},
        N.FALLBACK,
        AgentAction.ROUTE_WITH_CONTEXT,
        checks=[lambda r: "extraction failed" in r.result.failure],
    ),
    Scenario(
        "both_tiers_hard_failure",
        lambda: {CHEAP: [auth_rejected()], PREMIUM: [auth_rejected()]},
        N.FALLBACK,
        AgentAction.ROUTE_WITH_CONTEXT,
        checks=[lambda r: r.sleeps == []],
    ),
    Scenario(
        "semantically_invalid_output",
        lambda: {CHEAP: [Reply(ext(summary="   "))]},
        N.FALLBACK,
        AgentAction.ROUTE_WITH_CONTEXT,
    ),
    Scenario(
        "oversized_output_is_truncated",
        lambda: {
            CHEAP: [Reply(ext(symptom_keywords=[f"k{i}" for i in range(20)], summary="x" * 600))]
        },
        N.NORMAL,
        checks=[
            lambda r: len(r.result.extracted.symptom_keywords) == 12,
            lambda r: len(r.result.extracted.summary) <= 400,
        ],
    ),
    Scenario(
        "blocking_ticket_keeps_urgency_when_premium_is_down",
        lambda: {CHEAP: [Reply(ext(urgency=Urgency.BLOCKING))], PREMIUM: times(4, rate_limited)},
        N.NORMAL,
        AgentAction.PRIORITY_ESCALATION,
        checks=[
            lambda r: r.result.extraction.escalation_failed is True,
            lambda r: "premium tier failed" in r.result.extraction.routing_reason,
        ],
    ),
    Scenario(
        "ambiguous_ticket_when_premium_is_down",
        lambda: {CHEAP: [Reply(ext(ambiguous=True))], PREMIUM: [auth_rejected()]},
        N.NORMAL,
        checks=[lambda r: r.result.extraction.escalation_failed is True],
    ),
    Scenario(
        "cost_ceiling_blocks_premium_escalation",
        lambda: {
            CHEAP: [Reply(ext(urgency=Urgency.BLOCKING), input_tokens=800_000)],
            PREMIUM: [Reply(OK)],
        },
        N.COST_CEILING,
        AgentAction.ROUTE_WITH_CONTEXT,
        ceiling=0.01,
        checks=[
            lambda r: r.llm.calls_to(PREMIUM) == 0,
            lambda r: r.result.outcome.cost_ceiling_hit is True,
            lambda r: r.result.outcome.cost_usd > 0.01,
        ],
    ),
    Scenario(
        "cost_ceiling_blocks_the_first_call",
        lambda: {CHEAP: [Reply(OK)]},
        N.COST_CEILING,
        AgentAction.ROUTE_WITH_CONTEXT,
        ceiling=1e-7,
        checks=[lambda r: r.llm.calls == [], lambda r: r.result.outcome.cost_usd == 0.0],
    ),
    Scenario(
        "retrieval_outage_degrades_the_decision",
        lambda: {CHEAP: [Reply(OK)]},
        N.DEGRADED,
        retrieval=retrieval_down,
        checks=[
            lambda r: r.result.outcome.fallback_used is True,
            lambda r: any(
                f.evidence.startswith("Not evaluated") for f in r.result.outcome.factor_results
            ),
            lambda r: "qdrant unreachable" in r.result.failure,
        ],
    ),
    Scenario(
        "trace_store_blip_is_retried",
        lambda: {CHEAP: [Reply(OK)]},
        N.NORMAL,
        store_failures=1,
        checks=[lambda r: len(r.store_sleeps) == 1],
    ),
    Scenario(
        "trace_store_down_refuses_to_act",
        lambda: {CHEAP: [Reply(OK)]},
        store_failures=99,
        expect_unlogged=True,
    ),
    Scenario(
        "unexpected_exception_from_model_client",
        lambda: {CHEAP: [KeyError("choices")]},
        N.FALLBACK,
        AgentAction.ROUTE_WITH_CONTEXT,
        checks=[lambda r: "KeyError" in r.result.failure],
    ),
    Scenario(
        "unparseable_requester_identity",
        lambda: {CHEAP: [Reply(OK)]},
        N.FALLBACK,
        AgentAction.ROUTE_WITH_CONTEXT,
        requester="!!!",
        checks=[lambda r: r.result.extracted.requester_id == UNKNOWN_REQUESTER_ID],
    ),
    Scenario(
        "german_ticket_falls_back_in_german",
        lambda: {CHEAP: [auth_rejected()], PREMIUM: [auth_rejected()]},
        N.FALLBACK,
        body="Mein Outlook stürzt ab, ich kann nicht arbeiten, bitte helfen.",
        checks=[lambda r: r.result.extracted.language is Language.DE],
    ),
]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_no_silent_failure(scenario: Scenario, store: TraceStore):
    run = execute(scenario, store)

    if scenario.expect_unlogged:
        # The only acceptable way to end without a record: loudly.
        assert isinstance(run.error, UnloggedDecisionError)
        assert run.result is None
        assert store.for_ticket(run.ticket_id) == []
    else:
        assert run.error is None, f"unexpected escalation: {run.error}"
        result = run.result
        record = store.get(result.trace_id)
        assert record is not None, "decision returned without a trace record"
        assert record.ticket_id == result.ticket_id
        assert record.action is result.outcome.action
        assert len(record.factor_results) == 8
        assert result.path is scenario.expect_path
        if scenario.expect_action is not None:
            assert result.outcome.action is scenario.expect_action
        if result.path is not ProcessingPath.NORMAL:
            # Degraded and fallback decisions must be marked as such in the
            # record, and must say what went wrong.
            assert record.fallback_used or record.cost_ceiling_hit
            assert result.failure

    for i, check in enumerate(scenario.checks):
        assert check(run), f"{scenario.name}: check #{i + 1} failed"


def test_scenarios_have_unique_names():
    names = [s.name for s in SCENARIOS]
    assert len(names) == len(set(names))


class TestCircuitBreakerAcrossTickets:
    """An outage spanning several tickets, which a single-ticket test cannot show."""

    def _process(self, resilient, store, n):
        return process_ticket(
            RawTicket(
                ticket_id=f"FI-breaker-{n}-{uuid.uuid4().hex[:6]}",
                body="Outlook crashes whenever I open an attachment.",
                requester_identity="anna.mueller@corp.de",
                source_channel=SourceChannel.EMAIL,
                created_at=NOW - timedelta(minutes=5),
            ),
            llm=resilient,
            store=store,
            now=NOW,
        )

    def test_breaker_trips_and_later_tickets_skip_the_dead_tier_instantly(self, store):
        scripted = ScriptedLLM(
            {CHEAP: times(12, rate_limited), PREMIUM: times(4, lambda: Reply(OK))}
        )
        sleeps: list[float] = []
        resilient = ResilientLLM(
            scripted,
            failure_threshold=3,
            sleep=sleeps.append,
            clock=FakeClock(),
            rng=random.Random(0),
        )

        for n in range(3):
            assert self._process(resilient, store, n).path is ProcessingPath.NORMAL
        assert resilient.breaker_for(CHEAP).state is CircuitState.OPEN

        sleeps_before, cheap_calls_before = len(sleeps), scripted.calls_to(CHEAP)
        result = self._process(resilient, store, 3)

        assert result.path is ProcessingPath.NORMAL
        assert result.extraction.model_tier is ModelTier.PREMIUM
        # No backoff and no call to the dead tier: the fourth ticket did not
        # spend 30 seconds rediscovering the outage.
        assert len(sleeps) == sleeps_before
        assert scripted.calls_to(CHEAP) == cheap_calls_before
        assert resilient.fast_failures == 1

    def test_breaker_recovers_once_the_tier_is_back(self, store):
        clock = FakeClock()
        scripted = ScriptedLLM(
            {CHEAP: [*times(12, rate_limited), Reply(OK)], PREMIUM: times(3, lambda: Reply(OK))}
        )
        resilient = ResilientLLM(
            scripted, failure_threshold=3, reset_timeout=30.0, sleep=lambda _: None, clock=clock
        )
        for n in range(3):
            self._process(resilient, store, n)
        assert resilient.breaker_for(CHEAP).state is CircuitState.OPEN

        clock.t = 31.0
        assert resilient.breaker_for(CHEAP).state is CircuitState.HALF_OPEN
        result = self._process(resilient, store, 99)

        assert result.extraction.model_tier is ModelTier.CHEAP
        assert resilient.breaker_for(CHEAP).state is CircuitState.CLOSED
