"""Process one ticket end to end, with the guarantee that makes it auditable.

`process_ticket` has exactly two outcomes:

1. it returns a `ProcessResult` whose decision is already written to the trace
   store, or
2. it raises `UnloggedDecisionError`, and the ticket must not be acted on.

There is no third outcome. Every failure between receiving a ticket and
recording its decision is caught and turned into an explicit, recorded path:

* model trouble on one tier: escalate to the other (inside extraction)
* model trouble on both tiers, or unusable output: route to a human
* per-ticket cost ceiling reached: stop spending, route to a human
* retrieval unavailable: decide on degraded evidence, marked as such
* trace store briefly unavailable: retry the write
* trace store down: raise, because a decision that cannot be logged is not
  allowed to happen

The work itself lives in the four-node graph in `ticket_agent.graph.pipeline`.
This function assembles the dependencies, runs the graph, and presents the
result. Keeping one implementation matters: the fault-injection suite calls
this, so it exercises the graph rather than a parallel copy that could drift.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from ticket_agent.actions.executors import ActionExecutor, ActionResult
from ticket_agent.cache.semantic import SemanticCache
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.ticket import ExtractedTicket, RawTicket
from ticket_agent.graph.pipeline import STORE_RETRY, ContextBuilder, Deps, run_graph
from ticket_agent.llm.client import StructuredLLM
from ticket_agent.llm.router import ModelRouter
from ticket_agent.observability.langfuse import Tracer
from ticket_agent.pipeline.extraction import ExtractionOutcome
from ticket_agent.resilience.retry import RetryPolicy
from ticket_agent.traceability.executions import ExecutionStore
from ticket_agent.traceability.store import TraceStore

__all__ = [
    "STORE_RETRY",
    "ContextBuilder",
    "ProcessResult",
    "ProcessingPath",
    "process_ticket",
]


class ProcessingPath(StrEnum):
    NORMAL = "normal"
    #: Decided, but retrieval was unavailable, so some factors went unevaluated.
    DEGRADED = "degraded"
    #: Extraction or decision failed. Routed to a human with the raw text.
    FALLBACK = "fallback"
    #: Stopped before spending past the per-ticket ceiling. Routed to a human.
    COST_CEILING = "cost_ceiling"


@dataclass(frozen=True)
class ProcessResult:
    ticket_id: str
    path: ProcessingPath
    outcome: DecisionOutcome
    extracted: ExtractedTicket
    trace_id: str
    extraction: ExtractionOutcome | None
    failure: str | None
    #: Present only when an action executor was supplied. The evaluation runs
    #: without one: they measure decisions, and firing side effects for 60
    #: synthetic tickets would be noise.
    action_result: ActionResult | None = None
    execution_id: str | None = None


def process_ticket(
    raw: RawTicket,
    *,
    llm: StructuredLLM,
    store: TraceStore,
    now: datetime,
    build_context: ContextBuilder | None = None,
    router: ModelRouter | None = None,
    cost_ceiling_usd: float | None = None,
    force_baseline: bool = False,
    cache: SemanticCache | None = None,
    executor: ActionExecutor | None = None,
    executions: ExecutionStore | None = None,
    tracer: Tracer | None = None,
    store_retry: RetryPolicy = STORE_RETRY,
    sleep: Callable[[float], None] = time.sleep,
) -> ProcessResult:
    deps = Deps(
        llm=llm,
        store=store,
        now=now,
        build_context=build_context,
        router=router,
        cost_ceiling_usd=cost_ceiling_usd,
        force_baseline=force_baseline,
        cache=cache,
        executor=executor,
        executions=executions,
        tracer=tracer,
        store_retry=store_retry,
        sleep=sleep,
    )
    state = run_graph(raw, deps)
    return ProcessResult(
        ticket_id=raw.ticket_id,
        path=ProcessingPath(state["path"]),
        outcome=state["outcome"],
        extracted=state["extracted"],
        trace_id=state["trace_id"],
        extraction=state.get("extraction"),
        failure=state.get("failure"),
        action_result=state.get("action_result"),
        execution_id=state.get("execution_id"),
    )
