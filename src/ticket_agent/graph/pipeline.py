"""The four-node LangGraph pipeline.

    intake -> extract -> decide -> act

This is the single implementation of how a ticket is processed.
`process_ticket` delegates to it, so the fault-injection suite exercises the
graph rather than a parallel copy that could drift from it.

What each node is for:

* **intake** takes the raw ticket, checks it is processable at all, and fixes
  the clock for the run. Classification is not a separate model call: the
  extraction call returns the category along with the other fields, because
  two calls would double the cost of every ticket to fill in a box on an
  architecture diagram. Recorded in docs/DECISIONS.md D9.
* **extract** reads the text into the 12 fields, with tier routing, the cost
  ceiling and the semantic cache.
* **decide** gathers evidence, evaluates the 8 factors, and writes the audit
  record. Nothing may act on a ticket whose decision is not recorded, so the
  write happens here and not in the action node.
* **act** carries the decision out and records what happened, separately from
  what was decided.

Each node reports to Langfuse when it is configured, and works identically
when it is not.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from ticket_agent.actions.executors import ActionExecutor, ActionResult
from ticket_agent.cache.semantic import SemanticCache
from ticket_agent.config import get_settings
from ticket_agent.decision.context import DecisionContext
from ticket_agent.decision.engine import decide
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.ticket import ExtractedTicket, RawTicket
from ticket_agent.llm.client import LLMCallError, StructuredLLM
from ticket_agent.llm.router import ModelRouter
from ticket_agent.observability.langfuse import Tracer, record
from ticket_agent.pipeline.extraction import ExtractionOutcome, extract
from ticket_agent.pipeline.fallback import fallback_decision, fallback_extraction
from ticket_agent.resilience.budget import CostBudget, CostCeilingExceeded
from ticket_agent.resilience.retry import RetryPolicy, retry_call
from ticket_agent.traceability.executions import ExecutionStore
from ticket_agent.traceability.store import TraceStore, UnloggedDecisionError

#: Short and bounded. A trace write that cannot succeed within a few seconds
#: is an outage, and the right response is to stop, not to keep a ticket
#: hanging.
STORE_RETRY = RetryPolicy(max_attempts=3, base_delay=0.2, max_delay=2.0, max_total_delay=5.0)

ContextBuilder = Callable[[ExtractedTicket], DecisionContext]


class Deps:
    """Everything the nodes need, assembled once per run.

    A plain object rather than graph state: these are collaborators, not data
    about the ticket, and putting a database connection into graph state would
    make the state impossible to serialise or inspect.
    """

    def __init__(
        self,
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
    ) -> None:
        self.llm = llm
        self.store = store
        self.now = now
        self.build_context = build_context
        self.router = router
        self.cost_ceiling_usd = cost_ceiling_usd
        self.force_baseline = force_baseline
        self.cache = cache
        self.executor = executor
        self.executions = executions
        # A bare Tracer does nothing. Tracing is switched on by the caller
        # (see scripts/run_eval.py), never by a library reading a .env file.
        self.tracer = tracer or Tracer()
        self.store_retry = store_retry
        self.sleep = sleep


class State(TypedDict, total=False):
    raw: RawTicket
    budget: CostBudget
    path: str
    failure: str | None
    extraction: ExtractionOutcome | None
    extracted: ExtractedTicket
    context: DecisionContext
    outcome: DecisionOutcome
    trace_id: str
    action_result: ActionResult | None
    execution_id: str | None


def intake_node(state: State, deps: Deps) -> dict[str, Any]:
    """Accept the ticket and set up the budget for it."""
    raw = state["raw"]
    with deps.tracer.span("intake", ticket_id=raw.ticket_id, channel=raw.source_channel.value):
        ceiling = (
            deps.cost_ceiling_usd
            if deps.cost_ceiling_usd is not None
            else get_settings().per_ticket_cost_ceiling_usd
        )
        return {"budget": CostBudget(ceiling), "path": "normal", "failure": None}


def extract_node(state: State, deps: Deps) -> dict[str, Any]:
    """Read the ticket. Every failure here ends in a recorded fallback."""
    raw = state["raw"]
    with deps.tracer.span("extract", ticket_id=raw.ticket_id) as span:
        try:
            extraction = extract(
                raw,
                deps.llm,
                deps.router,
                force_baseline=deps.force_baseline,
                budget=state["budget"],
                cache=deps.cache,
            )
        except CostCeilingExceeded as exc:
            record(span, path="cost_ceiling", failure=str(exc))
            return {"path": "cost_ceiling", "failure": str(exc), "extraction": None}
        except (LLMCallError, ValidationError) as exc:
            record(span, path="fallback", failure=str(exc))
            return {"path": "fallback", "failure": f"extraction failed: {exc}", "extraction": None}
        except Exception as exc:
            # Last line of defence: an unforeseen error still ends in a
            # recorded, human-routed decision naming the error.
            failure = f"unexpected extraction error: {type(exc).__name__}: {exc}"
            record(span, path="fallback", failure=failure)
            return {"path": "fallback", "failure": failure, "extraction": None}

        record(
            span,
            tier=extraction.model_tier.value,
            from_cache=extraction.from_cache,
            cost_usd=extraction.cost_usd,
            attempts=extraction.attempts,
            category=extraction.extracted.category.value,
        )
        return {"extraction": extraction, "extracted": extraction.extracted}


def decide_node(state: State, deps: Deps) -> dict[str, Any]:
    """Gather evidence, evaluate the factors, and record the decision.

    The trace write lives here because nothing may act on a ticket whose
    decision is not recorded. If the write fails, the exception propagates and
    the action node never runs.
    """
    raw = state["raw"]
    extraction = state.get("extraction")
    path = state.get("path", "normal")
    failure = state.get("failure")

    with deps.tracer.span("decide", ticket_id=raw.ticket_id) as span:
        if extraction is None:
            extracted = fallback_extraction(raw)
            outcome = fallback_decision(
                raw.ticket_id,
                reason=failure or "extraction produced no result",
                cost_ceiling_hit=path == "cost_ceiling",
                cost_usd=state["budget"].spent_usd,
            )
            context = DecisionContext(
                ticket_id=raw.ticket_id, extracted=extracted, now=deps.now, degraded=True
            )
        else:
            extracted = extraction.extracted
            try:
                context = (
                    deps.build_context(extracted)
                    if deps.build_context is not None
                    else DecisionContext(ticket_id=raw.ticket_id, extracted=extracted, now=deps.now)
                )
            except Exception as exc:
                # Retrieval being down degrades the decision, it does not stop it.
                path = "degraded"
                failure = f"retrieval failed: {type(exc).__name__}: {exc}"
                context = DecisionContext(
                    ticket_id=raw.ticket_id, extracted=extracted, now=deps.now, degraded=True
                )

            try:
                outcome = decide(context)
            except Exception as exc:
                path = "fallback"
                failure = f"decision failed: {type(exc).__name__}: {exc}"
                outcome = fallback_decision(
                    raw.ticket_id, reason=failure, cost_usd=state["budget"].spent_usd
                )
            else:
                outcome = outcome.model_copy(
                    update={
                        "model_tier": extraction.model_tier,
                        "model_name": extraction.model_name,
                        "input_tokens": extraction.input_tokens,
                        "output_tokens": extraction.output_tokens,
                        "cost_usd": extraction.cost_usd,
                        "latency_ms": extraction.latency_ms,
                    }
                )

        trace_id = retry_call(
            lambda: deps.store.record(outcome, extracted),
            policy=deps.store_retry,
            is_retryable=lambda e: isinstance(e, UnloggedDecisionError),
            sleep=deps.sleep,
        )
        record(
            span,
            action=outcome.action.value,
            confidence=outcome.confidence,
            trace_id=trace_id,
            path=path,
            triggered=[f.value for f in outcome.triggered_factors],
        )
        return {
            "extracted": extracted,
            "context": context,
            "outcome": outcome,
            "trace_id": trace_id,
            "path": path,
            "failure": failure,
        }


def act_node(state: State, deps: Deps) -> dict[str, Any]:
    """Carry the decision out, and record what happened.

    Skipped entirely when no executor is configured, which is how the
    evaluation runs: it measures decisions, and firing side effects for 60
    synthetic tickets would be noise at best.
    """
    if deps.executor is None:
        return {"action_result": None, "execution_id": None}

    raw = state["raw"]
    outcome = state["outcome"]
    with deps.tracer.span("act", ticket_id=raw.ticket_id, action=outcome.action.value) as span:
        result: ActionResult | None = None
        failure: str | None = None
        try:
            result = deps.executor.execute(outcome, state["context"])
        except Exception as exc:
            # A decision that could not be carried out is a real state, and it
            # has to be visible rather than swallowed.
            failure = f"{type(exc).__name__}: {exc}"

        execution_id = None
        if deps.executions is not None:
            execution_id = deps.executions.record(
                trace_id=state["trace_id"],
                ticket_id=raw.ticket_id,
                result=result,
                action=outcome.action,
                failure=failure,
            )
        record(
            span,
            executed=bool(result and result.executed),
            target=result.target if result else None,
            failure=failure,
        )
        return {"action_result": result, "execution_id": execution_id}


def build_graph(deps: Deps):
    """Wire the four nodes into a compiled graph.

    The path is linear on purpose. Failures are handled inside nodes and
    carried in the state, rather than branching to error nodes: every ticket
    takes the same four steps, which is what makes "every ticket has a trace"
    simple to state and simple to check.
    """
    graph = StateGraph(State)
    graph.add_node("intake", lambda state: intake_node(state, deps))
    graph.add_node("extract", lambda state: extract_node(state, deps))
    graph.add_node("decide", lambda state: decide_node(state, deps))
    graph.add_node("act", lambda state: act_node(state, deps))

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "extract")
    graph.add_edge("extract", "decide")
    graph.add_edge("decide", "act")
    graph.add_edge("act", END)
    return graph.compile()


def run_graph(raw: RawTicket, deps: Deps) -> State:
    """Process one ticket through the graph and return the final state."""
    compiled = build_graph(deps)
    with deps.tracer.span("ticket", ticket_id=raw.ticket_id) as span:
        final = compiled.invoke({"raw": raw})
        record(
            span,
            path=final.get("path"),
            action=final["outcome"].action.value if final.get("outcome") else None,
            trace_id=final.get("trace_id"),
        )
    return final
