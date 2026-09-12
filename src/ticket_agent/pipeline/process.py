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

Each of those paths is exercised by the fault-injection suite.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from pydantic import ValidationError

from ticket_agent.cache.semantic import SemanticCache
from ticket_agent.config import get_settings
from ticket_agent.decision.context import DecisionContext
from ticket_agent.decision.engine import decide
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.ticket import ExtractedTicket, RawTicket
from ticket_agent.llm.client import LLMCallError, StructuredLLM
from ticket_agent.llm.router import ModelRouter
from ticket_agent.pipeline.extraction import ExtractionOutcome, extract
from ticket_agent.pipeline.fallback import fallback_decision, fallback_extraction
from ticket_agent.resilience.budget import CostBudget, CostCeilingExceeded
from ticket_agent.resilience.retry import RetryPolicy, retry_call
from ticket_agent.traceability.store import TraceStore, UnloggedDecisionError

#: Short and bounded. A trace write that cannot succeed within a few seconds
#: is an outage, and the right response is to stop, not to keep a ticket
#: hanging.
STORE_RETRY = RetryPolicy(max_attempts=3, base_delay=0.2, max_delay=2.0, max_total_delay=5.0)

ContextBuilder = Callable[[ExtractedTicket], DecisionContext]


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
    store_retry: RetryPolicy = STORE_RETRY,
    sleep: Callable[[float], None] = time.sleep,
) -> ProcessResult:
    ceiling = (
        cost_ceiling_usd
        if cost_ceiling_usd is not None
        else get_settings().per_ticket_cost_ceiling_usd
    )
    budget = CostBudget(ceiling)
    path = ProcessingPath.NORMAL
    failure: str | None = None
    extraction: ExtractionOutcome | None = None

    try:
        extraction = extract(
            raw, llm, router, force_baseline=force_baseline, budget=budget, cache=cache
        )
    except CostCeilingExceeded as exc:
        path, failure = ProcessingPath.COST_CEILING, str(exc)
    except (LLMCallError, ValidationError) as exc:
        path, failure = ProcessingPath.FALLBACK, f"extraction failed: {exc}"
    except Exception as exc:
        # Last line of defence. An unforeseen error still ends in a recorded,
        # human-routed decision naming the error, never in a lost ticket.
        path = ProcessingPath.FALLBACK
        failure = f"unexpected extraction error: {type(exc).__name__}: {exc}"

    if extraction is None:
        extracted = fallback_extraction(raw)
        outcome = fallback_decision(
            raw.ticket_id,
            reason=failure or "extraction produced no result",
            cost_ceiling_hit=path is ProcessingPath.COST_CEILING,
            cost_usd=budget.spent_usd,
        )
    else:
        extracted = extraction.extracted
        try:
            ctx = (
                build_context(extracted)
                if build_context is not None
                else DecisionContext(ticket_id=raw.ticket_id, extracted=extracted, now=now)
            )
        except Exception as exc:
            # Retrieval being down degrades the decision, it does not stop it.
            path = ProcessingPath.DEGRADED
            failure = f"retrieval failed: {type(exc).__name__}: {exc}"
            ctx = DecisionContext(
                ticket_id=raw.ticket_id, extracted=extracted, now=now, degraded=True
            )

        try:
            outcome = decide(ctx)
        except Exception as exc:
            path = ProcessingPath.FALLBACK
            failure = f"decision failed: {type(exc).__name__}: {exc}"
            outcome = fallback_decision(raw.ticket_id, reason=failure, cost_usd=budget.spent_usd)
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

    # If this raises UnloggedDecisionError after its retries, it propagates on
    # purpose: the caller must not act on a decision that has no record.
    trace_id = retry_call(
        lambda: store.record(outcome, extracted),
        policy=store_retry,
        is_retryable=lambda e: isinstance(e, UnloggedDecisionError),
        sleep=sleep,
    )

    return ProcessResult(
        ticket_id=raw.ticket_id,
        path=path,
        outcome=outcome,
        extracted=extracted,
        trace_id=trace_id,
        extraction=extraction,
        failure=failure,
    )
