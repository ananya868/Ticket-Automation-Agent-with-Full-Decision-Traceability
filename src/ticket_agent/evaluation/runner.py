"""End-to-end evaluation over the golden set.

For every case: the real model reads the raw ticket, the decision engine picks
an action from the case's retrieval context, the decision is written to the
traceability store, and everything is compared against the label.

Two modes, run on the same cases, produce the cost comparison:

* `optimized`: the pipeline as designed, cheap tier first with escalation
* `baseline`: premium tier for every call, no routing

Nothing here is estimated. Cost is summed from token usage the API reported,
latency is wall clock, and the unlogged-decision count is a database query
over the run's ticket IDs rather than an assertion.

Known limits, reported alongside every result: labels are provisional until a
human reviews them, and retrieval context is fixed per case rather than
produced by live Qdrant search.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Literal

from ticket_agent.decision.engine import decide
from ticket_agent.domain.enums import ModelTier
from ticket_agent.evaluation.golden import GoldenSet
from ticket_agent.evaluation.scoring import SCORED_FIELDS, ActionConfusion, Tally, score_extraction
from ticket_agent.llm.client import LLMCallError, StructuredLLM
from ticket_agent.pipeline.extraction import extract
from ticket_agent.traceability.store import TraceStore

Mode = Literal["optimized", "baseline"]

KNOWN_LIMITS = [
    "Labels are provisional: written by the assistant that wrote the prompt, human review pending.",
    "Retrieval context is fixed per case, not produced by live Qdrant search.",
    "Redis semantic caching is not built yet, so it contributes nothing to the cost figures.",
]


@dataclass
class CaseResult:
    case_id: str
    language: str
    expected_action: str
    chosen_action: str | None
    action_correct: bool
    fields: dict[str, bool]
    tier: str | None
    escalated: bool
    attempts: int
    cost_usd: float
    cached_input_tokens: int
    input_tokens: int
    latency_ms: float
    trace_id: str | None
    error: str | None = None


@dataclass
class EvalReport:
    run_id: str
    mode: Mode
    started_at: str
    model_cheap: str
    model_premium: str
    golden_version: str
    n_cases: int
    known_limits: list[str]
    action_accuracy: str
    action_accuracy_by_language: dict[str, str]
    field_accuracy: dict[str, str]
    urgency_within_one: str
    per_action: dict[str, str]
    action_mistakes: dict[str, int]
    extraction_failures: int
    escalations: int
    total_cost_usd: float
    mean_cost_usd: float
    cache_hit_ratio: float
    mean_latency_ms: float
    decisions_recorded: int
    unlogged_decisions: int
    audit_lookup_median_ms: float | None
    audit_lookup_p95_ms: float | None
    cases: list[CaseResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _p95(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]


def run_eval(
    golden: GoldenSet,
    llm: StructuredLLM,
    *,
    mode: Mode,
    store: TraceStore | None,
    model_cheap: str,
    model_premium: str,
    limit: int | None = None,
) -> EvalReport:
    started = datetime.now(UTC)
    run_id = f"{mode[:3]}-{started:%Y%m%dT%H%M%S}"
    prefix = f"{run_id}:"
    cases = golden.cases[:limit] if limit else golden.cases

    action_tally = Tally()
    by_language: dict[str, Tally] = {}
    field_tallies = {f: Tally() for f in SCORED_FIELDS}
    urgency_close = Tally()
    confusion = ActionConfusion()
    results: list[CaseResult] = []
    recorded_ids: list[str] = []

    for case in cases:
        raw = case.raw_ticket(prefix)
        try:
            outcome = extract(raw, llm, force_baseline=(mode == "baseline"))
        except LLMCallError as exc:
            # Counted and reported, never skipped. A failed extraction is a
            # wrong answer, and hiding it would flatter the accuracy figure.
            action_tally.add(False)
            by_language.setdefault(case.expected.language.value, Tally()).add(False)
            for t in field_tallies.values():
                t.add(False)
            results.append(
                CaseResult(
                    case_id=case.id,
                    language=case.expected.language.value,
                    expected_action=case.expected.action.value,
                    chosen_action=None,
                    action_correct=False,
                    fields={f: False for f in SCORED_FIELDS},
                    tier=None,
                    escalated=False,
                    attempts=0,
                    cost_usd=0.0,
                    cached_input_tokens=0,
                    input_tokens=0,
                    latency_ms=0.0,
                    trace_id=None,
                    error=str(exc),
                )
            )
            continue

        scores = score_extraction(case.id, outcome.extracted, outcome.ambiguous, case.expected)
        for name, ok in scores.fields.items():
            field_tallies[name].add(ok)
        urgency_close.add(scores.urgency_within_one)

        decision = decide(case.decision_context(outcome.extracted, prefix))
        # Attribute the extraction's model usage to the decision record, so the
        # audit trail carries what this ticket cost to process.
        decision = decision.model_copy(
            update={
                "model_tier": outcome.model_tier,
                "model_name": outcome.model_name,
                "input_tokens": outcome.input_tokens,
                "output_tokens": outcome.output_tokens,
                "cost_usd": outcome.cost_usd,
                "latency_ms": outcome.latency_ms,
            }
        )

        trace_id = None
        if store is not None:
            trace_id = store.record(decision, outcome.extracted)
            recorded_ids.append(raw.ticket_id)

        ok = decision.action is case.expected.action
        action_tally.add(ok)
        by_language.setdefault(case.expected.language.value, Tally()).add(ok)
        confusion.add(case.expected.action, decision.action)

        results.append(
            CaseResult(
                case_id=case.id,
                language=case.expected.language.value,
                expected_action=case.expected.action.value,
                chosen_action=decision.action.value,
                action_correct=ok,
                fields=scores.fields,
                tier=outcome.model_tier.value,
                escalated=outcome.escalated,
                attempts=outcome.attempts,
                cost_usd=outcome.cost_usd,
                cached_input_tokens=outcome.cached_input_tokens,
                input_tokens=outcome.input_tokens,
                latency_ms=outcome.latency_ms,
                trace_id=trace_id,
            )
        )

    unlogged = -1
    lookup_ms: list[float] = []
    if store is not None:
        # Every ticket that reached a decision must have a trace. Checked by
        # query, over this run's IDs only.
        attempted = [f"{prefix}{r.case_id}" for r in results if r.chosen_action is not None]
        unlogged = len(store.ticket_ids_without_traces(attempted))
        for ticket_id in recorded_ids:
            t0 = time.perf_counter()
            store.for_ticket(ticket_id)
            lookup_ms.append((time.perf_counter() - t0) * 1000)

    succeeded = [r for r in results if r.error is None]
    total_input = sum(r.input_tokens for r in succeeded)
    total_cached = sum(r.cached_input_tokens for r in succeeded)
    total_cost = sum(r.cost_usd for r in results)

    return EvalReport(
        run_id=run_id,
        mode=mode,
        started_at=started.isoformat(),
        model_cheap=model_cheap,
        model_premium=model_premium,
        golden_version=golden.version,
        n_cases=len(cases),
        known_limits=KNOWN_LIMITS,
        action_accuracy=str(action_tally),
        action_accuracy_by_language={k: str(v) for k, v in sorted(by_language.items())},
        field_accuracy={k: str(v) for k, v in field_tallies.items()},
        urgency_within_one=str(urgency_close),
        per_action={k: str(v) for k, v in confusion.per_action().items()},
        action_mistakes={f"{e} -> {g}": n for (e, g), n in confusion.mistakes().items()},
        extraction_failures=sum(1 for r in results if r.error),
        escalations=sum(1 for r in succeeded if r.escalated),
        total_cost_usd=total_cost,
        mean_cost_usd=total_cost / len(cases) if cases else 0.0,
        cache_hit_ratio=total_cached / total_input if total_input else 0.0,
        mean_latency_ms=statistics.mean(r.latency_ms for r in succeeded) if succeeded else 0.0,
        decisions_recorded=len(recorded_ids),
        unlogged_decisions=unlogged,
        audit_lookup_median_ms=statistics.median(lookup_ms) if lookup_ms else None,
        audit_lookup_p95_ms=_p95(lookup_ms) if lookup_ms else None,
        cases=results,
    )


def premium_tier_share(report: EvalReport) -> float:
    succeeded = [c for c in report.cases if c.tier is not None]
    if not succeeded:
        return 0.0
    return sum(1 for c in succeeded if c.tier == ModelTier.PREMIUM.value) / len(succeeded)
