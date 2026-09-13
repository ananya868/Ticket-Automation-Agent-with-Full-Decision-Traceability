"""End-to-end evaluation over the golden set.

Every case goes through `process_ticket`, the same path a production ticket
takes: the real model reads the raw ticket with retries, circuit breaking,
tier escalation and the cost ceiling in force, the decision engine picks an
action from the case's retrieval context, and the decision is written to the
traceability store before anything is scored.

Two modes, run on the same cases, produce the cost comparison:

* `optimized`: the pipeline as designed, cheap tier first with escalation
* `baseline`: premium tier for every call, no routing

Nothing here is estimated. Cost is summed from token usage the API reported,
latency is wall clock, and the unlogged-decision count is a database query
over every ticket ID in the run rather than an assertion.

A ticket that ends on a fallback path counts as wrong even when the fallback
happens to choose the labelled action. Routing to a human because the model
failed is not the same achievement as routing to a human because the ticket
needed one, and scoring it as correct would flatter the accuracy figure.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Literal

from ticket_agent.cache.semantic import SemanticCache
from ticket_agent.domain.enums import ModelTier
from ticket_agent.evaluation.golden import EVAL_NOW, GoldenCase, GoldenSet
from ticket_agent.evaluation.scoring import SCORED_FIELDS, ActionConfusion, Tally, score_extraction
from ticket_agent.llm.client import StructuredLLM
from ticket_agent.llm.router import ModelRouter
from ticket_agent.observability.langfuse import Tracer
from ticket_agent.pipeline.process import ProcessingPath, process_ticket
from ticket_agent.traceability.store import TraceStore, UnloggedDecisionError

Mode = Literal["optimized", "baseline"]

KNOWN_LIMITS = [
    "Labels are provisional: written by the assistant that wrote the prompt, human review pending.",
    "Retrieval context is fixed per case by design, so action accuracy measures the decision "
    "layer given correct retrieval. Live Qdrant search exists and is measured separately by "
    "scripts/calibrate_retrieval.py.",
    "The semantic cache only pays off on repeat traffic. A single pass over 60 distinct "
    "tickets warms it and hits nothing, so run with --repeat to measure it.",
]


@dataclass
class CaseResult:
    case_id: str
    language: str
    expected_action: str
    chosen_action: str | None
    action_correct: bool
    #: normal, degraded, fallback, cost_ceiling, or unlogged
    path: str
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
    fallbacks: int
    cost_ceiling_hits: int
    cache_hits: int
    cache_hit_rate: float
    cache_guard_rejections: int
    cache_errors: int
    cache_embedding_cost_usd: float
    retries: int | None
    breaker_fast_failures: int | None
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


def _context_builder(case: GoldenCase, prefix: str):
    return lambda extracted: case.decision_context(extracted, prefix)


def run_eval(
    golden: GoldenSet,
    llm: StructuredLLM,
    *,
    mode: Mode,
    store: TraceStore,
    model_cheap: str,
    model_premium: str,
    cache: SemanticCache | None = None,
    tracer: Tracer | None = None,
    router: ModelRouter | None = None,
    limit: int | None = None,
) -> EvalReport:
    started = datetime.now(UTC)
    run_id = f"{mode[:3]}-{started:%Y%m%dT%H%M%S}"
    prefix = f"{run_id}:"
    cases = golden.cases[:limit] if limit else golden.cases
    # Snapshotted, because a cache lives across runs. Reporting its lifetime
    # counters as this run's hit rate would understate a warm second pass.
    cache_before = (
        (cache.hits, cache.misses, cache.guard_rejections, cache.errors, cache.embedding_cost_usd)
        if cache
        else (0, 0, 0, 0, 0.0)
    )
    retries_before = getattr(llm, "retries", None)
    fast_failures_before = getattr(llm, "fast_failures", None)

    action_tally = Tally()
    by_language: dict[str, Tally] = {}
    field_tallies = {f: Tally() for f in SCORED_FIELDS}
    urgency_close = Tally()
    confusion = ActionConfusion()
    results: list[CaseResult] = []
    recorded_ids: list[str] = []

    for case in cases:
        raw = case.raw_ticket(prefix)
        language = case.expected.language.value
        try:
            result = process_ticket(
                raw,
                llm=llm,
                store=store,
                now=EVAL_NOW,
                build_context=_context_builder(case, prefix),
                force_baseline=(mode == "baseline"),
                # Never in baseline mode: that run prices an unoptimised
                # pipeline, so caching would flatter it.
                cache=cache if mode == "optimized" else None,
                tracer=tracer,
                router=router,
            )
        except UnloggedDecisionError as exc:
            # The pipeline refused to act without a record. Correct behaviour,
            # but a wrong answer for scoring, and it shows up in the unlogged
            # count below.
            action_tally.add(False)
            by_language.setdefault(language, Tally()).add(False)
            for t in field_tallies.values():
                t.add(False)
            results.append(
                CaseResult(
                    case_id=case.id,
                    language=language,
                    expected_action=case.expected.action.value,
                    chosen_action=None,
                    action_correct=False,
                    path="unlogged",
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

        recorded_ids.append(raw.ticket_id)
        extraction = result.extraction

        if extraction is not None:
            scores = score_extraction(
                case.id, extraction.extracted, extraction.ambiguous, case.expected
            )
            fields = scores.fields
            urgency_close.add(scores.urgency_within_one)
        else:
            # No extraction to score. Every field is wrong, not skipped.
            fields = {f: False for f in SCORED_FIELDS}
            urgency_close.add(False)
        for name, ok in fields.items():
            field_tallies[name].add(ok)

        ok = result.path is ProcessingPath.NORMAL and result.outcome.action is case.expected.action
        action_tally.add(ok)
        by_language.setdefault(language, Tally()).add(ok)
        confusion.add(case.expected.action, result.outcome.action)

        results.append(
            CaseResult(
                case_id=case.id,
                language=language,
                expected_action=case.expected.action.value,
                chosen_action=result.outcome.action.value,
                action_correct=ok,
                path=result.path.value,
                fields=fields,
                tier=extraction.model_tier.value if extraction else None,
                escalated=extraction.escalated if extraction else False,
                attempts=extraction.attempts if extraction else 0,
                cost_usd=result.outcome.cost_usd,
                cached_input_tokens=extraction.cached_input_tokens if extraction else 0,
                input_tokens=extraction.input_tokens if extraction else 0,
                latency_ms=extraction.latency_ms if extraction else 0.0,
                trace_id=result.trace_id,
                error=result.failure,
            )
        )

    # Every ticket in the run, recorded or not, is checked by query. A ticket
    # the pipeline refused to act on appears here, which is where it belongs.
    unlogged = len(store.ticket_ids_without_traces([f"{prefix}{c.id}" for c in cases]))
    lookup_ms: list[float] = []
    for ticket_id in recorded_ids:
        t0 = time.perf_counter()
        store.for_ticket(ticket_id)
        lookup_ms.append((time.perf_counter() - t0) * 1000)

    extracted_ok = [r for r in results if r.tier is not None]
    total_input = sum(r.input_tokens for r in extracted_ok)
    total_cached = sum(r.cached_input_tokens for r in extracted_ok)
    total_cost = sum(r.cost_usd for r in results)
    run_hits = (cache.hits - cache_before[0]) if cache else 0
    run_lookups = run_hits + ((cache.misses - cache_before[1]) if cache else 0)
    retries_after = getattr(llm, "retries", None)
    fast_failures_after = getattr(llm, "fast_failures", None)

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
        fallbacks=sum(1 for r in results if r.path == ProcessingPath.FALLBACK.value),
        cache_hits=run_hits,
        cache_hit_rate=run_hits / run_lookups if run_lookups else 0.0,
        cache_guard_rejections=(cache.guard_rejections - cache_before[2]) if cache else 0,
        cache_errors=(cache.errors - cache_before[3]) if cache else 0,
        cache_embedding_cost_usd=(cache.embedding_cost_usd - cache_before[4]) if cache else 0.0,
        cost_ceiling_hits=sum(1 for r in results if r.path == ProcessingPath.COST_CEILING.value),
        retries=(
            retries_after - retries_before
            if retries_after is not None and retries_before is not None
            else None
        ),
        breaker_fast_failures=(
            fast_failures_after - fast_failures_before
            if fast_failures_after is not None and fast_failures_before is not None
            else None
        ),
        escalations=sum(1 for r in extracted_ok if r.escalated),
        total_cost_usd=total_cost,
        mean_cost_usd=total_cost / len(cases) if cases else 0.0,
        cache_hit_ratio=total_cached / total_input if total_input else 0.0,
        mean_latency_ms=statistics.mean(r.latency_ms for r in extracted_ok)
        if extracted_ok
        else 0.0,
        decisions_recorded=len(recorded_ids),
        unlogged_decisions=unlogged,
        audit_lookup_median_ms=statistics.median(lookup_ms) if lookup_ms else None,
        audit_lookup_p95_ms=_p95(lookup_ms) if lookup_ms else None,
        cases=results,
    )


def premium_tier_share(report: EvalReport) -> float:
    extracted = [c for c in report.cases if c.tier is not None]
    if not extracted:
        return 0.0
    return sum(1 for c in extracted if c.tier == ModelTier.PREMIUM.value) / len(extracted)
