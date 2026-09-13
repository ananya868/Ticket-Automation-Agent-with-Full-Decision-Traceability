"""Run the golden set end to end against the real API.

    python scripts/run_eval.py                  # optimized, then baseline
    python scripts/run_eval.py --mode optimized
    python scripts/run_eval.py --limit 5        # smoke test, a few cents

Writes one JSON report per mode to eval_results/ and prints a summary. The
reports are the provenance for any number quoted from this project, so they
are meant to be committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ticket_agent.cache.semantic import SemanticCache  # noqa: E402
from ticket_agent.config import get_settings  # noqa: E402
from ticket_agent.evaluation.golden import load_golden_set  # noqa: E402
from ticket_agent.evaluation.runner import EvalReport, premium_tier_share, run_eval  # noqa: E402
from ticket_agent.llm.client import OpenAIStructuredLLM  # noqa: E402
from ticket_agent.llm.ollama import DEFAULT_LOCAL_MODEL, OllamaStructuredLLM  # noqa: E402
from ticket_agent.llm.router import ModelRouter  # noqa: E402
from ticket_agent.observability.langfuse import Tracer  # noqa: E402
from ticket_agent.pipeline.extraction import SYSTEM_PROMPT  # noqa: E402
from ticket_agent.resilience.resilient_llm import ResilientLLM  # noqa: E402
from ticket_agent.retrieval.embeddings import OpenAIEmbedder  # noqa: E402
from ticket_agent.traceability.store import TraceStore  # noqa: E402

RESULTS_DIR = ROOT / "eval_results"


def print_report(r: EvalReport) -> None:
    print("\n" + "=" * 72)
    print(f"{r.mode.upper()} run {r.run_id}   golden v{r.golden_version}   {r.n_cases} cases")
    print("=" * 72)
    print(f"action accuracy      {r.action_accuracy}")
    for lang, acc in r.action_accuracy_by_language.items():
        print(f"  {lang:<18} {acc}")
    print("field accuracy")
    for name, acc in r.field_accuracy.items():
        print(f"  {name:<18} {acc}")
    print(f"  urgency within one {r.urgency_within_one}")
    print("per expected action")
    for action, acc in r.per_action.items():
        print(f"  {action:<26} {acc}")
    if r.action_mistakes:
        print("action mistakes (expected -> chosen)")
        for pair, n in r.action_mistakes.items():
            print(f"  {n}x {pair}")
    print(f"fallback to human    {r.fallbacks}  (counted as wrong)")
    print(f"cost ceiling hits    {r.cost_ceiling_hits}")
    print(f"retries              {r.retries}  (breaker fast-fails {r.breaker_fast_failures})")
    print(f"escalated to premium {r.escalations}  (premium share {premium_tier_share(r):.0%})")
    print(f"total cost           ${r.total_cost_usd:.6f}")
    print(f"mean cost per ticket ${r.mean_cost_usd:.6f}")
    print(f"prompt cache hits    {r.cache_hit_ratio:.0%} of input tokens")
    print(
        f"semantic cache       {r.cache_hits} hits ({r.cache_hit_rate:.0%}), "
        f"{r.cache_guard_rejections} blocked by the guard, {r.cache_errors} errors"
    )
    print(f"mean model latency   {r.mean_latency_ms:.0f} ms")
    print(f"decisions recorded   {r.decisions_recorded}")
    print(f"unlogged decisions   {r.unlogged_decisions}")
    if r.audit_lookup_median_ms is not None:
        print(
            f"audit lookup         median {r.audit_lookup_median_ms:.2f} ms, "
            f"p95 {r.audit_lookup_p95_ms:.2f} ms over {r.decisions_recorded} lookups"
        )
    print("known limits")
    for limit in r.known_limits:
        print(f"  - {limit}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["optimized", "baseline", "both"], default="both")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="process the set this many times, to measure the cache on repeat traffic",
    )
    parser.add_argument("--no-cache", action="store_true", help="disable the semantic cache")
    parser.add_argument(
        "--provider",
        choices=["openai", "ollama"],
        default="openai",
        help="ollama runs a local model: no API credit, no cost figures, own results folder",
    )
    parser.add_argument("--local-model", default=DEFAULT_LOCAL_MODEL)
    args = parser.parse_args()

    settings = get_settings()
    golden = load_golden_set()
    router = None
    results_dir = RESULTS_DIR
    if args.provider == "ollama":
        # One local model plays both tiers, so escalation still runs but buys
        # no extra capability. A baseline run would be the same model against
        # itself, and the semantic cache needs OpenAI embeddings, so both are
        # off. Reports go to their own folder so a $0 local run can never be
        # mistaken for, or compared against, the OpenAI cost figures.
        settings = settings.model_copy(
            update={"model_cheap": args.local_model, "model_premium": args.local_model}
        )
        router = ModelRouter(settings)
        args.mode, args.no_cache = "optimized", True
        results_dir = RESULTS_DIR / "local"
        base_llm = OllamaStructuredLLM()
        if args.local_model not in base_llm.available_models():
            print(f"{args.local_model} is not in Ollama. Run: ollama pull {args.local_model}")
            return 1
        print(f"provider          ollama ({args.local_model}), cost figures not meaningful")
    else:
        base_llm = OpenAIStructuredLLM()
    # The same protection production tickets get: retries, backoff and a
    # circuit breaker per model, all counted in the report.
    llm = ResilientLLM(base_llm)
    store = TraceStore()
    store.create_schema()
    # Tracing is switched on here, at the entry point, rather than by a
    # library reading keys out of a .env file during a unit test.
    tracer = Tracer.from_settings()
    print(f"langfuse tracing  {'on' if tracer.enabled else 'off'}")

    cache = None
    if not args.no_cache:
        import redis

        # The namespace ties cached readings to the model and the prompt that
        # produced them. Change either and the old entries stop being valid
        # answers, so they must stop being visible rather than be trusted.
        slug = re.sub(r"[^a-z0-9]", "", settings.model_cheap.lower())
        prompt_hash = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]
        cache = SemanticCache(
            redis.Redis.from_url(settings.redis_url),
            OpenAIEmbedder(),
            namespace=f"{slug}{prompt_hash}",
        )
        if not cache.ensure_index():
            print("semantic cache unavailable (needs Redis Stack), continuing without it")
            cache = None

    modes = ["optimized", "baseline"] if args.mode == "both" else [args.mode]
    results_dir.mkdir(parents=True, exist_ok=True)
    reports: list[EvalReport] = []

    for attempt in range(1, args.repeat + 1):
        for mode in modes:
            report = run_eval(
                golden,
                llm,
                mode=mode,
                store=store,
                model_cheap=settings.model_cheap,
                model_premium=settings.model_premium,
                cache=cache,
                tracer=tracer,
                router=router,
                limit=args.limit,
            )
            path = results_dir / f"{report.run_id}.json"
            path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
            if args.repeat > 1:
                print(f"\n### pass {attempt} of {args.repeat}")
            print_report(report)
            print(f"\nreport written to {path.relative_to(ROOT)}")
            reports.append(report)

    tracer.flush()

    # The last run of each mode, so a repeat run compares warm against warm.
    latest = {r.mode: r for r in reports}
    if len(latest) == 2:
        opt, base = latest["optimized"], latest["baseline"]
        if base.total_cost_usd > 0:
            saving = 1 - opt.total_cost_usd / base.total_cost_usd
            print("\n" + "=" * 72)
            print("COST COMPARISON (same cases, same prompts, measured token usage)")
            print("=" * 72)
            print(f"baseline (premium everywhere) ${base.total_cost_usd:.6f}")
            print(f"optimized (routed)            ${opt.total_cost_usd:.6f}")
            print(f"reduction                     {saving:.1%}")
            print(f"action accuracy               {opt.action_accuracy} vs {base.action_accuracy}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
