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
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ticket_agent.config import get_settings  # noqa: E402
from ticket_agent.evaluation.golden import load_golden_set  # noqa: E402
from ticket_agent.evaluation.runner import EvalReport, premium_tier_share, run_eval  # noqa: E402
from ticket_agent.llm.client import OpenAIStructuredLLM  # noqa: E402
from ticket_agent.resilience.resilient_llm import ResilientLLM  # noqa: E402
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
    args = parser.parse_args()

    settings = get_settings()
    golden = load_golden_set()
    # The same protection production tickets get: retries, backoff and a
    # circuit breaker per model, all counted in the report.
    llm = ResilientLLM(OpenAIStructuredLLM())
    store = TraceStore()
    store.create_schema()

    modes = ["optimized", "baseline"] if args.mode == "both" else [args.mode]
    RESULTS_DIR.mkdir(exist_ok=True)
    reports: list[EvalReport] = []

    for mode in modes:
        report = run_eval(
            golden,
            llm,
            mode=mode,
            store=store,
            model_cheap=settings.model_cheap,
            model_premium=settings.model_premium,
            limit=args.limit,
        )
        path = RESULTS_DIR / f"{report.run_id}.json"
        path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
        print_report(report)
        print(f"\nreport written to {path.relative_to(ROOT)}")
        reports.append(report)

    if len(reports) == 2:
        opt, base = reports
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
