"""Evaluation runner tests, with a scripted model and the real trace store.

Checks the runner scores what it claims to score before any money is spent
running it live: perfect extractions give perfect actions, failed tickets are
recorded and counted as wrong rather than skipped, and nothing goes unlogged.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from tests.faults import Reply, ScriptedLLM, auth_rejected
from ticket_agent.config import get_settings
from ticket_agent.evaluation.golden import GoldenCase, GoldenSet, load_golden_set
from ticket_agent.evaluation.runner import run_eval
from ticket_agent.pipeline.extraction import TicketExtraction

pytestmark = pytest.mark.integration

CHEAP = get_settings().model_cheap
PREMIUM = get_settings().model_premium


def perfect_reply(case: GoldenCase) -> Reply:
    """What a flawless model would return for this case."""
    exp = case.expected
    first = (case.created_at - timedelta(hours=1)).isoformat() if exp.has_first_occurrence else None
    return Reply(
        TicketExtraction(
            category=exp.category,
            affected_system=exp.affected_system_any[0] if exp.affected_system_any else None,
            urgency=exp.urgency,
            summary=f"Scripted perfect extraction for {case.id}.",
            first_occurrence_iso=first,
            error_code=exp.error_code,
            symptom_keywords=[],
            language=exp.language,
            ambiguous=exp.ambiguous,
        )
    )


def subset(*ids: str) -> GoldenSet:
    golden = load_golden_set()
    return GoldenSet(
        version=golden.version,
        description="test subset",
        cases=[c for c in golden.cases if c.id in ids],
    )


def run(golden: GoldenSet, script: dict, store):
    return run_eval(
        golden,
        ScriptedLLM(script),
        mode="optimized",
        store=store,
        model_cheap=CHEAP,
        model_premium=PREMIUM,
    )


def test_perfect_extraction_scores_perfectly(store):
    # Non-ambiguous, non-blocking cases, so the cheap tier's answer stands.
    golden = subset("G009", "G031", "G038")
    report = run(golden, {CHEAP: [perfect_reply(c) for c in golden.cases]}, store)

    assert report.action_accuracy == "3/3 (100.0%)"
    assert all(v.startswith("3/3") for v in report.field_accuracy.values())
    assert report.fallbacks == 0
    assert report.decisions_recorded == 3
    assert report.unlogged_decisions == 0


def test_a_failed_ticket_is_recorded_and_counted_wrong_not_skipped(store):
    golden = subset("G052")  # labelled route_with_context
    report = run(golden, {CHEAP: [auth_rejected()], PREMIUM: [auth_rejected()]}, store)

    (case,) = report.cases
    assert case.path == "fallback"
    # The fallback also routes to a human, which matches the label. It still
    # counts as wrong: failing into the right queue is not getting it right.
    assert case.chosen_action == "route_with_context"
    assert case.action_correct is False
    assert report.action_accuracy == "0/1 (0.0%)"
    assert report.fallbacks == 1
    assert report.decisions_recorded == 1
    assert report.unlogged_decisions == 0


def test_scripted_llm_reports_no_resilience_counters(store):
    """A model without the resilience wrapper reports None, not a fake zero."""
    golden = subset("G038")
    report = run(golden, {CHEAP: [perfect_reply(golden.cases[0])]}, store)
    assert report.retries is None
    assert report.breaker_fast_failures is None
