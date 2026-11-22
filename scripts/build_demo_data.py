"""Generate the demo web app's data from the real decision engine.

The web demo has to run anywhere, including with nothing else switched on:
no Postgres, no Qdrant, no model. So the tickets it replays are recorded here
rather than computed in the browser.

What is recorded is genuine. Each ticket is a case from the golden set, its
fields come from that case's oracle extraction, and the eight factor results
and the chosen action come from running `decide()` itself. Nothing in the
output is written by hand, so the ladder shown in the browser cannot drift
from the ladder in the code.

Headline numbers are copied from the committed evaluation reports.

    python scripts/build_demo_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ticket_agent.actions.executors import ROUTING_TABLE, ActionExecutor  # noqa: E402
from ticket_agent.decision.engine import PRECEDENCE, decide  # noqa: E402
from ticket_agent.decision.policy import DEFAULT_POLICY  # noqa: E402
from ticket_agent.domain.enums import AgentAction  # noqa: E402
from ticket_agent.evaluation.golden import load_golden_set  # noqa: E402

OUT = ROOT / "web" / "src" / "data" / "demo.json"

#: Which recorded run each headline number comes from.
BASELINE_REPORT = "eval_results/bas-20260912T094719.json"
ROUTED_REPORT = "eval_results/opt-20260912T094531.json"
CACHED_REPORT = "eval_results/opt-20260912T094935.json"
LOCAL_REPORT = "eval_results/local/opt-20260912T191913.json"

#: One ticket per outcome, chosen to show the ladder doing something
#: interesting rather than the same rule winning every time.
FEATURED = [
    "G031",  # a known fix in an approved category closes it with no human
    "G003",  # conflict: a confident fix exists, but severity outranks it
    "G013",  # several people report the same thing, incident over individual
    "G019",  # conflict: names nothing, but the duplicate link outranks asking
    "G025",  # German, calls itself urgent but names nothing, so ask first
    "G043",  # no fix, but an article worth sending
    "G049",  # nothing above fired and the clock is running out
    "G055",  # nothing fired, a human picks it up with the summary attached
]

#: Plain-language questions, in the engine's own precedence order. The engine
#: owns the order; this only supplies wording a non-engineer can read.
FACTOR_QUESTION = {
    "severity_threshold": "Is someone completely blocked from working?",
    "recent_pattern_match": "Are several people reporting the same thing right now?",
    "category_volume_spike": "Is this kind of problem spiking above normal?",
    "requester_duplicate": "Has this person already reported this recently?",
    "missing_required_info": "Is key information missing from the request?",
    "known_templated_issue": "Is there a known, approved fix for exactly this?",
    "kb_similarity": "Is there a help article that answers it?",
    "sla_risk": "Is the promised response time about to run out?",
}

ACTION_COPY = {
    "priority_escalation": ("Escalate", "Page the on-call team immediately."),
    "flag_potential_incident": ("Flag an incident", "Group the reports and alert on-call."),
    "duplicate_detection": ("Link as duplicate", "Attach it to the existing thread."),
    "request_clarification": ("Ask a question", "Request the missing detail."),
    "auto_resolve": ("Resolve it", "Send the fix and close the ticket."),
    "self_service_deflection": ("Send an article", "Share the guide that answers it."),
    "sla_risk_flagging": ("Flag the deadline", "Mark it before the clock runs out."),
    "route_with_context": ("Route to a team", "Hand it over with a summary attached."),
}

#: The golden set carries no summary, so `oracle_extraction` fills in a
#: placeholder naming the case. That placeholder reaches the screen through the
#: routing and escalation text, so a real one-line summary is supplied here
#: instead. English for every ticket, including the German ones, which is what
#: the pipeline itself does (docs/DECISIONS.md D1).
SUMMARY = {
    "G031": "Requester forgot their Windows password and asks for a reset.",
    "G003": "Requester is locked out of Windows after a password change and cannot work.",
    "G013": "The badge reader at the main entrance is refusing cards.",
    "G019": "Requester asks for an update on a ticket they filed earlier.",
    "G025": "Requester says something is broken again, without saying what.",
    "G043": "Requester's phone will not connect to the company wifi.",
    "G049": "Requester's Jira password stopped working after they changed it.",
    "G055": "Requester's connection to the Citrix portal is unstable.",
}

CATEGORY_COPY = {
    "password_account": "Password or account",
    "network_connectivity": "Network",
    "hardware_fault": "Hardware",
    "software_bug": "Software",
    "access_request": "Access request",
    "other": "Other",
}


def read_report(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def percent(fraction: str) -> str:
    """'57/60 (95.0%)' -> '95.0%'."""
    return fraction.split("(")[-1].rstrip(")")


def build_ticket(case) -> dict:
    """Replay one golden case through the real engine."""
    extracted = case.oracle_extraction().model_copy(update={"summary": SUMMARY[case.id]})
    ctx = case.decision_context(extracted, run_prefix="DEMO")
    outcome = decide(ctx, DEFAULT_POLICY)

    try:
        executed = ActionExecutor().execute(outcome, ctx)
        action_detail = {
            "detail": executed.detail,
            "target": executed.target,
            "replyText": executed.reply_text,
            "replyLanguage": (executed.reply_language.value if executed.reply_language else None),
            "requiresHuman": executed.requires_human,
            "executed": executed.executed,
            "linkedTicketIds": list(executed.linked_ticket_ids),
        }
    except Exception as exc:  # pragma: no cover - a featured case should execute
        raise SystemExit(f"{case.id}: action could not be executed: {exc}") from exc

    by_factor = {r.factor.value: r for r in outcome.factor_results}
    deciding = next(
        (
            factor.value
            for factor, action in PRECEDENCE
            if by_factor[factor.value].triggered and action is outcome.action
        ),
        None,
    )

    # Ladder order is read from the engine, never restated here.
    factors = []
    for rank, (factor, action) in enumerate(PRECEDENCE, start=1):
        result = by_factor[factor.value]
        factors.append(
            {
                "rank": rank,
                "id": factor.value,
                "question": FACTOR_QUESTION[factor.value],
                "triggered": result.triggered,
                "evidence": result.evidence,
                "confidence": result.confidence,
                "leadsTo": action.value,
                "deciding": factor.value == deciding,
            }
        )

    evidence = [
        {
            "source": item.source,
            "itemId": item.item_id,
            "score": round(item.score, 3) if item.score is not None else None,
            "excerpt": item.excerpt,
        }
        for item in outcome.retrieved_context
    ]

    name, meaning = ACTION_COPY[outcome.action.value]
    return {
        "id": case.id,
        "body": case.body,
        "requester": case.requester_identity,
        "channel": case.channel.value,
        "ageMinutes": case.age_minutes,
        "note": case.notes,
        "extracted": {
            "category": extracted.category.value,
            "categoryLabel": CATEGORY_COPY[extracted.category.value],
            "affectedSystem": extracted.affected_system,
            "urgency": extracted.urgency.value,
            "language": extracted.language.value,
            "errorCode": extracted.error_code,
        },
        "factors": factors,
        "decision": {
            "action": outcome.action.value,
            "actionName": name,
            "actionMeaning": meaning,
            "confidence": round(outcome.confidence, 3),
            "rationale": outcome.rationale,
            "decidingFactor": deciding,
            "routedTo": ROUTING_TABLE.get(extracted.category),
        },
        "evidence": evidence,
        "executed": action_detail,
    }


def build_metrics() -> dict:
    baseline = read_report(BASELINE_REPORT)
    routed = read_report(ROUTED_REPORT)
    cached = read_report(CACHED_REPORT)
    local = read_report(LOCAL_REPORT)

    saving = 1 - (routed["total_cost_usd"] / baseline["total_cost_usd"])
    cached_saving = 1 - (cached["total_cost_usd"] / baseline["total_cost_usd"])

    return {
        "goldenVersion": routed["golden_version"],
        "cases": routed["n_cases"],
        "accuracy": percent(routed["action_accuracy"]),
        "accuracyBaseline": percent(baseline["action_accuracy"]),
        "accuracyLocal": percent(local["action_accuracy"]),
        "byLanguage": {
            "en": percent(routed["action_accuracy_by_language"]["en"]),
            "de": percent(routed["action_accuracy_by_language"]["de"]),
        },
        "costBaseline": round(baseline["total_cost_usd"], 4),
        "costRouted": round(routed["total_cost_usd"], 4),
        "costCached": round(cached["total_cost_usd"], 4),
        "savingRouted": f"{saving * 100:.0f}%",
        "savingCached": f"{cached_saving * 100:.0f}%",
        "unloggedDecisions": routed["unlogged_decisions"],
        "decisionsRecorded": routed["decisions_recorded"],
        "auditLookupMs": round(routed["audit_lookup_median_ms"], 2),
        "faultScenarios": 25,
        "reports": {
            "baseline": BASELINE_REPORT,
            "routed": ROUTED_REPORT,
            "cached": CACHED_REPORT,
            "local": LOCAL_REPORT,
        },
    }


def main() -> None:
    golden = load_golden_set()
    cases = {case.id: case for case in golden.cases}

    missing = [case_id for case_id in FEATURED if case_id not in cases]
    if missing:
        raise SystemExit(f"golden set has no case(s): {', '.join(missing)}")

    unsummarised = [case_id for case_id in FEATURED if case_id not in SUMMARY]
    if unsummarised:
        raise SystemExit(f"no summary written for: {', '.join(unsummarised)}")

    tickets = [build_ticket(cases[case_id]) for case_id in FEATURED]

    actions = {t["decision"]["action"] for t in tickets}
    expected = {a.value for a in AgentAction} - {AgentAction.TREND_REPORTING.value}
    if actions != expected:
        print(f"note: featured tickets cover {len(actions)}/{len(expected)} actions")
        for action in sorted(expected - actions):
            print(f"  missing: {action}")

    payload = {
        "generatedFrom": "data/golden/golden_v1.json via ticket_agent.decision.engine",
        "goldenVersion": golden.version,
        "ladder": [
            {"rank": rank, "factor": factor.value, "action": action.value}
            for rank, (factor, action) in enumerate(PRECEDENCE, start=1)
        ],
        "metrics": build_metrics(),
        "tickets": tickets,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"wrote {OUT.relative_to(ROOT)} ({len(tickets)} tickets, {len(actions)} distinct actions)"
    )


if __name__ == "__main__":
    main()
