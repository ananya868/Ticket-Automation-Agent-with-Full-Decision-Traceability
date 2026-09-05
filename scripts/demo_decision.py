"""Walk sample tickets through the 8 rules and print every input and output.

    python scripts/demo_decision.py

No database, no API keys, no network. The decision layer is a pure function,
which is exactly what lets this run anywhere and produce the same result every
time.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ticket_agent.decision.context import (  # noqa: E402
    DecisionContext,
    KBMatch,
    SimilarTicket,
    TemplatedFix,
    VolumeStats,
)
from ticket_agent.decision.engine import decide, evaluate_factors  # noqa: E402
from ticket_agent.decision.policy import DEFAULT_POLICY  # noqa: E402
from ticket_agent.domain.enums import (  # noqa: E402
    IssueCategory,
    Language,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import ExtractedTicket, normalize_requester_id  # noqa: E402

NOW = datetime(2026, 9, 5, 12, 0, tzinfo=UTC)
WIDTH = 78


def ticket(**overrides) -> ExtractedTicket:
    identity = overrides.pop("identity", "anna.mueller@corp.de")
    base = {
        "requester_identity": identity,
        "requester_id": normalize_requester_id(identity),
        "category": IssueCategory.NETWORK_CONNECTIVITY,
        "affected_system": "VPN",
        "urgency": Urgency.NORMAL,
        "summary": "VPN disconnects every few minutes.",
        "created_at": NOW - timedelta(minutes=10),
        "error_code": None,
        "symptom_keywords": ["vpn", "disconnect"],
        "source_channel": SourceChannel.EMAIL,
        "has_attachment": False,
        "language": Language.EN,
    }
    base.update(overrides)
    return ExtractedTicket(**base)


def peers(n: int, *, minutes_ago: int = 5, score: float = 0.9) -> list[SimilarTicket]:
    """Other people reporting the same thing just now."""
    return [
        SimilarTicket(
            ticket_id=f"TCK-99{i}",
            requester_id=f"req_colleague_{i}",
            category=IssueCategory.NETWORK_CONNECTIVITY,
            created_at=NOW - timedelta(minutes=minutes_ago),
            score=score,
            summary="VPN keeps dropping",
        )
        for i in range(n)
    ]


def show(title: str, raw_text: str, ctx: DecisionContext) -> None:
    print("\n" + "=" * WIDTH)
    print(title)
    print("=" * WIDTH)

    t = ctx.extracted
    print("\nRAW TICKET TEXT")
    print(f"  {raw_text}")

    print("\nINPUT: the 12 extracted fields")
    print(f"  requester        {t.requester_identity}  ->  {t.requester_id}")
    print(f"  category         {t.category.value}")
    print(f"  affected system  {t.affected_system}")
    print(f"  urgency          {t.urgency.value}")
    print(f"  summary          {t.summary}")
    print(f"  error code       {t.error_code}")
    print(f"  keywords         {', '.join(t.symptom_keywords) or '(none)'}")
    print(f"  channel          {t.source_channel.value}   language {t.language.value}")
    print(f"  filed            {t.created_at:%H:%M}   evaluated at {ctx.now:%H:%M}")

    print("\nINPUT: evidence retrieved for this ticket")
    if ctx.kb_matches:
        for m in ctx.kb_matches:
            print(f"  kb article       {m.article_id}  score {m.score:.2f}  {m.excerpt}")
    if ctx.templated_fix:
        f = ctx.templated_fix
        print(f"  templated fix    {f.template_id}  score {f.score:.2f}")
    if ctx.similar_recent:
        who = {s.requester_id for s in ctx.similar_recent}
        print(f"  similar tickets  {len(ctx.similar_recent)} from {len(who)} other requester(s)")
    if ctx.requester_history:
        for h in ctx.requester_history:
            filed = f"{h.created_at:%d %b}"
            print(f"  their history    {h.ticket_id}  score {h.score:.2f}  filed {filed}")
    if ctx.volume:
        v = ctx.volume
        print(f"  category volume  {v.recent_count} now vs {v.baseline_count:.1f} baseline")
    if not any(
        [ctx.kb_matches, ctx.templated_fix, ctx.similar_recent, ctx.requester_history, ctx.volume]
    ):
        print("  (nothing retrieved)")

    print("\nOUTPUT: each of the 8 rules")
    for r in evaluate_factors(ctx, DEFAULT_POLICY):
        mark = "FIRED " if r.triggered else "  no  "
        print(f"  [{mark}] {r.factor.value:<23} confidence {r.confidence:.2f}")
        print(f"           {r.evidence}")

    outcome = decide(ctx, DEFAULT_POLICY)
    print("\nOUTPUT: the decision")
    print(f"  action      {outcome.action.value}")
    print(f"  confidence  {outcome.confidence:.2f}")
    print(f"  rationale   {outcome.rationale}")


def main() -> None:
    show(
        "SCENARIO 1  Several people report the same outage",
        "VPN is down for our whole team, nobody can connect.",
        DecisionContext(
            ticket_id="TCK-1001",
            extracted=ticket(),
            similar_recent=peers(2),
            now=NOW,
        ),
    )

    show(
        "SCENARIO 2  Blocking severity, on a ticket that could have been auto-closed",
        "URGENT: production is down, I cannot reset my password to get back in.",
        DecisionContext(
            ticket_id="TCK-1002",
            extracted=ticket(
                category=IssueCategory.PASSWORD_ACCOUNT,
                urgency=Urgency.BLOCKING,
                affected_system="SSO portal",
                summary="Cannot reset password, blocked from production.",
                symptom_keywords=["password", "reset", "production down"],
            ),
            templated_fix=TemplatedFix(
                template_id="TPL-PW-RESET",
                category=IssueCategory.PASSWORD_ACCOUNT,
                score=0.96,
            ),
            now=NOW,
        ),
    )

    show(
        "SCENARIO 3  A vague ticket the agent must not guess about",
        "Es funktioniert nicht mehr. Bitte helfen Sie mir.",
        DecisionContext(
            ticket_id="TCK-1003",
            extracted=ticket(
                identity="jonas.weber@corp.de",
                category=IssueCategory.OTHER,
                affected_system=None,
                error_code=None,
                summary="Requester reports something is broken, no system named.",
                symptom_keywords=["funktioniert nicht"],
                language=Language.DE,
                source_channel=SourceChannel.CHAT_WIDGET,
            ),
            now=NOW,
        ),
    )

    show(
        "SCENARIO 4  The same person asking again about the same thing",
        "Immer noch keine Antwort auf mein Zugriffsproblem von letzter Woche.",
        DecisionContext(
            ticket_id="TCK-1004",
            extracted=ticket(
                identity="Anna Müller",
                category=IssueCategory.ACCESS_REQUEST,
                affected_system="Shared drive",
                summary="Repeat request about shared drive access.",
                symptom_keywords=["zugriff", "shared drive"],
                language=Language.DE,
            ),
            requester_history=[
                SimilarTicket(
                    ticket_id="TCK-0870",
                    # Same person, typed differently last time. The normalized
                    # requester ID is what links them.
                    requester_id=normalize_requester_id("anna.mueller@corp.de"),
                    category=IssueCategory.ACCESS_REQUEST,
                    created_at=NOW - timedelta(days=5),
                    score=0.94,
                    summary="Needs shared drive access for Q3",
                )
            ],
            now=NOW,
        ),
    )

    show(
        "SCENARIO 5  Quiet ticket, nothing fires, a human picks it up",
        "My laptop fan is making a rattling noise.",
        DecisionContext(
            ticket_id="TCK-1005",
            extracted=ticket(
                category=IssueCategory.HARDWARE_FAULT,
                affected_system="ThinkPad T14",
                summary="Laptop fan rattles under load.",
                symptom_keywords=["fan", "noise"],
            ),
            volume=VolumeStats(
                category=IssueCategory.HARDWARE_FAULT, recent_count=2, baseline_count=3.0
            ),
            kb_matches=[KBMatch(article_id="KB-220", score=0.38, excerpt="Cleaning laptop vents")],
            now=NOW,
        ),
    )

    print("\n" + "=" * WIDTH)
    print("Every scenario above evaluated all 8 rules and produced one action.")
    print("Re-running this file gives byte-identical output, which is what makes")
    print("a stored decision replayable years later.")
    print("=" * WIDTH)


if __name__ == "__main__":
    main()
