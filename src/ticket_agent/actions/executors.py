"""What the agent actually does once a decision is made.

The decision layer chooses an action. This layer carries it out, and the two
are kept apart on purpose: a decision is a judgement that must be auditable
and replayable, while an execution is a side effect on the outside world that
either happened or did not.

Every executor is deliberately inert here. Sending mail, opening an incident
and paging an on-call rota are integrations this project does not own, so each
executor composes exactly what would be sent and reports it, and a real
deployment swaps in a transport. That keeps the composed text reviewable and
testable rather than hidden behind a mock.

This is also the one place where requester-facing language matters. Internal
summaries are English by decision D1, but a reply that reaches a person is
written in the language they wrote in.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ticket_agent.decision.context import DecisionContext
from ticket_agent.domain.decision import DecisionOutcome
from ticket_agent.domain.enums import AgentAction, IssueCategory, Language

#: Which team picks a ticket up when a human is needed. A routing table, not a
#: model call: the mapping is policy, and it changes when the org chart does.
ROUTING_TABLE: dict[IssueCategory, str] = {
    IssueCategory.PASSWORD_ACCOUNT: "Identity and Access",
    IssueCategory.ACCESS_REQUEST: "Identity and Access",
    IssueCategory.NETWORK_CONNECTIVITY: "Network Operations",
    IssueCategory.HARDWARE_FAULT: "Workplace Services",
    IssueCategory.SOFTWARE_BUG: "Application Support",
    IssueCategory.OTHER: "Service Desk Triage",
}

ONCALL_CHANNEL = "#it-oncall"
INCIDENT_QUEUE = "incidents"
CLARIFICATION_QUEUE = "awaiting-requester"


class ActionResult(BaseModel):
    """What was done, or what would have been done, and to whom."""

    model_config = ConfigDict(frozen=True)

    action: AgentAction
    #: False when the action could not be carried out. The ticket still has a
    #: decision and a trace; it simply has not been acted on yet.
    executed: bool
    #: One line for a human reading the queue.
    detail: str
    #: Queue, team or channel this went to, when it went anywhere.
    target: str | None = None
    #: Text addressed to the requester, in their own language, or None when
    #: this action does not write to them.
    reply_text: str | None = None
    reply_language: Language | None = None
    #: True when a person still has to do something.
    requires_human: bool = True
    linked_ticket_ids: list[str] = Field(default_factory=list)


class UnsupportedActionError(RuntimeError):
    """Raised for an action that is not a per-ticket outcome."""


def _bilingual(language: Language, english: str, german: str) -> str:
    return german if language is Language.DE else english


class ActionExecutor:
    """Carries out the eight per-ticket actions.

    `TREND_REPORTING` is not here. It is an aggregate over resolved tickets,
    surfaced on a dashboard, and no single ticket can select it. Asking this
    executor for it is a programming error, so it raises rather than inventing
    a no-op that would look like success in an audit record.
    """

    def __init__(self, *, now: datetime | None = None) -> None:
        self._now = now

    def execute(self, outcome: DecisionOutcome, context: DecisionContext) -> ActionResult:
        handler = {
            AgentAction.AUTO_RESOLVE: self._auto_resolve,
            AgentAction.ROUTE_WITH_CONTEXT: self._route,
            AgentAction.PRIORITY_ESCALATION: self._escalate,
            AgentAction.REQUEST_CLARIFICATION: self._clarify,
            AgentAction.FLAG_POTENTIAL_INCIDENT: self._incident,
            AgentAction.SLA_RISK_FLAGGING: self._sla,
            AgentAction.SELF_SERVICE_DEFLECTION: self._deflect,
            AgentAction.DUPLICATE_DETECTION: self._duplicate,
        }.get(outcome.action)
        if handler is None:
            raise UnsupportedActionError(
                f"{outcome.action.value} is not a per-ticket action and cannot be executed"
            )
        return handler(outcome, context)

    def _auto_resolve(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        fix = ctx.templated_fix
        if fix is None:
            # The decision said auto-resolve but the template is gone. Refusing
            # is right: closing a ticket with no reply is worse than routing it.
            return ActionResult(
                action=outcome.action,
                executed=False,
                detail="No templated fix available at execution time, needs a human",
                target=ROUTING_TABLE[ctx.extracted.category],
            )
        language = ctx.extracted.language
        reply = _bilingual(
            language,
            f"{fix.body}\n\nThis ticket has been resolved automatically. "
            f"Reply to reopen it if the problem persists.",
            f"{fix.body}\n\nDieses Ticket wurde automatisch geloest. "
            f"Antworten Sie auf diese Nachricht, falls das Problem weiterhin besteht.",
        )
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail=f"Closed with template {fix.template_id}",
            target="resolved",
            reply_text=reply,
            reply_language=language,
            requires_human=False,
        )

    def _route(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        team = ROUTING_TABLE[ctx.extracted.category]
        return ActionResult(
            action=outcome.action,
            executed=True,
            # The point of this action is that the human does not re-read the
            # raw ticket, so the summary travels with it.
            detail=f"Routed to {team} with: {ctx.extracted.summary}",
            target=team,
        )

    def _escalate(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        team = ROUTING_TABLE[ctx.extracted.category]
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail=(
                f"Paged {ONCALL_CHANNEL} and routed to {team}. "
                f"Urgency {ctx.extracted.urgency.value}: {ctx.extracted.summary}"
            ),
            target=ONCALL_CHANNEL,
        )

    def _clarify(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        language = ctx.extracted.language
        # Name what is missing rather than asking an open question, because a
        # vague reply to a vague ticket just costs another round trip.
        missing = _bilingual(
            language,
            "which system or application is affected, and any error message you see",
            "welches System oder welche Anwendung betroffen ist und welche Fehlermeldung "
            "angezeigt wird",
        )
        reply = _bilingual(
            language,
            f"Thanks for your ticket. To help quickly, could you tell us {missing}? "
            f"The ticket stays open in the meantime.",
            f"Vielen Dank fuer Ihre Meldung. Damit wir schnell helfen koennen: Koennen Sie "
            f"uns mitteilen, {missing}? Das Ticket bleibt so lange offen.",
        )
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail="Asked the requester for the missing details, ticket held open",
            target=CLARIFICATION_QUEUE,
            reply_text=reply,
            reply_language=language,
        )

    def _incident(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        related = [t.ticket_id for t in ctx.similar_recent]
        requesters = {t.requester_id for t in ctx.similar_recent} | {ctx.extracted.requester_id}
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail=(
                f"Raised one incident for {len(requesters)} requesters "
                f"reporting {ctx.extracted.category.value}"
            ),
            target=INCIDENT_QUEUE,
            linked_ticket_ids=related,
        )

    def _sla(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        team = ROUTING_TABLE[ctx.extracted.category]
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail=f"Flagged to {team} as approaching its resolution target",
            target=team,
        )

    def _deflect(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        if not ctx.kb_matches:
            return ActionResult(
                action=outcome.action,
                executed=False,
                detail="No knowledge base article available at execution time, needs a human",
                target=ROUTING_TABLE[ctx.extracted.category],
            )
        best = max(ctx.kb_matches, key=lambda m: m.score)
        language = ctx.extracted.language
        reply = _bilingual(
            language,
            f"This looks like a known question. {best.title}: {best.excerpt}\n\n"
            f"If that does not solve it, reply and a colleague will pick it up.",
            f"Das ist eine haeufige Frage. {best.title}: {best.excerpt}\n\n"
            f"Falls das nicht hilft, antworten Sie einfach und ein Kollege uebernimmt.",
        )
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail=f"Sent {best.article_id} for self-service, ticket held open",
            target="deflected",
            reply_text=reply,
            reply_language=language,
        )

    def _duplicate(self, outcome: DecisionOutcome, ctx: DecisionContext) -> ActionResult:
        prior = [t.ticket_id for t in ctx.requester_history]
        # Linked, never merged. Ticket-to-ticket similarity overlaps (D7), so a
        # wrong link has to stay visible and reversible.
        return ActionResult(
            action=outcome.action,
            executed=True,
            detail=(
                f"Linked to the requester's earlier ticket(s): {', '.join(prior) or 'none found'}"
            ),
            target=ROUTING_TABLE[ctx.extracted.category],
            linked_ticket_ids=prior,
        )
