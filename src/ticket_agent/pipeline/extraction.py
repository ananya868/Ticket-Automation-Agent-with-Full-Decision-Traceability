"""The extraction node: raw ticket text in, 12 validated fields out.

Two boundaries are enforced here.

First, the model is only asked for things that require reading the text. The
requester ID, creation timestamp, source channel, and attachment flag are all
facts the system already knows, so they are merged in from the raw ticket
rather than invented by a model that could get them wrong.

Second, the model's output is schema-validated before it goes anywhere. An
out-of-taxonomy category or a malformed timestamp fails here, at the edge,
rather than travelling into the decision layer as a plausible-looking value.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from ticket_agent.cache.semantic import SemanticCache
from ticket_agent.domain.enums import IssueCategory, Language, ModelTier, Urgency
from ticket_agent.domain.ticket import (
    ExtractedTicket,
    RawTicket,
    normalize_requester_id,
)
from ticket_agent.llm.client import LLMCallError, LLMResult, StructuredLLM
from ticket_agent.llm.router import ModelRouter, RoutingDecision
from ticket_agent.resilience.budget import CostBudget, estimate_call_cost

SYSTEM_PROMPT = """\
You read internal IT helpdesk tickets and extract structured fields.

Tickets arrive in German or English.

Rules you must follow:

1. affected_system is the product, service, application, or device the ticket
   is about. Any named thing counts: VPN, Outlook, the shared drive, the
   intranet portal, a laptop model. Set it to null only when the ticket names
   nothing at all. Never guess a system from the category alone.
2. error_code is the literal error text or code the requester quoted. If they
   did not quote one, set it to null. Do not paraphrase an error into a code.
3. urgency is "blocking" only when the requester cannot work at all or says
   production is down. "high" needs explicit urgency words like urgent, asap
   or dringend, a deadline today, or the requester saying they tried several
   times to fix it themselves. A fault that recurs is NOT high by itself:
   words like still, keeps, again, immer noch or staendig describe the
   problem, not its urgency. Most faults, even annoying ones, are "normal".
   "low" is for explicitly relaxed requests like "no rush" or "keine Eile".
4. language is the language the REQUESTER wrote in, detected from the ticket
   text alone. It is not a preference and not the language of your output.
   Report it accurately: replies to the requester are composed in it later.
5. summary is your own short paraphrase of the problem, at most two sentences.
   Never copy the ticket text verbatim. ALWAYS write the summary in English,
   whatever language the ticket is in. The summary is an internal routing note
   read by the support team, not text shown to the requester.
6. symptom_keywords are short searchable tags, lowercase, at most 6. Prefer the
   English technical term where one exists, so German and English tickets about
   the same fault match each other.
7. first_occurrence_iso is an ISO 8601 timestamp for when the problem started,
   if the ticket says. Resolve relative phrases like "since yesterday" or "seit
   gestern" against the ticket creation time given in the user message. If the
   ticket does not say, set it to null.
8. Set ambiguous to true when the ticket is too vague to act on, or when you
   had to choose between categories without clear evidence.

Categories: access_request, hardware_fault, software_bug, password_account,
network_connectivity, other. Use "other" rather than forcing a poor fit.

Worked examples. Note that the summary is in English in every case,
including for German tickets, while the language field records what the
requester actually wrote in.

Ticket: "Mein VPN bricht seit gestern alle 10 Minuten ab. Fehler:
ERR_TUNNEL_TIMEOUT. Ich kann nicht arbeiten."
  category: network_connectivity
  affected_system: "VPN"
  urgency: blocking
  language: de
  summary: "VPN has been dropping every 10 minutes since yesterday with
    ERR_TUNNEL_TIMEOUT, blocking all work."
  error_code: "ERR_TUNNEL_TIMEOUT"
  symptom_keywords: ["vpn", "disconnect", "timeout"]
  ambiguous: false

Ticket: "Password reset isn't working, tried 3 times this morning."
  category: password_account
  affected_system: null
  urgency: high
  language: en
  summary: "Password reset has failed three times this morning."
  error_code: null
  symptom_keywords: ["password", "reset", "repeated failure"]
  ambiguous: false

Ticket: "Ich brauche Zugriff auf das gemeinsame Laufwerk fuer das Q3-Projekt."
  category: access_request
  affected_system: "gemeinsames Laufwerk"
  urgency: normal
  language: de
  summary: "Requests access to the shared drive for the Q3 project."
  error_code: null
  symptom_keywords: ["access", "shared drive"]
  ambiguous: false

Ticket: "My Workday password expired and now I can't sign in to it."
  category: password_account
  affected_system: "Workday"
  urgency: normal
  language: en
  summary: "Workday password has expired, requester cannot sign in."
  error_code: null
  symptom_keywords: ["password", "expired", "workday"]
  ambiguous: false

Ticket: "OneNote keeps freezing whenever I switch between notebooks."
  category: software_bug
  affected_system: "OneNote"
  urgency: normal
  language: en
  summary: "OneNote freezes when switching notebooks."
  error_code: null
  symptom_keywords: ["onenote", "freeze", "notebook"]
  ambiguous: false

Ticket: "it broke again, pls fix"
  category: other
  affected_system: null
  urgency: normal
  language: en
  summary: "Requester reports a recurring problem but names no system."
  error_code: null
  symptom_keywords: ["unspecified"]
  ambiguous: true
"""


class TicketExtraction(BaseModel):
    """What the model is asked to produce.

    Deliberately not `ExtractedTicket`. This holds only the fields that require
    reading the ticket text.
    """

    category: IssueCategory
    affected_system: str | None = Field(description="System or asset named in the ticket, or null")
    urgency: Urgency
    # The description travels to the model as part of the JSON schema, which is
    # a stronger signal than the prose rules alone, so both say the same thing.
    # Asking the model to mirror the ticket's language here was unreliable in
    # both directions, so the summary is fixed to one language and the
    # requester-facing language is handled where a reply is composed.
    summary: str = Field(
        description=(
            "Your own one or two sentence paraphrase, reworded rather than copied "
            "from the ticket. ALWAYS in English, including for German tickets. "
            "This is an internal routing note, not requester-facing text."
        )
    )
    first_occurrence_iso: str | None = Field(
        description="ISO 8601 timestamp the problem started, or null"
    )
    error_code: str | None = Field(description="Literal error text or code, or null")
    symptom_keywords: list[str]
    language: Language
    ambiguous: bool = Field(description="True when the ticket is too vague to act on confidently")


class ExtractionOutcome(BaseModel):
    """The validated ticket plus the cost of producing it."""

    model_config = {"frozen": True}

    extracted: ExtractedTicket
    ambiguous: bool
    model_tier: ModelTier
    model_name: str
    routing_reason: str
    escalated: bool
    #: Premium confirmation was attempted and failed, so the cheap-tier result
    #: was kept instead of being discarded.
    escalation_failed: bool = False
    #: Answered from the semantic cache, with no model call at all.
    from_cache: bool = False
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_usd: float
    latency_ms: float
    attempts: int


def build_user_prompt(ticket: RawTicket) -> str:
    """The per-ticket half of the prompt.

    Kept separate from the system prompt so the static half (taxonomy, rules)
    stays byte-identical across tickets and can be served from the provider's
    prompt cache.
    """
    return (
        f"Ticket creation time: {ticket.created_at.isoformat()}\n"
        f"Source channel: {ticket.source_channel.value}\n"
        f"Attachment provided: {'yes' if ticket.has_attachment else 'no'}\n"
        f"Requester: {ticket.requester_identity}\n"
        f"\nTicket text:\n{ticket.body}"
    )


def _parse_first_occurrence(raw: str | None, ticket: RawTicket) -> datetime | None:
    """Parse the model's timestamp, discarding anything implausible.

    A first occurrence after the ticket was filed is impossible, and a model
    that produces one has hallucinated rather than read. Dropping the field is
    safer than carrying a wrong timestamp into SLA arithmetic.
    """
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ticket.created_at.tzinfo)
    if parsed > ticket.created_at:
        return None
    return parsed


def to_extracted_ticket(extraction: TicketExtraction, ticket: RawTicket) -> ExtractedTicket:
    """Merge what the model read with what the system already knew."""
    return ExtractedTicket(
        # From the model, because they require reading the text.
        category=extraction.category,
        affected_system=extraction.affected_system or None,
        urgency=extraction.urgency,
        # Over-long answers are truncated rather than rejected, so an otherwise
        # valid extraction does not cost the ticket its whole result.
        summary=extraction.summary[:400],
        first_occurrence=_parse_first_occurrence(extraction.first_occurrence_iso, ticket),
        error_code=extraction.error_code or None,
        symptom_keywords=extraction.symptom_keywords[:12],
        language=extraction.language,
        # From the system, because it already knows them for certain.
        requester_identity=ticket.requester_identity,
        requester_id=normalize_requester_id(ticket.requester_identity),
        created_at=ticket.created_at,
        source_channel=ticket.source_channel,
        has_attachment=ticket.has_attachment,
    )


def _call(
    llm: StructuredLLM,
    budget: CostBudget | None,
    *,
    system: str,
    user: str,
    route: RoutingDecision,
) -> LLMResult:
    """One model call, refused up front if it could breach the cost ceiling."""
    if budget is not None:
        budget.ensure_affordable(
            estimate_call_cost(route.model, system, user),
            what=f"{route.tier.value} call to {route.model}",
        )
    result = llm.complete(
        system=system, user=user, schema=TicketExtraction, model=route.model, tier=route.tier
    )
    if budget is not None:
        budget.charge(result.cost_usd)
    return result


def extract(
    ticket: RawTicket,
    llm: StructuredLLM,
    router: ModelRouter | None = None,
    *,
    force_baseline: bool = False,
    budget: CostBudget | None = None,
    cache: SemanticCache | None = None,
) -> ExtractionOutcome:
    """Extract the 12 fields, escalating tiers only when warranted.

    Costs from every attempt are summed, including a cheap attempt that was
    later superseded. Charging only for the winning call would understate the
    optimized pipeline and flatter the cost comparison.

    With a `budget`, every call is checked against the per-ticket ceiling
    before it is made, and `CostCeilingExceeded` is raised instead of calling.

    If the premium confirmation fails but the cheap tier already produced a
    valid answer, that answer is kept. Discarding it would send a blocking
    ticket to the generic fallback queue and lose its urgency, which is worse
    than acting on an unconfirmed read.
    """
    router = router or ModelRouter()
    system = SYSTEM_PROMPT
    user = build_user_prompt(ticket)

    if force_baseline:
        # Baseline run: premium for everything, no escalation logic at all.
        route = router.baseline()
        result = _call(llm, budget, system=system, user=user, route=route)
        return ExtractionOutcome(
            extracted=to_extracted_ticket(result.parsed, ticket),
            ambiguous=result.parsed.ambiguous,
            model_tier=result.tier,
            model_name=result.model,
            routing_reason=route.reason,
            escalated=False,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cached_input_tokens=result.cached_input_tokens,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
            attempts=1,
        )

    # Checked before any model call, and never in baseline mode: the baseline
    # exists to price an unoptimised pipeline, so caching would flatter it.
    if cache is not None:
        hit = cache.get(ticket.body)
        if hit is not None:
            cached = cache.parse_hit(hit, TicketExtraction)
            if cached is not None:
                return ExtractionOutcome(
                    extracted=to_extracted_ticket(cached, ticket),
                    ambiguous=cached.ambiguous,
                    model_tier=ModelTier.CACHED,
                    model_name=f"cache:{hit.key}",
                    routing_reason=(
                        f"reused an earlier reading at {hit.similarity:.3f} similarity, "
                        f"no model call made"
                    ),
                    escalated=False,
                    from_cache=True,
                    input_tokens=0,
                    output_tokens=0,
                    cached_input_tokens=0,
                    cost_usd=0.0,
                    latency_ms=0.0,
                    attempts=0,
                )

    spent: list[LLMResult] = []
    route = router.initial()
    result: LLMResult | None = None
    # Counted before the call, so a failed attempt still shows up in the audit
    # record. An attempt that produced nothing is what a spend review needs.
    attempts = 1

    try:
        result = _call(llm, budget, system=system, user=user, route=route)
        spent.append(result)
    except LLMCallError:
        pass  # the escalation below is the recovery path for a failed cheap call

    escalation = router.escalation(
        parse_failed=result is None,
        model_flagged_ambiguous=bool(result and result.parsed.ambiguous),
        urgency=result.parsed.urgency if result else None,
    )
    escalation_failed = False

    if escalation is not None:
        attempts += 1
        try:
            premium = _call(llm, budget, system=system, user=user, route=escalation)
        except LLMCallError:
            if result is None:
                raise  # neither tier produced anything usable
            escalation_failed = True
            route = RoutingDecision(
                model=route.model,
                tier=route.tier,
                reason=(
                    f"{escalation.reason}, but the premium tier failed, so the "
                    f"cheap-tier result was kept"
                ),
            )
        else:
            spent.append(premium)
            result, route = premium, escalation

    if result is None:  # pragma: no cover - a failed cheap call always escalates
        raise LLMCallError("extraction produced no result and no escalation ran")

    if cache is not None:
        # Storing is best effort. A cache that cannot write must not stop a
        # ticket that has already been read successfully.
        cache.put(ticket.body, result.parsed)

    return ExtractionOutcome(
        extracted=to_extracted_ticket(result.parsed, ticket),
        ambiguous=result.parsed.ambiguous,
        model_tier=result.tier,
        model_name=result.model,
        routing_reason=route.reason,
        escalated=escalation is not None and not escalation_failed,
        escalation_failed=escalation_failed,
        input_tokens=sum(r.input_tokens for r in spent),
        output_tokens=sum(r.output_tokens for r in spent),
        cached_input_tokens=sum(r.cached_input_tokens for r in spent),
        cost_usd=sum(r.cost_usd for r in spent),
        latency_ms=sum(r.latency_ms for r in spent),
        attempts=attempts,
    )
