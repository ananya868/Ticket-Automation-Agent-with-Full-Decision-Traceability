# Golden Set Labeling Guide

Every label in `golden_v1.json` follows these rules. They are written down
before any evaluation run so the labels cannot drift toward whatever the model
happens to produce.

## Provenance and review status

The tickets in v1 are synthetic, and the first-pass labels were written by the
same assistant that wrote the extraction prompt. That is a known source of
bias: the labeler and the system share assumptions. Two mitigations are in
place, and one is still owed:

1. **Done.** No ticket body reuses or paraphrases a few-shot example from the
   extraction prompt. A test enforces this.
2. **Done.** Every action label is checked against the decision engine using
   perfect extracted fields (the oracle test). A label the engine cannot reach
   from correct inputs fails CI.
3. **Partly done.** An AI-assisted consensus review ran in v1.1 (below). A
   human review is still the gold standard and has not happened. Reported
   accuracy should say which review it rests on.

| Reviewer | Date | Cases reviewed | Labels changed |
|----------|------|----------------|----------------|
| Claude (AI assistant, not a human) | 2026-09-11 | all 60; 10 flags on 7 cases adjudicated | 1 (G060) |
| Human reviewer | pending | | |

## Review v1.1: AI-assisted consensus review

**Who.** The same AI assistant that wrote the labels. This reduces the
labeler's bias but cannot remove it, which is why the human row above stays
open.

**Method.** Two model tiers (gpt-4o-mini, routed, and gpt-4o, premium) each
read all 60 tickets independently in runs `opt-20260910T203020` and
`bas-20260910T203017`. Their extractions were read back from the audit store.
A label was flagged for re-examination only where **both** tiers disagreed
with it on the same field. Fallback decisions were excluded, since a
fallback is not a model's reading of the ticket.

**Decision rule, fixed before looking at the flags.** A label changes only if
it contradicts this guide or the scope definitions. Two models agreeing with
each other is a reason to look, never a reason to change. Otherwise the
review would tune the test set toward the model it is meant to measure.

| Case | Field | Label | Both tiers said | Decision | Reason |
|------|-------|-------|-----------------|----------|--------|
| G006 | category | software_bug | network_connectivity | Kept | SAP being down is an application outage; the fix belongs to the SAP team. The tiers appear to read "outage" as network. |
| G010 | category | software_bug | network_connectivity | Kept, noted | Dropped calls are often network-caused, so the model reading is defensible, but the label does not contradict the guide. Genuinely ambiguous. |
| G030 | urgency, action | normal, request_clarification | blocking, priority_escalation | Kept, noted | "Nothing works here" does not state that the requester cannot work. Defensible either way; escalating would be the safer error. |
| G034, G035 | urgency | high | normal | Kept, noted | This guide says repeated failed attempts are high. The calibrated extraction prompt narrows high to repeated attempts to fix the problem, which diverges from this guide. Recorded as a known prompt and guide mismatch and left alone, to avoid tuning the prompt against the test set. It does not affect either action. |
| G046 | category, action | network_connectivity, sla_risk_flagging | hardware_fault, route_with_context | Kept | A dead desk port is fixed by the network team patching or enabling it, and this guide labels the category the fix belongs to. |
| G060 | affected system, action | ["headset"], route_with_context | none, request_clarification | **Changed** | The scope defines the field as the *affected* system or asset. A headset the requester wants to buy is not affected. The original label was wrong. |

**Consequences recorded, not fixed.** G060 exposes a policy gap: a general
request with nothing broken falls into the missing-information rule and is
asked for clarification, when routing it to a person would be better. Fixing
it needs a way to tell requests from faults, and is logged in
`docs/DECISIONS.md` rather than changed during a label review.

## Field rules

**category.** The single best fit from the taxonomy. When a ticket touches two
categories, label the one the fix belongs to: "I cannot log in to Outlook
because my password expired" is `password_account`, not `software_bug`. Use
`other` when nothing fits; never force a poor fit.

**affected_system_any.** Every reasonable way to name the system, lowercase,
German and English. Scoring accepts the extraction if it contains any alias or
is contained by one. An empty list means the ticket names nothing, and the
extraction must return null. A vague reference ("my computer", "it") does not
count as naming a system.

**urgency.**
- `blocking`: the requester cannot work at all, or production is down.
- `high`: explicit urgency words (urgent, dringend, asap), repeated failed
  attempts, or a deadline today.
- `normal`: everything else, including polite requests.
- `low`: explicitly not urgent ("whenever you get a chance", "keine Eile").

**language.** The language the requester wrote in.

**error_code.** The literal code or error string quoted in the ticket, exactly
as written. Null when no code is quoted. A description of an error ("it says
something about a certificate") is not a code.

**has_first_occurrence.** True only when the ticket states when the problem
began ("since yesterday", "seit Montag", "this morning"). The value is not
scored, only its presence, because resolving "Monday" is ambiguous by design.

**ambiguous.** True only when the ticket is too vague to act on. A short
ticket is not automatically ambiguous; "Outlook crashes on start" is short and
perfectly clear.

## Action rules

The expected action is whatever the decision policy in
`src/ticket_agent/decision/` should select given perfect extraction and the
case's retrieval context. The label records the intended behaviour of the
system, not a guess about what a model will output.

Near-miss cases are deliberate. A KB article at 0.80 (threshold 0.85), a
duplicate from 10 days ago (window 7), a volume jump from 1 to 3 (floor 5):
these exist to catch thresholds that are off by one or silently loosened.

Each case's `notes` explain which factor should fire and, for conflict cases,
which factor it outranks.
