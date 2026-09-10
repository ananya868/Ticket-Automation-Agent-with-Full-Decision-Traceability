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
3. **Owed.** A human reviewer should read every case and its `notes`, and
   either confirm or correct the label. Until that happens, reported accuracy
   is provisional. Record the review below.

| Reviewer | Date | Cases reviewed | Labels changed |
|----------|------|----------------|----------------|
| (pending) |      |                |                |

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
