# Decision Log

Product and design decisions that were a choice rather than a consequence of
the locked scope. Each records what was decided, why, and what would change
it. Newest last.

## D1. Summaries are always written in English

**Date:** 2026-09-05, confirmed 2026-09-11

The extraction summary is an internal routing note for the support team and
is always in English, whatever language the ticket was written in. The
detected `language` field is kept, and requester-facing replies are composed
in the requester's language at the point a reply is written.

**Why.** Asking the model to mirror the ticket's language in the summary was
unreliable in both directions: 3 of 6 wrong in live testing, across three
rounds of prompt changes. Language detection itself was reliable (6 of 6).
Fixing the summary to one language removes an unreliable behaviour instead
of papering over it.

**Would change if** the support team reading the queue is German-speaking
only. Then add a separate, deterministic translation step rather than asking
the extraction call to choose.

## D2. Only password and account tickets may be auto-resolved

**Date:** 2026-09-05, confirmed 2026-09-11

`AUTO_RESOLVABLE_CATEGORIES` contains only `password_account`. Every other
category goes to a human or to self-service deflection, even with a confident
template match.

**Why.** Auto-resolution closes a ticket with no human involved, so the set
of categories it applies to is the agent's blast radius. Password resets and
unlocks are standard, reversible, and low-risk. A wrong auto-close of a
hardware or software fault leaves someone with a broken tool and a closed
ticket.

**Would change if** a category shows a sustained, measured auto-resolve
accuracy on real traffic. Widening the list is a policy change, reviewed as
one, never a tuning tweak.

## D3. Golden labels reviewed by AI-assisted consensus, human review still owed

**Date:** 2026-09-11

The project owner could not do the human label review, so an AI-assisted
consensus review was run instead (method and every decision in
`data/golden/LABELING_GUIDE.md`). One label changed (G060).

**Why.** Better than no review, and fully documented, but the reviewer is the
same AI that wrote the labels. Any accuracy figure quoted from this project
should say it rests on AI-reviewed labels.

**Would change** the moment a human reviews the set.

## D4. Known policy gap: general requests are asked for clarification

**Date:** 2026-09-11

A ticket that asks for something without reporting a fault ("can IT
recommend a headset?") names no affected system, so the missing-information
rule fires and the requester is asked for details. Routing it to a person
would be better.

**Why not fixed yet.** The decision layer cannot currently tell a request
from a fault. Fixing it properly needs that signal from extraction, and it
was found during a label review, which is the wrong moment to change policy.

## D5. Provider account identifiers are redacted at the source

**Date:** 2026-09-11

OpenAI error messages include the organisation ID. The LLM client now
replaces it with `org-REDACTED` before the message is stored anywhere, so it
never reaches traces, reports, or logs. Two evaluation reports committed
before this change contained it and were redacted in the working tree.
