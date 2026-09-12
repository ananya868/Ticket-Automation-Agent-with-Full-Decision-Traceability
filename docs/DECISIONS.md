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

## D6. Retrieval thresholds are measured, not chosen

**Date:** 2026-09-12

Deflection fires at 0.42 and auto-resolve at 0.52. Both come from
`scripts/calibrate_retrieval.py` against a calibration query set that is
deliberately separate from the golden tickets.

**Why.** The original values (0.85 and 0.80) were written before any embedding
existed, assuming similarity behaves like a probability. It does not. Measured
on 22 queries, correct articles scored 0.475 to 0.785 while irrelevant ones
topped out at 0.361, so **the old 0.85 threshold would have meant self-service
deflection never fired once in production**. The same held for templates:
correct matches ran 0.593 to 0.725 against an 0.80 threshold.

Each adopted value is the midpoint of the gap rather than the F1-optimal
point, which sits exactly on the highest wrong answer and would start firing
on one slightly better negative.

Retrieval quality itself: recall@1 of 16/16, including German questions
finding German articles.

The golden set's synthetic context scores were rescaled onto this measured
scale (`scripts/rescale_golden_scores.py`, set version 1.2.0). The oracle test
proves no expected action changed.

**Would change if** the knowledge base grows or the embedding model changes.
Both shift the distribution, so recalibrate and re-record rather than nudging
a number.

## D7. Duplicate detection cannot rely on similarity alone

**Date:** 2026-09-12

Duplicate and incident thresholds are both 0.56, and this is the weakest part
of the policy. Unlike the knowledge base, ticket-to-ticket scores **overlap**:

- genuine duplicates scored 0.546 to 0.779
- different faults on the same device reached 0.856 ("printer prints blank
  pages" against "printer is out of paper")

No threshold separates them. 0.56 trades recall for precision, and the chosen
action links tickets rather than merging them, so a wrong link is visible and
reversible rather than silently closing a real problem.

**What would fix it**, in rough order of cost: requiring symptom-keyword
overlap as a second signal, comparing the affected system as well as the text,
or asking the premium model to judge only the borderline band, in the same
spirit as the ambiguity escalation in extraction.

**Not fixed now** because it needs its own labelled pair set and its own
measurement, and inventing a cleverer threshold would only hide the overlap.

## D8. The semantic cache is gated by specifics, not by similarity alone

**Date:** 2026-09-12

A cache hit needs two independent agreements: embedding similarity at or above
0.80, **and** both texts naming the same numbers and the same systems.

**Why.** Similarity on its own is unsafe here, and the calibration shows it
plainly:

| pair | similarity | same ticket? |
|------|-----------|--------------|
| printer on floor 2 jammed / floor 3 jammed | **0.954** | no |
| I cannot log in to the intranet / I am unable to log in to the intranet | 0.959 | yes |
| finance shared drive / HR shared drive | 0.795 | no |
| I forgot my password / I have forgotten my password | 0.925 | yes |

The two printers score higher than five of the six genuine paraphrases. No
threshold separates them, and unlike a retrieval mistake a cache mistake is
not a weaker suggestion: it replaces the model's reading, so the ticket gets
the wrong floor attached and the audit record says the agent read it that way.

What distinguishes those pairs is not meaning but specifics, which are
deterministic and free to check. With the guard in place, all 6 paraphrases
are reusable and every different-ticket pair is refused, either by the guard
(numbers or systems disagree) or by the threshold.

**Trade-offs accepted.** The system vocabulary is a literal list, so an unknown
product name is not protected by the guard, only by the threshold and the
number check. The guard errs toward rejecting, and a rejection costs one
ordinary model call.

**Would change if** the miss rate proves expensive in real traffic, in which
case the honest fix is a better discriminator (entity extraction over the
ticket text) rather than a lower threshold.

## D9. Classification rides along with extraction, not a node of its own

**Date:** 2026-09-12

The graph has four nodes: intake, extract, decide, act. The scope calls the
first "intake/classification", but no separate classification call is made.
The extraction call returns the category along with the other 11 fields.

**Why.** A second model call per ticket would roughly double the cost of the
cheapest path in the pipeline, to fill in a box on an architecture diagram.
The category is a field the same call already produces reliably (91.7% on the
golden set). The intake node is real work, just not model work: it accepts
the ticket, validates it is processable, and opens the per-ticket cost
budget.

**Would change if** classification accuracy needed a different model from
extraction, or if a cheap classifier could route most tickets away from the
expensive call entirely, which is the case where two calls beat one.

## D10. What was decided and what was done are stored separately

**Date:** 2026-09-12

`decision_traces` holds judgements. `action_executions` holds side effects,
each pointing at the decision it came from.

**Why.** They have different truth conditions. A decision is true when it is
made, and stays true; it must be append-only to be evidence. An action either
happened or did not, and can fail long after a perfectly good decision. One
table would force either mutating an audit record when a send fails, or
losing the fact that a ticket was decided but never acted on, which is
precisely the state someone chasing a complaint needs to find.

The action node is skipped entirely when no executor is configured, which is
how evaluation runs: they measure decisions, and firing side effects for 60
synthetic tickets would be noise.
