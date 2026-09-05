# Ticket Automation Agent with Full Decision Traceability

Locked scope. Everything here is a fixed decision, not a suggestion. `[X]` / `[N]`
placeholders are filled in only from real build and evaluation runs, never estimated.

## 1. Identity

- **Name:** Ticket Automation Agent with Full Decision Traceability
- **One-liner:** An AI agent that reads incoming tickets, classifies and extracts key
  details, then auto-resolves or routes them to the right team, with every decision
  logged for full audit traceability.
- **Positioning:** New portfolio project, complementary to (and distinct from) the
  Autonomous Invoice Intake Agent (single-document processing) and the QA Action System
  (single-turn natural-language action dispatcher). This project generalizes that
  architecture pattern to continuous, multi-type, multi-outcome ticket processing.
- **Target market:** German AI/ML Werkstudent and internship roles. Designed against the
  "Pattern A, Internal Workflow/Process Automation Agent" cluster (~28 of 89 analyzed
  German AI/ML job postings, the largest single cluster).

## 2. Why this project exists

Ticket classification and routing is a commodity portfolio project. The differentiator is
not the routing mechanic, it is the hard, German-market-specific problem layered on top:
auditable decision traceability, motivated by EU AI Act Article 50 transparency
requirements (in force since August 2026).

Core insight: German enterprises stall AI pilots because Legal and Risk cannot answer
"how often is this agent wrong, and can we reconstruct why it made a given decision months
later?" This project answers that by logging every decision (retrieved context, confidence
score, chosen action rationale) in a structured, queryable, audit-ready way from day one.

Alternatives considered and set aside:

- Betriebsrat co-determination compliance (a data architecture and privacy engineering
  problem, not AI-native).
- Sovereign / self-hosted LLM deployment (needs fine-tuning and GPU infrastructure).
- German-language RAG grounding faithfulness evaluator (needs hand-labeled German data and
  evaluator calibration).

Traceability was chosen because it is AI-relevant, German-market-relevant, and buildable
with API-based models only.

## 3. Domain and input

- **Domain:** Internal IT / software helpdesk (Jira Service Desk or Zendesk style queue).
- **Input:** Unstructured ticket text from email, web form, or chat widget. Examples:
  - "My VPN keeps disconnecting every 10 minutes since yesterday."
  - "I need admin access to the shared drive for the Q3 project."
  - "Password reset is not working, tried 3 times."
- **Bilingual requirement:** The pipeline must handle German and English ticket text. This
  is a deliberate market-fit decision, not an incidental feature.

## 4. Data points extracted per ticket (12)

1. Requester identity (name/email, synthetic in the dataset)
2. Consistent requester ID (normalized across naming variants)
3. Issue category (access request, hardware fault, software bug, password/account,
   network connectivity, and so on)
4. Affected system or asset (VPN, app name, laptop, shared drive)
5. Urgency/severity signal (explicit words like "urgent", "blocking", or implicit signals
   such as repeated failed attempts)
6. Agent-generated free-text summary (a short paraphrase, not the raw ticket text)
7. Date/time of first occurrence if mentioned ("since yesterday", "this morning")
8. Ticket creation timestamp
9. Error message or error code, if present
10. Symptom keywords, compact searchable tags ("VPN", "disconnect", "intermittent") used
    for knowledge-base matching and duplicate detection
11. Source channel (email / web form / chat widget)
12. Attachment/evidence flag (screenshot, log file, error export)

## 5. Decision factors checked (8)

1. Known, templated issue type with a standard fix, eligible for auto-resolution.
2. Severity/urgency above threshold ("blocking", "production down"), forced escalation
   regardless of category.
3. Required information missing (no system named, no error message), route to a
   clarification queue instead of guessing.
4. Pattern matches multiple recent tickets, flag as potential incident.
5. Ticket age vs category-specific SLA target (reference table mapping category to target
   resolution time, for example password reset 2 hrs, hardware fault 24 hrs), SLA risk
   flagging before breach.
6. Similarity score against knowledge-base articles, above threshold means eligible for
   self-service deflection.
7. Existing open or recent ticket from the same requester with matching symptoms (requester
   ID plus symptom keywords, for example within the last 7 days), duplicate detection.
8. Category volume vs rolling baseline, feeding both incident flagging (sudden spike) and
   the trend dashboard.

## 6. Actions the agent can take (9, locked)

1. Auto-Resolve
2. Route with Context
3. Priority Escalation
4. Request Clarification
5. Flag as Potential Incident
6. SLA Risk Flagging
7. Self-Service Deflection
8. Duplicate / Repeat-Requester Detection
9. Trend / Root-Cause Reporting Dashboard (a real, visible Streamlit dashboard, not just
   backend aggregation)

## 7. Architecture

LangGraph, 4 nodes:

1. Intake / classification
2. Extraction (the 12 data points)
3. Decision (the 8 factors)
4. Action (executes one of the 9 actions, exposed via MCP)

This mirrors the Invoice Intake Agent architecture for portfolio consistency.

- **Vector DB:** Qdrant, for knowledge-base similarity search and duplicate detection.
- **Cache:** Redis, semantic caching for repeat classification lookups.
- **API:** FastAPI.
- **Dashboard:** Streamlit, for the trend/root-cause action.
- **Observability:** Langfuse (self-hosted), instrumenting all 4 nodes, tracking per-ticket
  cost, per-node latency, and route/action decisions.
- **CI/CD:** GitHub Actions.

### Cost optimization (implemented, not just described)

- Tiered model routing: cheap/fast tier for classification and templated replies, premium
  tier only for ambiguous or high-severity decision-node calls. Largest single cost lever.
- Redis semantic caching of classification results.
- Prompt caching for the static system prompt (taxonomy, few-shot examples, decision rules).
- Structured outputs via Pydantic, capping output token bloat and catching malformed or
  hallucinated extractions before the decision layer.
- Cost claim discipline: any "cut cost by X%" claim is measured against a real baseline run
  (same test set, single premium model for every node), never against generic industry
  numbers.

### Production resilience (replaces load testing, which was dropped)

- Retry with exponential backoff for LLM, API, and tool calls.
- Circuit breakers that stop retrying a failing dependency and fail safe.
- Fallback path on failure: route to a safe default queue rather than continuing with
  corrupted context or losing the ticket.
- Per-ticket cost ceiling / kill-switch that force-escalates runaway loops to a human.
- Fault-injection testing across a test suite, confirming zero silent failures.

### Decision-traceability layer (the core differentiator)

- Every automated decision persists a structured trace record with at minimum: retrieved
  context (KB articles and similar tickets used), the confidence score that triggered the
  decision, and a human-readable rationale for the chosen action.
- Trace records retrievable in under `[X]`ms so an audit query ("show me why ticket #1234
  was auto-resolved") resolves immediately.
- Goal metric: zero unlogged decisions across the full evaluation run.
- Architecturally separate from Langfuse. Langfuse is engineering observability (cost,
  latency, tokens). This layer is a compliance-grade decision audit record for EU AI Act
  Article 50.

## 8. Evaluation methodology (designed before building)

- Golden test set: `[N]` labeled synthetic tickets across `[N]` categories, bilingual, each
  with correct classification, extracted fields, and expected action.
- Action-selection accuracy against the golden set (correct one of the 9 actions).
- Field-extraction accuracy per data point where relevant.
- Cost per ticket, baseline (single premium model everywhere) and optimized (tiered routing
  plus caching), producing a defensible cost-reduction percentage.
- Fault-injection scenarios confirming no silent failures.
- Zero unlogged decisions across the full evaluation run.

Placeholders are filled only from real runs.

## 9. Locked resume bullets (do not reword without explicit instruction)

**Header:** Ticket Automation Agent with Full Decision Traceability [Link] LangGraph,
Qdrant, Redis, FastAPI, Streamlit [Month-Month 2026]

1. AI agent that autonomously resolves support tickets end-to-end. Engineered a bilingual
   ticket-processing pipeline that handled [X]% of incoming tickets with [X]% error rate,
   saving the support team an estimated [N]+ hours/week.
2. Built an Article 50-compliant traceability layer logging full decision lineage
   (retrieval, confidence, rationale) for [N]+ ticket decisions with sub-[X]ms audit-log
   retrieval; reduced compliance-audit reconstruction time from an estimated [X] hours
   (manual log review) to under [X] seconds via structured trace correlation, with zero
   unlogged decisions across the full evaluation run.
3. Benchmarked on a [N]-ticket bilingual test set across [N] categories, achieving [X]%
   action-selection accuracy; cut per-ticket LLM cost by [X]% via model routing and Redis
   semantic caching (tracked via Langfuse), with automatic retry/circuit-breaker fallback on
   tool failures and a per-ticket cost ceiling that force-escalates runaway agent loops to a
   human, tested across [N] simulated fault-injection scenarios with 0 silent failures;
   CI/CD via GitHub Actions.

Rationale (context only, not for the CV): bullet 1 is the business-outcome headline,
bullet 2 is the German-market differentiator, bullet 3 merges evaluation credibility, cost
optimization, and production resilience (it replaced an earlier Locust load-testing draft).

## 10. Constraints and non-goals

- No model fine-tuning. API-based models only.
- No GPU infrastructure.
- No load testing / Locust. Resilience is shown via fault injection and graceful degradation.
- No 4th resume bullet. The set is locked at 3.
- Never invent or estimate the `[X]` / `[N]` placeholders.
- Never use em dashes in any generated content (CV, docs, code comments, commit messages).
