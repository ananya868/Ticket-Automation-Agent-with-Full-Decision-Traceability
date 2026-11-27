# Ticket Automation Agent with Full Decision Traceability

An AI agent for an internal IT helpdesk. It reads incoming tickets in German or English, extracts the key details, and decides what to do: fix it automatically, send a help article, pass it to the right team, escalate an emergency, or ask for more information. **Every decision is written to an audit record before anything is acted on**, so anyone can reconstruct later exactly why the agent did what it did.

![Python](https://img.shields.io/badge/python-3.12-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-4_node_pipeline-2a78d6) ![Tests](https://img.shields.io/badge/tests-300%2B-1baf7a)

[https://github.com/user-attachments/assets/5d2a0e5c-632b-44a6-86e0-1dfbefc67516](https://github.com/user-attachments/assets/5d2a0e5c-632b-44a6-86e0-1dfbefc67516)
---

## Why this project exists

Ticket routing with an LLM is a common portfolio project. This one targets the problem that actually stops companies from deploying it.

When a German enterprise pilots an AI agent, Legal and Risk ask two questions nobody can answer: **how often is it wrong, and can you reconstruct why it made a given decision months later?** The EU AI Act's transparency obligations (Article 50) turn that second question into a requirement. Retrofitting explainability onto an agent after the fact means reading logs and guessing.

This agent is built the other way round. The rules that choose an action are deterministic code, not a prompt, so a decision can be replayed exactly. The audit record stores what was retrieved, the confidence behind the choice, a plain-language rationale, and every rule that was checked, **including the ones that did not fire**, because "why was this not escalated?" is as much an audit question as "why was it closed?". A decision that cannot be recorded is never acted on.

## How it works

Each ticket goes through four steps in a [LangGraph](https://github.com/langchain-ai/langgraph) pipeline.

```mermaid
flowchart LR
    T([Incoming ticket<br/>email, web form, chat]) --> I

    subgraph P[" "]
        direction LR
        I["<b>1. Intake</b><br/>accept the ticket,<br/>open a cost budget"]
        E["<b>2. Extract</b><br/>one model call reads<br/>12 fields"]
        D["<b>3. Decide</b><br/>check 8 rules,<br/>pick 1 action"]
        A["<b>4. Act</b><br/>reply, route,<br/>escalate, link"]
        I --> E --> D --> A
    end

    E <-.-> C[(Redis<br/>semantic cache)]
    D <-.-> Q[(Qdrant<br/>articles, fixes,<br/>ticket history)]
    D ==>|written before acting| R[(Postgres<br/>audit record)]
    A ==> X[(Postgres<br/>what was done)]
```

**1. Intake** accepts the ticket and opens a per-ticket cost budget.

**2. Extract** reads the ticket into 12 structured fields (category, affected system, urgency, error code, language, a summary, symptom keywords and more). The cheap model runs first; the premium model is only used when the cheap one is unsure, fails, or the ticket is an emergency. Output is validated against a schema, so a hallucinated field is rejected here instead of reaching the decision.

**3. Decide** retrieves evidence (help articles, standard fixes, the requester's recent tickets, similar tickets from other people, category volume) and checks eight rules. A fixed priority order picks exactly one action, and the full reasoning is written to the audit record at this point.

**4. Act** carries the decision out and records the result separately. "What was decided" and "what was done" are different tables, because an action can fail after a perfectly good decision, and that state has to be findable.

### The eight rules and the actions they lead to

When several rules fire, the higher one wins. The order is code, so the same ticket always gets the same answer.

| Priority | Rule | Action |
|---|---|---|
| 1 | Severity is blocking (someone cannot work, production is down) | Priority escalation |
| 2 | Three or more people reported the same thing within an hour | Flag potential incident |
| 3 | This category is running at twice its normal volume | Flag potential incident |
| 4 | The same person reported this within the last 7 days | Duplicate detection (link, never merge) |
| 5 | No system and no error code were mentioned | Request clarification |
| 6 | A standard fix matches, in an approved category | Auto-resolve |
| 7 | A knowledge base article matches | Self-service deflection |
| 8 | The ticket is near its category's response deadline | SLA risk flagging |
| | Nothing above applied | Route to a team, summary attached |

A ninth action, trend reporting, works across many tickets rather than one and lives on the dashboard.

## Results

All figures come from full runs over a 60-ticket bilingual golden set (33 English, 27 German), with costs taken from the token usage the API reported. The report files are committed in [`eval_results/`](eval_results/).

| Run | Correct action | Cost for 60 tickets | Report |
|---|---|---|---|
| Premium model on every ticket | 59/60 (98.3%) | $0.2517 | `bas-20260912T094719.json` |
| Routed: cheap first, premium when needed | 57/60 (95.0%) | $0.0703 | `opt-20260912T094531.json` |
| Routed, semantic cache warm (repeat traffic) | 57/60 (95.0%) | $0.0130 | `opt-20260912T094935.json` |
| Local model, `llama3.1:8b` via Ollama | 55/60 (91.7%) | no API cost | `local/opt-20260912T191913.json` |

- **72% cheaper** with routing on new tickets, and **95% cheaper** on repeat traffic once the cache is warm, for 2 fewer correct actions out of 60 than premium everywhere.
- The warm cache served 57 of 60 tickets and chose an **identical action on all 60**. The 3 it did not serve were exactly the tickets containing a relative date ("since yesterday"), which are never cached because that answer is only true for its own ticket.
- **0 unlogged decisions** in every run, checked by database query over each run's ticket IDs rather than asserted.
- Reconstructing a decision takes **about 2.5 ms** (median audit lookup over 60 records).
- Knowledge base search found the right article first on **16 of 16** calibration queries, German queries included.
- **25 fault-injection scenarios** (rate limits, timeouts, both model tiers down, malformed output, runaway cost, retrieval outage, audit store down) produce **0 silent failures**: every ticket ends with a recorded decision, or the pipeline refuses to act and says so.

### What these numbers do not show

- **The labels were reviewed by an AI, not a human.** The reviewer followed a written rule fixed in advance and changed one label; the review is documented in [`data/golden/LABELING_GUIDE.md`](data/golden/LABELING_GUIDE.md), and a human review is still owed.
- **Retrieval is held constant in the evaluation.** Each golden ticket carries fixed search results, so action accuracy measures the decision layer given correct retrieval. Live search is measured separately.
- **60 synthetic tickets is a small set.** It is designed to be hard (10 conflict cases where several rules fire, 6 near-miss cases one step either side of a threshold), but it is not production traffic.
- The warm-cache figure only applies to repeated tickets. A queue of entirely new tickets gets the cold figure.

## Design decisions worth reading

The reasoning behind the non-obvious choices is recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md). A few that changed the design:

- **Thresholds are measured, not guessed (D6).** The original deflection threshold of 0.85 was set before any embedding existed. Real correct articles scored 0.475 to 0.785, so at 0.85 self-service deflection would have fired zero times in production. It now sits at 0.42, the midpoint between correct and irrelevant matches.
- **Duplicate detection cannot rely on similarity alone (D7).** "Printer prints blank pages" and "printer is out of paper" score 0.856, higher than every genuine duplicate pair. No threshold separates them, so duplicates are linked rather than merged, and the limitation is recorded instead of hidden behind a cleverer number.
- **The cache is gated by specifics, not similarity (D8).** "The printer on floor 2 is jammed" and "floor 3" score 0.954. A plain semantic cache would send someone to the wrong floor, so a cache hit also requires both texts to name the same numbers and systems.
- **Classification rides along with extraction (D9).** A separate classification call would roughly double the cost of every ticket to fill in a box on a diagram.
- **Decisions and actions are stored separately (D10).** An append-only decision record is evidence; an action can fail later and must not force that record to change.

## Tech stack

| Area | Tools |
|---|---|
| Pipeline | LangGraph, Pydantic structured outputs |
| Models | OpenAI `gpt-4o-mini` and `gpt-4o` (tiered routing), `text-embedding-3-small`; Ollama for local runs |
| Retrieval | Qdrant |
| Semantic cache | Redis Stack (RediSearch vector index) |
| Audit records | PostgreSQL, SQLAlchemy |
| API and demo | FastAPI; React, Vite, Tailwind CSS, Motion |
| Observability | Langfuse (self-hosted), separate from the audit trail |
| Quality | pytest, ruff, GitHub Actions against real Postgres, Qdrant and Redis |

## Project layout

```
src/ticket_agent/
  graph/          the four-node LangGraph pipeline (the single implementation)
  pipeline/       extraction, fallback, and the process_ticket entry point
  decision/       the 8 rules, calibrated policy, and the priority order
  traceability/   append-only decision records and action execution records
  llm/            OpenAI and Ollama clients, pricing, tier routing
  retrieval/      Qdrant search and embeddings
  cache/          semantic cache with the specifics guard
  resilience/     retry with backoff, circuit breakers, per-ticket cost ceiling
  actions/        what each action composes and where it goes
  evaluation/     golden set loader, scoring rules, evaluation runner
  api/            FastAPI app
web/              the demo page (React, Vite, Tailwind, Motion)
data/golden/      60 labelled tickets and the labelling guide
data/knowledge_base/  articles, standard fixes, calibration queries
docs/             project scope and decision log
eval_results/     committed evaluation reports behind every number above
scripts/          seeding, calibration, evaluation, infrastructure checks
tests/            unit, integration, fault-injection, and opt-in live tests
```

## Running it

### Prerequisites

- Python 3.12
- Docker Desktop
- Node.js 20+ for the demo page
- An OpenAI API key for extraction and embeddings, **or** [Ollama](https://ollama.com) with `llama3.1:8b` pulled to run the pipeline without one. The demo page needs neither.

### Setup

```bash
python -m venv .venv
```

Activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere), then:

```bash
pip install -r requirements-dev.txt
```

```bash
cp .env.example .env
```

Fill in `OPENAI_API_KEY` in `.env`. Langfuse keys are optional.

### Start the services

```bash
docker compose --profile core --profile langfuse up -d
```

This starts Qdrant (6333), Redis Stack (6380), Postgres (5433) and Langfuse (3000). The host ports avoid clashing with a local Postgres or Redis. Check everything is reachable:

```bash
python scripts/check_infra.py
```

Load the knowledge base and standard fixes into Qdrant (needs the OpenAI key, costs a fraction of a cent):

```bash
python scripts/seed_qdrant.py
```

### Demo app

```bash
npm install --prefix web
```

```bash
npm run dev --prefix web
```

Opens at `http://localhost:5173`. A single page that replays a request through
the four steps: the message arrives, the fields are read out of it, the eight
rules are checked one at a time, the reason is recorded, and only then is the
action carried out. Eight real requests are included, four English and four
German, covering all eight per-ticket actions.

The replay needs nothing running: no database, no model, no API key. The
tickets and every rule result in it are generated from the decision engine
itself by `python scripts/build_demo_data.py`, so what the page shows cannot
drift from what the code does. Re-run that script after changing the rules or
the thresholds.

### API

```bash
uvicorn --app-dir src ticket_agent.api.app:app
```

Set `TICKET_AGENT_PROVIDER=ollama` to use the local model instead of OpenAI. Interactive docs are at `http://localhost:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /tickets` | Process a ticket end to end. Returns 503 if the decision could not be recorded. |
| `GET /tickets/{id}/decision` | The full audit record, with lookup time |
| `GET /tickets/{id}/actions` | What was done about the ticket |
| `GET /health` | Which dependencies are reachable |

### Evaluation

```bash
python scripts/run_eval.py
```

Runs the golden set on the routed pipeline and on the premium baseline, writes a report per run to `eval_results/`, and prints the cost comparison. Add `--repeat 2` to measure the warm cache, or `--provider ollama` to run on the local model (reports go to `eval_results/local/`, and cost figures are not meaningful there).

## Tests

```bash
pytest
```

Runs unit, integration and fault-injection tests; integration tests need the Docker services. Two groups are opt-in:

```bash
pytest -m live
```

Calls the real OpenAI API and costs money.

```bash
pytest -m ollama
```

Runs the local model end to end, and needs Ollama with the model pulled.

In CI, a missing service fails the build rather than skipping the integration tests, since a skipped suite still reports green.

## Scope and status

The locked project scope is in [`docs/PROJECT_SCOPE.md`](docs/PROJECT_SCOPE.md). Everything in it is built except exposing the actions as MCP tools. The actions currently run inside the pipeline and over the HTTP API.
