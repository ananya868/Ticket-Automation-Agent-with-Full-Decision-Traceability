"""HTTP API: submit a ticket, and ask why a decision was made.

Four endpoints, because those are the four things another system actually
needs from this one:

* `POST /tickets`                      process a ticket end to end
* `GET  /tickets/{ticket_id}/decision` the audit record: why it was handled so
* `GET  /tickets/{ticket_id}/actions`  what was actually done about it
* `GET  /health`                       which dependencies are reachable

The audit endpoint is the Article 50 surface. It returns the complete decision
lineage, including the factors that did not fire, and reports how long the
lookup took so the retrieval-time claim is observable from outside.

The model provider is chosen at startup. `TICKET_AGENT_PROVIDER=ollama` runs a
local model, which is how the demo works without API credit.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

from ticket_agent.actions.executors import ActionExecutor
from ticket_agent.config import get_settings
from ticket_agent.domain.enums import SourceChannel
from ticket_agent.domain.ticket import RawTicket
from ticket_agent.llm.router import ModelRouter
from ticket_agent.observability.langfuse import Tracer
from ticket_agent.pipeline.process import process_ticket
from ticket_agent.resilience.resilient_llm import ResilientLLM
from ticket_agent.traceability.executions import ExecutionStore
from ticket_agent.traceability.store import TraceStore, UnloggedDecisionError


class TicketIn(BaseModel):
    body: str = Field(min_length=1, max_length=5000)
    requester_identity: str = Field(min_length=1, max_length=200)
    source_channel: SourceChannel = SourceChannel.WEB_FORM
    has_attachment: bool = False
    ticket_id: str | None = Field(default=None, max_length=64)


class Runtime:
    """Everything the API needs, built once at startup."""

    def __init__(self) -> None:
        settings = get_settings()
        self.provider = os.environ.get("TICKET_AGENT_PROVIDER", "openai").lower()

        if self.provider == "ollama":
            from ticket_agent.llm.ollama import DEFAULT_LOCAL_MODEL, OllamaStructuredLLM

            model = os.environ.get("TICKET_AGENT_LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
            settings = settings.model_copy(update={"model_cheap": model, "model_premium": model})
            base = OllamaStructuredLLM()
        else:
            from ticket_agent.llm.client import OpenAIStructuredLLM

            base = OpenAIStructuredLLM()

        self.settings = settings
        self.llm = ResilientLLM(base)
        self.router = ModelRouter(settings)
        engine = create_engine(
            settings.trace_db_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
        )
        self.engine = engine
        self.store = TraceStore(engine=engine)
        self.store.create_schema()
        self.executions = ExecutionStore(engine)
        self.executions.create_schema()
        self.executor = ActionExecutor()
        self.tracer = Tracer.from_settings()


@lru_cache(maxsize=1)
def runtime() -> Runtime:
    return Runtime()


@asynccontextmanager
async def lifespan(_: FastAPI):
    runtime()
    yield
    runtime().tracer.flush()


app = FastAPI(
    title="Ticket Automation Agent",
    description="IT helpdesk agent with full decision traceability (EU AI Act Article 50).",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Which dependencies answer. Degraded is reported, not hidden."""
    rt = runtime()
    checks: dict[str, str] = {}
    try:
        with rt.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["trace_store"] = "ok"
    except Exception as exc:
        checks["trace_store"] = f"down: {type(exc).__name__}"

    if rt.provider == "ollama":
        from ticket_agent.llm.ollama import OllamaStructuredLLM

        available = OllamaStructuredLLM().available_models()
        checks["model"] = (
            "ok" if rt.settings.model_cheap in available else f"missing: {rt.settings.model_cheap}"
        )
    else:
        checks["model"] = "configured" if rt.settings.openai_api_key else "no api key"

    checks["tracing"] = "on" if rt.tracer.enabled else "off"
    healthy = checks["trace_store"] == "ok" and checks["model"] in ("ok", "configured")
    return {
        "status": "ok" if healthy else "degraded",
        "provider": rt.provider,
        "model": rt.settings.model_cheap,
        "checks": checks,
    }


@app.post("/tickets", status_code=201)
def submit_ticket(ticket: TicketIn) -> dict:
    """Process one ticket through the four-node graph and return the outcome.

    Returns 503 when the decision could not be recorded. That is the one case
    where the pipeline refuses to act, and the caller must not treat the
    ticket as handled.
    """
    rt = runtime()
    now = datetime.now(UTC)
    raw = RawTicket(
        ticket_id=ticket.ticket_id or f"API-{uuid.uuid4().hex[:10]}",
        body=ticket.body,
        requester_identity=ticket.requester_identity,
        source_channel=ticket.source_channel,
        created_at=now,
        has_attachment=ticket.has_attachment,
    )
    try:
        result = process_ticket(
            raw,
            llm=rt.llm,
            store=rt.store,
            now=now,
            router=rt.router,
            executor=rt.executor,
            executions=rt.executions,
            tracer=rt.tracer,
        )
    except UnloggedDecisionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Decision could not be recorded, so the ticket was not acted on: {exc}",
        ) from exc

    extraction = result.extraction
    action = result.action_result
    return {
        "ticket_id": result.ticket_id,
        "trace_id": result.trace_id,
        "path": result.path.value,
        "action": result.outcome.action.value,
        "confidence": result.outcome.confidence,
        "rationale": result.outcome.rationale,
        "triggered_factors": [f.value for f in result.outcome.triggered_factors],
        "extracted": result.extracted.model_dump(mode="json"),
        "model": {
            "tier": extraction.model_tier.value if extraction else None,
            "name": extraction.model_name if extraction else None,
            "escalated": extraction.escalated if extraction else False,
            "cost_usd": result.outcome.cost_usd,
            "latency_ms": result.outcome.latency_ms,
        },
        "executed": action.model_dump(mode="json") if action else None,
        "failure": result.failure,
    }


@app.get("/tickets/{ticket_id}/decision")
def get_decision(ticket_id: str) -> dict:
    """The full audit record. The answer to "why was this handled this way?"."""
    rt = runtime()
    started = time.perf_counter()
    records = rt.store.for_ticket(ticket_id)
    lookup_ms = (time.perf_counter() - started) * 1000
    if not records:
        raise HTTPException(status_code=404, detail=f"No decision recorded for {ticket_id}")
    latest = records[0]
    return {
        "ticket_id": ticket_id,
        "lookup_ms": round(lookup_ms, 3),
        "decisions_on_record": len(records),
        "trace_id": latest.trace_id,
        "recorded_at": latest.recorded_at.isoformat(),
        "action": latest.action.value,
        "confidence": latest.confidence,
        "rationale": latest.rationale,
        "factor_results": latest.factor_results,
        "retrieved_context": latest.retrieved_context,
        "extracted_fields": latest.extracted_fields,
        "model": {
            "tier": latest.model_tier,
            "name": latest.model_name,
            "cost_usd": latest.cost_usd,
            "latency_ms": latest.latency_ms,
        },
        "fallback_used": latest.fallback_used,
        "cost_ceiling_hit": latest.cost_ceiling_hit,
        "pipeline_version": latest.pipeline_version,
        "schema_version": latest.schema_version,
    }


@app.get("/tickets/{ticket_id}/actions")
def get_actions(ticket_id: str) -> dict:
    """What was done about the ticket, kept separate from what was decided."""
    rt = runtime()
    records = rt.executions.for_ticket(ticket_id)
    return {
        "ticket_id": ticket_id,
        "executions": [
            {
                "execution_id": r.execution_id,
                "trace_id": r.trace_id,
                "executed_at": r.executed_at.isoformat(),
                "action": r.action.value,
                "executed": r.executed,
                "detail": r.detail,
                "target": r.target,
                "reply_text": r.reply_text,
                "reply_language": r.reply_language,
                "requires_human": r.requires_human,
                "linked_ticket_ids": r.linked_ticket_ids,
                "failure": r.failure,
            }
            for r in records
        ],
    }
