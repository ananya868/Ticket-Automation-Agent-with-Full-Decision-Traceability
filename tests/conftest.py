from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, text

from ticket_agent.config import get_settings
from ticket_agent.domain.decision import DecisionOutcome, FactorResult, RetrievedItem
from ticket_agent.domain.enums import (
    AgentAction,
    DecisionFactor,
    IssueCategory,
    Language,
    ModelTier,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import ExtractedTicket, normalize_requester_id
from ticket_agent.traceability.store import TraceStore


def require_service(name: str, exc: Exception) -> None:
    """Skip locally, fail in CI.

    On a laptop with Docker stopped, skipping keeps the unit tests useful. In
    CI a missing service means the integration suite silently did not run and
    the build still goes green, which defeats the point of having it.
    """
    message = f"{name} not reachable ({type(exc).__name__}: {exc})"
    if os.environ.get("CI"):
        pytest.fail(f"{message}. CI must run the integration tests, not skip them.")
    pytest.skip(f"{message}. Start it with: docker compose --profile core up -d")


#: Seconds to wait for Postgres before giving up. Without it the driver blocks
#: for about two minutes per connection attempt on a dead host, which turned a
#: stopped Docker daemon into a test run that looked hung.
DB_CONNECT_TIMEOUT = 3


def all_factors(triggered: set[DecisionFactor] | None = None) -> list[FactorResult]:
    """Every factor evaluated exactly once, which is what the store requires."""
    fired = triggered or set()
    return [
        FactorResult(
            factor=factor,
            triggered=factor in fired,
            confidence=0.9 if factor in fired else 0.1,
            evidence=f"{factor.value} evaluated",
        )
        for factor in DecisionFactor
    ]


@pytest.fixture(scope="session")
def trace_db_url() -> str:
    """Probe Postgres once per run, and skip integration tests fast if it is down."""
    url = get_settings().trace_db_url
    probe = create_engine(url, connect_args={"connect_timeout": DB_CONNECT_TIMEOUT})
    try:
        with probe.connect():
            pass
    except Exception as exc:
        require_service("traceability Postgres", exc)
    finally:
        probe.dispose()
    return url


@pytest.fixture(scope="module")
def store(trace_db_url: str) -> TraceStore:
    """A real trace store bound to a throwaway schema, one per test module."""
    schema = f"test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(trace_db_url, connect_args={"connect_timeout": DB_CONNECT_TIMEOUT})
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    scoped = create_engine(
        trace_db_url,
        connect_args={"options": f"-csearch_path={schema}", "connect_timeout": DB_CONNECT_TIMEOUT},
        pool_pre_ping=True,
    )
    trace_store = TraceStore(engine=scoped)
    trace_store.create_schema()
    yield trace_store
    scoped.dispose()
    with admin.begin() as conn:
        conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    admin.dispose()


@pytest.fixture
def extracted() -> ExtractedTicket:
    return ExtractedTicket(
        requester_identity="anna.mueller@corp.de",
        requester_id=normalize_requester_id("anna.mueller@corp.de"),
        category=IssueCategory.NETWORK_CONNECTIVITY,
        affected_system="VPN",
        urgency=Urgency.HIGH,
        summary="VPN disconnects roughly every 10 minutes since yesterday.",
        first_occurrence=datetime(2026, 9, 4, 9, 0, tzinfo=UTC),
        created_at=datetime(2026, 9, 5, 8, 30, tzinfo=UTC),
        error_code=None,
        symptom_keywords=["vpn", "disconnect", "intermittent"],
        source_channel=SourceChannel.EMAIL,
        has_attachment=False,
        language=Language.EN,
    )


@pytest.fixture
def outcome() -> DecisionOutcome:
    return DecisionOutcome(
        ticket_id="TCK-1234",
        action=AgentAction.ROUTE_WITH_CONTEXT,
        confidence=0.82,
        rationale=(
            "No templated fix matches an intermittent VPN drop, and severity is "
            "below the escalation threshold, so route to Network with the summary."
        ),
        factor_results=all_factors({DecisionFactor.KB_SIMILARITY}),
        retrieved_context=[
            RetrievedItem(
                source="kb_articles",
                item_id="KB-311",
                score=0.71,
                excerpt="VPN client drops on unstable Wi-Fi.",
            )
        ],
        model_tier=ModelTier.CHEAP,
        model_name="gpt-4o-mini",
        input_tokens=820,
        output_tokens=140,
        cost_usd=0.00021,
        latency_ms=940.0,
    )
