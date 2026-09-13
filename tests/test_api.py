"""API tests, with a scripted model and a real trace store.

The runtime is swapped for one built from test doubles, so these exercise the
HTTP contract and the audit round trip without calling any model.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

import ticket_agent.api.app as api
from tests.faults import FlakyStore, Reply, ScriptedLLM
from ticket_agent.actions.executors import ActionExecutor
from ticket_agent.config import get_settings
from ticket_agent.domain.enums import IssueCategory, Language, Urgency
from ticket_agent.llm.router import ModelRouter
from ticket_agent.observability.langfuse import Tracer
from ticket_agent.pipeline.extraction import TicketExtraction
from ticket_agent.traceability.executions import ExecutionStore

pytestmark = pytest.mark.integration

CHEAP = get_settings().model_cheap

GERMAN_OUTAGE = TicketExtraction(
    category=IssueCategory.SOFTWARE_BUG,
    affected_system="SAP",
    urgency=Urgency.BLOCKING,
    summary="SAP is down for the accounting team.",
    first_occurrence_iso=None,
    error_code="SAP-ERR-1042",
    symptom_keywords=["sap", "outage"],
    language=Language.DE,
    ambiguous=False,
)


class FakeRuntime:
    def __init__(self, store, executions, llm, *, store_override=None) -> None:
        self.provider = "test"
        self.settings = get_settings()
        self.llm = llm
        self.router = ModelRouter(self.settings)
        self.engine = store.engine
        self.store = store_override or store
        self.executions = executions
        self.executor = ActionExecutor()
        self.tracer = Tracer()


@pytest.fixture
def executions(trace_db_url):
    store = ExecutionStore(create_engine(trace_db_url))
    store.create_schema()
    return store


def client_with(monkeypatch, runtime) -> TestClient:
    monkeypatch.setattr(api, "runtime", lambda: runtime)
    return TestClient(api.app)


def blocking_ticket_llm() -> ScriptedLLM:
    # Blocking urgency escalates, so both tiers get a scripted reply.
    return ScriptedLLM(
        {CHEAP: [Reply(GERMAN_OUTAGE)], get_settings().model_premium: [Reply(GERMAN_OUTAGE)]}
    )


def test_health_reports_the_trace_store(monkeypatch, store, executions):
    with client_with(monkeypatch, FakeRuntime(store, executions, ScriptedLLM({}))) as client:
        body = client.get("/health").json()
    assert body["checks"]["trace_store"] == "ok"
    assert body["checks"]["tracing"] == "off"


def test_submit_then_audit_round_trip(monkeypatch, store, executions):
    """The whole story over HTTP: submit, then ask why, then ask what was done."""
    runtime = FakeRuntime(store, executions, blocking_ticket_llm())
    with client_with(monkeypatch, runtime) as client:
        submitted = client.post(
            "/tickets",
            json={
                "body": "SAP ist komplett ausgefallen, Fehlermeldung SAP-ERR-1042.",
                "requester_identity": "sophie.becker@corp.de",
                "source_channel": "email",
            },
        )
        assert submitted.status_code == 201, submitted.text
        result = submitted.json()
        assert result["action"] == "priority_escalation"
        assert "severity_threshold" in result["triggered_factors"]
        assert result["executed"]["target"] == "#it-oncall"

        ticket_id = result["ticket_id"]
        decision = client.get(f"/tickets/{ticket_id}/decision").json()
        actions = client.get(f"/tickets/{ticket_id}/actions").json()

    # The audit record matches what the submit call returned.
    assert decision["trace_id"] == result["trace_id"]
    assert decision["action"] == "priority_escalation"
    assert len(decision["factor_results"]) == 8
    assert decision["extracted_fields"]["error_code"] == "SAP-ERR-1042"
    assert decision["lookup_ms"] >= 0

    # And what was done points back at that decision.
    (execution,) = actions["executions"]
    assert execution["trace_id"] == result["trace_id"]
    assert execution["executed"] is True


def test_unknown_ticket_is_404(monkeypatch, store, executions):
    with client_with(monkeypatch, FakeRuntime(store, executions, ScriptedLLM({}))) as client:
        assert client.get("/tickets/NOPE-123/decision").status_code == 404


def test_an_unrecordable_decision_is_a_503_not_a_success(monkeypatch, store, executions):
    """The one case the pipeline refuses to act. The caller must hear about it."""
    runtime = FakeRuntime(
        store,
        executions,
        blocking_ticket_llm(),
        store_override=FlakyStore(store, failures=99),
    )
    with client_with(monkeypatch, runtime) as client:
        response = client.post(
            "/tickets",
            json={"body": "SAP is down", "requester_identity": "a.b@corp.de"},
        )
    assert response.status_code == 503
    assert "not acted on" in response.json()["detail"]


def test_an_empty_ticket_is_rejected_before_any_model_call(monkeypatch, store, executions):
    llm = ScriptedLLM({})
    with client_with(monkeypatch, FakeRuntime(store, executions, llm)) as client:
        response = client.post("/tickets", json={"body": "", "requester_identity": "a@b.de"})
    assert response.status_code == 422
    assert llm.calls == []
