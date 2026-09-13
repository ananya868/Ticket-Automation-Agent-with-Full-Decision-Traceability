"""Demo app tests, driven headlessly with Streamlit's AppTest.

Every page must render without an exception, including when the local model
is not running, which is the situation in CI. The walkthrough is additionally
checked end to end against the real local model, opt-in under the `ollama`
marker: each preset must land on the action its label promises, because a
demo branch that fails on stage is worse than no branch.
"""

from __future__ import annotations

import sys

import pytest
from streamlit.testing.v1 import AppTest

from ticket_agent.config import PROJECT_ROOT

DASHBOARD = PROJECT_ROOT / "dashboard"

SCRIPT = """
import sys
sys.path.insert(0, {path!r})
from app import {page}
{page}()
"""


def app_for(page: str, timeout: float = 60) -> AppTest:
    return AppTest.from_string(
        SCRIPT.format(path=str(DASHBOARD), page=page), default_timeout=timeout
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "page", ["page_overview", "page_walkthrough", "page_evidence", "page_trends"]
)
def test_every_page_renders_without_an_exception(page, trace_db_url):
    at = app_for(page)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.integration
def test_overview_numbers_come_from_the_committed_reports(trace_db_url):
    at = app_for("page_overview")
    at.run()
    labels = {m.label for m in at.metric}
    assert {"Correct action", "Unlogged decisions", "Audit lookup"} <= labels
    unlogged = next(m.value for m in at.metric if m.label == "Unlogged decisions")
    assert unlogged == "0"


def test_every_preset_is_a_golden_case():
    sys.path.insert(0, str(DASHBOARD))
    from app import PRESETS

    from ticket_agent.evaluation.golden import load_golden_set

    ids = {c.id for c in load_golden_set().cases}
    assert set(PRESETS) <= ids


def test_presets_cover_every_per_ticket_action():
    """The walkthrough is meant to show every branch of the precedence ladder."""
    sys.path.insert(0, str(DASHBOARD))
    from app import PRESETS

    from ticket_agent.domain.enums import AgentAction
    from ticket_agent.evaluation.golden import load_golden_set

    golden = {c.id: c for c in load_golden_set().cases}
    covered = {golden[case_id].expected.action for case_id in PRESETS}
    assert covered == set(AgentAction) - {AgentAction.TREND_REPORTING}


@pytest.mark.ollama
@pytest.mark.integration
def test_every_preset_lands_on_its_labelled_action_on_the_local_model(trace_db_url):
    sys.path.insert(0, str(DASHBOARD))
    from app import PRESETS

    from ticket_agent.llm.ollama import DEFAULT_LOCAL_MODEL, OllamaStructuredLLM

    if DEFAULT_LOCAL_MODEL not in OllamaStructuredLLM().available_models():
        pytest.skip(f"{DEFAULT_LOCAL_MODEL} is not pulled into the local Ollama")

    failures = []
    for case_id in PRESETS:
        at = app_for("page_walkthrough", timeout=240)
        at.run()
        at.radio[0].set_value(case_id).run()
        at.button[0].click().run(timeout=240)
        disagreed = [w.value for w in at.warning if "golden label" in w.value]
        if at.exception or not at.success or disagreed:
            failures.append((case_id, [e.value for e in at.exception], disagreed))
    assert not failures, failures


@pytest.mark.ollama
@pytest.mark.integration
def test_a_walkthrough_result_survives_later_interaction(trace_db_url):
    """It used to vanish on the next click, including the link to the audit page."""
    from ticket_agent.llm.ollama import DEFAULT_LOCAL_MODEL, OllamaStructuredLLM

    if DEFAULT_LOCAL_MODEL not in OllamaStructuredLLM().available_models():
        pytest.skip(f"{DEFAULT_LOCAL_MODEL} is not pulled into the local Ollama")

    at = app_for("page_walkthrough", timeout=240)
    at.run()
    at.radio[0].set_value("G006").run()
    at.button[0].click().run(timeout=240)
    assert at.success

    at.run()
    assert at.success, "result disappeared on an unrelated rerun"

    at.radio[0].set_value("G053").run()
    assert not at.success, "a stale result is shown for a different preset"
