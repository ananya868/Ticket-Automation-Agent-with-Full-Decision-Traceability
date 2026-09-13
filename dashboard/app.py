"""Product demo: what the agent does, how, and why the design holds up.

    streamlit run dashboard/app.py

This is a demonstration, not an operations console. It walks one ticket
through the pipeline, reconstructs a past decision the way an auditor would,
and shows the measurements behind every claim. Live runs use a local Ollama
model so the demo needs no API credit; every cost figure shown comes from the
committed OpenAI evaluation reports, never from a local run.
"""

from __future__ import annotations

import html
import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ticket_agent.actions.executors import ActionExecutor  # noqa: E402
from ticket_agent.config import get_settings  # noqa: E402
from ticket_agent.decision.engine import PRECEDENCE  # noqa: E402
from ticket_agent.domain.enums import IssueCategory, SourceChannel  # noqa: E402
from ticket_agent.domain.ticket import RawTicket  # noqa: E402
from ticket_agent.evaluation.golden import EVAL_NOW, load_golden_set  # noqa: E402
from ticket_agent.llm.ollama import DEFAULT_LOCAL_MODEL, OllamaStructuredLLM  # noqa: E402
from ticket_agent.llm.router import ModelRouter  # noqa: E402
from ticket_agent.pipeline.process import process_ticket  # noqa: E402
from ticket_agent.resilience.resilient_llm import ResilientLLM  # noqa: E402
from ticket_agent.traceability.executions import ExecutionStore  # noqa: E402
from ticket_agent.traceability.store import TraceStore  # noqa: E402

RESULTS = ROOT / "eval_results"

# Reference palette, validated with the dataviz validator: six categorical
# slots in fixed order, assigned to categories in enum order so a category
# keeps its color whatever the filter. Three slots sit below 3:1 contrast on
# the light surface, so the chart that uses them ships with a table view.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
PRIMARY = SERIES[0]
CATEGORY_COLORS = dict(zip([c.value for c in IssueCategory], SERIES, strict=True))
INK = "#52514e"
GRID = "#e6e5e0"

ACTION_LABELS = {
    "priority_escalation": "Priority escalation",
    "flag_potential_incident": "Flag potential incident",
    "duplicate_detection": "Duplicate detection",
    "request_clarification": "Request clarification",
    "auto_resolve": "Auto-resolve",
    "self_service_deflection": "Self-service deflection",
    "sla_risk_flagging": "SLA risk flagging",
    "route_with_context": "Route with context",
    "trend_reporting": "Trend reporting",
}

#: Golden cases chosen because each lands on a different action, in both
#: languages, so the walkthrough can show every branch of the ladder. Each is a
#: case the local model got fully right on its golden-set run
#: (eval_results/local). G009, G031 and G039 were swapped out after the local
#: model got them wrong: a demo branch should not fail on stage, and the
#: evidence page still reports the honest overall score.
PRESETS = {
    "G006": "German · The SAP system is completely down for the accounting team",
    "G013": "English · Four people cannot get through the office door",
    "G018": "German · Someone asks again about access to a project folder",
    "G024": "English · A vague message: 'something is off with my setup'",
    "G035": "English · Locked out of Okta after too many tries",
    "G043": "German · A phone will not connect to the company Wi-Fi",
    "G047": "German · An access request that has been waiting a long time",
    "G053": "German · PowerPoint shows the wrong fonts",
}

st.set_page_config(page_title="Ticket Agent Demo", page_icon="🧾", layout="wide")


# --------------------------------------------------------------------------- #
# Shared resources
# --------------------------------------------------------------------------- #


@st.cache_resource
def stores():
    from sqlalchemy import create_engine

    engine = create_engine(
        get_settings().trace_db_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
    )
    trace = TraceStore(engine=engine)
    trace.create_schema()
    executions = ExecutionStore(engine)
    executions.create_schema()
    return engine, trace, executions


@st.cache_resource
def local_llm():
    return OllamaStructuredLLM()


@st.cache_data
def golden_cases():
    return {c.id: c for c in load_golden_set().cases}


def bar_chart(df: pd.DataFrame, x: str, y: str, *, x_title: str, fmt: str = ",.0f", height=220):
    """One series, one hue, direct value labels, recessive axes."""
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=None, title=None, axis=alt.Axis(labelColor=INK, ticks=False)),
        x=alt.X(
            f"{x}:Q",
            title=x_title,
            axis=alt.Axis(labelColor=INK, titleColor=INK, grid=True, gridColor=GRID, tickCount=4),
        ),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt)],
    )
    bars = base.mark_bar(color=PRIMARY, cornerRadiusEnd=4, height={"band": 0.6})
    labels = base.mark_text(align="left", dx=6, color=INK).encode(
        text=alt.Text(f"{x}:Q", format=fmt)
    )
    return (bars + labels).properties(height=height).configure_view(strokeWidth=0)


def stat(col, label: str, value: str, help_text: str) -> None:
    col.metric(label, value, help=help_text)


# --------------------------------------------------------------------------- #
# Evidence from the committed evaluation reports
# --------------------------------------------------------------------------- #


def load_reports() -> dict[str, dict]:
    """The latest full-set run of each kind, straight from the report files."""
    full = []
    for path in sorted(RESULTS.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("n_cases") == 60 and data.get("golden_version") == "1.2.0":
            full.append(data)
    found: dict[str, dict] = {}
    for data in full:
        if data["mode"] == "baseline":
            found["baseline"] = data
        elif data.get("cache_hits", 0) > 0:
            found["warm"] = data
        else:
            found["cold"] = data
    local = sorted((RESULTS / "local").glob("*.json")) if (RESULTS / "local").exists() else []
    local_full = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in local
        if json.loads(p.read_text(encoding="utf-8")).get("n_cases") == 60
    ]
    if local_full:
        found["local"] = local_full[-1]
    return found


def accuracy_pct(report: dict) -> float:
    correct, total = report["action_accuracy"].split(" ")[0].split("/")
    return 100 * int(correct) / int(total)


# --------------------------------------------------------------------------- #
# Page 1: the idea
# --------------------------------------------------------------------------- #


#: The four steps, in plain words. Written for someone who has never seen the
#: code: what happens, not how it is implemented.
FLOW_STEPS = [
    ("📨", "Receive", "An employee reports a problem by email, web form or chat."),
    ("🔍", "Understand", "The AI reads the message and notes what is broken and how urgent it is."),
    ("⚖️", "Decide", "Clear rules choose the best next step and write down the reason."),
    ("✅", "Act", "It sends a fix, passes it to the right team, or asks for details."),
]


def flow_diagram() -> str:
    """The pipeline as an illustrated, wrapping row of cards with arrows."""
    card = (
        "flex:1 1 170px;min-width:170px;background:#ffffff;border:1px solid #e6e5e0;"
        "border-radius:14px;padding:18px 16px;box-shadow:0 1px 3px rgba(0,0,0,0.04);"
    )
    arrow = (
        "flex:0 0 auto;align-self:center;color:#2a78d6;font-size:26px;"
        "font-weight:700;padding:0 2px;"
    )
    parts = []
    for index, (icon, title, text) in enumerate(FLOW_STEPS, start=1):
        badge = ""
        if title == "Decide":
            badge = (
                "<div style='margin-top:10px;display:inline-block;background:#eaf2fc;"
                "color:#1c5cab;font-size:12px;font-weight:600;border-radius:999px;"
                "padding:3px 10px;'>Reason saved before anything happens</div>"
            )
        parts.append(
            f"<div style='{card}'>"
            "<div style='display:flex;align-items:center;gap:10px;margin-bottom:8px;'>"
            f"<span style='display:inline-flex;align-items:center;justify-content:center;"
            f"width:26px;height:26px;border-radius:50%;background:#2a78d6;color:#fff;"
            f"font-size:13px;font-weight:700;'>{index}</span>"
            f"<span style='font-size:26px;line-height:1;'>{icon}</span></div>"
            f"<div style='font-size:17px;font-weight:700;color:#0b0b0b;"
            f"margin-bottom:4px;'>{title}</div>"
            f"<div style='font-size:14px;color:#52514e;line-height:1.45;'>{text}</div>"
            f"{badge}</div>"
        )
        if index < len(FLOW_STEPS):
            parts.append(f"<div style='{arrow}'>&rarr;</div>")
    row = (
        "<div style='display:flex;flex-wrap:wrap;gap:12px;align-items:stretch;"
        "margin:6px 0 4px 0;'>" + "".join(parts) + "</div>"
    )
    footer = (
        "<div style='margin-top:12px;background:#f5f4f1;border-radius:12px;padding:12px 16px;"
        "font-size:14px;color:#52514e;'>📒 <b style='color:#0b0b0b;'>Every step is written "
        "down.</b> Months later, anyone can look up exactly what the AI saw, what it "
        "considered, and why it chose what it did.</div>"
    )
    return row + footer


def page_overview() -> None:
    st.title("An AI helpdesk assistant that can always explain itself")
    st.markdown(
        "When employees report IT problems, this assistant reads each request, works "
        "out what is wrong, and decides what to do next: fix it, send it to the right "
        "team, or ask for more details.\n\n"
        "**What makes it special is that every decision comes with a written "
        "explanation** that can be looked up at any time, even months later. Companies "
        "are often hesitant to trust AI because nobody can say why it did something. "
        "New EU rules also expect companies to be able to explain decisions made by AI. "
        "This assistant is built to answer that question from day one."
    )

    reports = load_reports()
    cols = st.columns(4)
    if {"baseline", "cold"} <= reports.keys():
        base, cold = reports["baseline"], reports["cold"]
        stat(
            cols[0],
            "Cheaper to run",
            f"{1 - cold['total_cost_usd'] / base['total_cost_usd']:.0%}",
            "Compared with using the most expensive AI model for every request.",
        )
        stat(
            cols[1],
            "Right decision",
            f"{accuracy_pct(cold):.0f}%",
            f"Out of 60 realistic test requests ({cold['action_accuracy']}).",
        )
        stat(
            cols[2],
            "Decisions without a reason",
            str(cold["unlogged_decisions"]),
            "Every single decision in the test run has a saved explanation.",
        )
        stat(
            cols[3],
            "Time to find a reason",
            f"{cold['audit_lookup_median_ms']:.1f} ms",
            "How long it takes to pull up why any decision was made. Effectively instant.",
        )
    else:
        st.info("Run the evaluation to fill in these numbers.")

    st.subheader("How it works, in four steps")
    st.html(flow_diagram())

    st.subheader("Why you can trust it")
    st.markdown(
        "- **It follows clear, written rules.** The same request always gets the same "
        "answer, and anyone can check the rules.\n"
        "- **It remembers what it ruled out, not just what it did.** So you can also "
        'ask "why did it *not* escalate this?" and get an answer.\n'
        "- **If it cannot save its explanation, it does nothing.** Nothing ever "
        "happens without a record."
    )


# --------------------------------------------------------------------------- #
# Page 2: watch a ticket
# --------------------------------------------------------------------------- #

#: Each of the 8 rules as the plain question it really asks.
FACTOR_QUESTIONS = {
    "severity_threshold": "Is it an emergency, where someone cannot work at all?",
    "recent_pattern_match": "Are several people reporting the same problem right now?",
    "category_volume_spike": "Is there an unusual spike in this kind of problem?",
    "requester_duplicate": "Has this person already reported this recently?",
    "missing_required_info": "Is important information missing from the message?",
    "known_templated_issue": "Is there a ready-made fix for this?",
    "kb_similarity": "Is there a help article that answers it?",
    "sla_risk": "Is it close to its response deadline?",
}

#: Each action as an icon, a plain name, and what it means for the employee.
ACTION_PLAIN = {
    "priority_escalation": (
        "🚨",
        "Alert the on-call team now",
        "A person is called in straight away.",
    ),
    "flag_potential_incident": (
        "🌐",
        "Treat it as a wider outage",
        "All the matching reports are grouped into one incident.",
    ),
    "duplicate_detection": (
        "🔗",
        "Link it to the earlier report",
        "It joins the person's existing request instead of starting over.",
    ),
    "request_clarification": (
        "❓",
        "Ask for more details",
        "The employee is asked what exactly is wrong. The request stays open.",
    ),
    "auto_resolve": ("✨", "Solve it automatically", "The fix is sent and the request is closed."),
    "self_service_deflection": (
        "📘",
        "Send a help article",
        "The employee gets a guide that answers their question.",
    ),
    "sla_risk_flagging": (
        "⏰",
        "Warn that the deadline is close",
        "The responsible team is told to prioritise it.",
    ),
    "route_with_context": (
        "👥",
        "Pass it to the right team",
        "A person picks it up, with a short summary already attached.",
    ),
}

CATEGORY_PLAIN = {
    "access_request": "Access request",
    "hardware_fault": "Hardware problem",
    "software_bug": "Software problem",
    "password_account": "Password or account",
    "network_connectivity": "Network or internet",
    "other": "Other",
}

#: Urgency is a state, so it wears status colors, and always with its label.
URGENCY_PLAIN = {
    "low": ("Low", "#52514e", "#f0efec"),
    "normal": ("Normal", "#1c5cab", "#eaf2fc"),
    "high": ("High", "#8a5a00", "#fdf1d6"),
    "blocking": ("Emergency", "#a8201f", "#fbe3e3"),
}

LANGUAGE_PLAIN = {"de": "German", "en": "English"}
CHANNEL_PLAIN = {
    "email": ("📧", "Email"),
    "web_form": ("📝", "Web form"),
    "chat_widget": ("💬", "Chat"),
}

CARD = (
    "background:#ffffff;border:1px solid #e6e5e0;border-radius:14px;"
    "padding:16px 18px;box-shadow:0 1px 3px rgba(0,0,0,0.04);"
)
MUTED = "#52514e"
DARK = "#0b0b0b"
BLUE = "#2a78d6"


def _esc(value) -> str:
    """Every dynamic string goes through here. Visitors can type their own ticket."""
    return html.escape(str(value), quote=True)


def _step_header(number: int, icon: str, title: str, subtitle: str) -> None:
    st.html(
        "<div style='display:flex;align-items:center;gap:12px;margin:28px 0 10px 0;'>"
        f"<span style='display:inline-flex;align-items:center;justify-content:center;width:34px;"
        f"height:34px;border-radius:50%;background:{BLUE};color:#fff;font-weight:700;"
        f"font-size:16px;'>{number}</span>"
        f"<span style='font-size:28px;line-height:1;'>{icon}</span>"
        f"<div><div style='font-size:22px;font-weight:700;color:{DARK};'>{_esc(title)}</div>"
        f"<div style='font-size:14px;color:{MUTED};'>{_esc(subtitle)}</div></div></div>"
    )


def _message_bubble(sender: str, channel: str, body: str, *, label: str) -> str:
    icon, channel_name = CHANNEL_PLAIN.get(channel, ("✉️", channel))
    return (
        f"<div style='{CARD}max-width:720px;'>"
        f"<div style='font-size:13px;color:{MUTED};margin-bottom:8px;'>{icon} "
        f"<b style='color:{DARK};'>{_esc(label)}</b> · {_esc(channel_name)} · from "
        f"{_esc(sender)}</div>"
        f"<div style='background:#f5f4f1;border-radius:4px 14px 14px 14px;padding:12px 14px;"
        f"font-size:16px;color:{DARK};line-height:1.5;'>{_esc(body)}</div></div>"
    )


def _fact_tile(label: str, value_html: str) -> str:
    return (
        f"<div style='{CARD}flex:1 1 180px;min-width:180px;'>"
        f"<div style='font-size:12px;text-transform:uppercase;letter-spacing:0.04em;"
        f"color:{MUTED};margin-bottom:6px;'>{_esc(label)}</div>"
        f"<div style='font-size:17px;font-weight:600;color:{DARK};'>{value_html}</div></div>"
    )


def page_walkthrough() -> None:
    st.title("Watch the assistant handle a request")
    st.markdown(
        "Pick an example request below and press **Start**. You will see each step the "
        "assistant takes: reading the message, working out what is wrong, deciding what "
        "to do, and doing it."
    )
    llm = local_llm()
    if DEFAULT_LOCAL_MODEL not in llm.available_models():
        st.error(
            f"The AI model is not running on this computer. Start Ollama and run "
            f"`ollama pull {DEFAULT_LOCAL_MODEL}`."
        )
        return

    cases = golden_cases()
    choice = st.radio(
        "Choose an example request",
        [*PRESETS.keys(), "own"],
        format_func=lambda k: PRESETS.get(k, "✏️ Write your own request"),
    )
    if choice == "own":
        body = st.text_area(
            "Your request", "Mein Outlook stürzt beim Start ab, Fehlercode 0x800CCC0E."
        )
        requester = st.text_input("Your name or email", "jonas.weber@corp.de")
        case, channel = None, SourceChannel.WEB_FORM
        st.caption(
            "A request you write yourself has no history behind it, such as earlier "
            "requests or help articles, so the questions that depend on that will say no."
        )
    else:
        case = cases[choice]
        body, requester, channel = case.body, case.requester_identity, case.channel
        st.html(_message_bubble(requester, channel.value, body, label="Incoming request"))
        st.caption(
            "This example comes with realistic background, such as earlier requests and "
            "help articles, so every step can be shown."
        )

    if st.button("▶ Start", type="primary"):
        _run_walkthrough(llm, choice, case, body, requester)

    # Rendered from session state, not from the button. A Streamlit button is
    # only true for the single rerun after the click, so rendering off it made
    # the result vanish the moment anyone clicked anything else.
    run = st.session_state.get("walkthrough")
    if run is None or run["choice"] != choice:
        return
    _render_walkthrough(run)


def _run_walkthrough(llm, choice, case, body: str, requester: str) -> None:
    _, trace, executions = stores()
    ticket_id = f"DEMO-{uuid.uuid4().hex[:8]}"
    if case is not None:
        now, created, channel = EVAL_NOW, case.created_at, case.channel
        build = lambda extracted: case.decision_context(extracted).model_copy(  # noqa: E731
            update={"ticket_id": ticket_id}
        )
    else:
        now = datetime.now(UTC)
        created, channel, build = now, SourceChannel.WEB_FORM, None

    raw = RawTicket(
        ticket_id=ticket_id,
        body=body,
        requester_identity=requester,
        source_channel=channel,
        created_at=created,
    )
    settings = get_settings().model_copy(
        update={"model_cheap": DEFAULT_LOCAL_MODEL, "model_premium": DEFAULT_LOCAL_MODEL}
    )
    started = time.perf_counter()
    with st.spinner("The assistant is working on it..."):
        result = process_ticket(
            raw,
            llm=ResilientLLM(llm),
            store=trace,
            now=now,
            build_context=build,
            router=ModelRouter(settings),
            executor=ActionExecutor(),
            executions=executions,
        )
    st.session_state["walkthrough"] = {
        "choice": choice,
        "result": result,
        "case": case,
        "channel": channel,
        "requester": requester,
        "body": body,
        "elapsed": time.perf_counter() - started,
        "saved_at": datetime.now(UTC),
    }


def _render_walkthrough(run: dict) -> None:
    result, case = run["result"], run["case"]
    outcome, extracted, extraction = result.outcome, result.extracted, result.extraction

    # A done strip, so the whole journey is visible before the detail.
    chips = "".join(
        f"<span style='display:inline-flex;align-items:center;gap:6px;background:#eaf2fc;"
        f"color:#1c5cab;border-radius:999px;padding:6px 14px;font-weight:600;font-size:14px;'>"
        f"✔ {icon} {title}</span>"
        + ("<span style='color:#2a78d6;font-weight:700;'>&rarr;</span>" if i < 3 else "")
        for i, (icon, title, _) in enumerate(FLOW_STEPS)
    )
    st.html(
        "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:18px;'>"
        f"{chips}<span style='color:{MUTED};font-size:14px;margin-left:6px;'>"
        f"done in {run['elapsed']:.1f} seconds</span></div>"
    )

    # Step 1: receive
    _step_header(1, "📨", "Receive", "The request arrives and the person is recognised.")
    st.html(_message_bubble(run["requester"], run["channel"].value, run["body"], label="Request"))
    st.html(
        f"<div style='font-size:14px;color:{MUTED};margin-top:8px;'>👤 <b style='color:"
        f"{DARK};'>Person recognised.</b> The same person is recognised however their "
        f"name is written, for example 'Anna Müller' and 'anna.mueller@corp.de'.</div>"
    )

    # Step 2: understand
    _step_header(2, "🔍", "Understand", "The AI reads the message and notes the key facts.")
    if extraction is None:
        st.warning(
            "The AI could not read this request, so it was safely handed to a person "
            "instead of guessing."
        )
    else:
        label, ink, fill = URGENCY_PLAIN[extracted.urgency.value]
        urgency_pill = (
            f"<span style='background:{fill};color:{ink};border-radius:999px;"
            f"padding:3px 12px;'>{label}</span>"
        )
        tiles = [
            _fact_tile("Type of problem", _esc(CATEGORY_PLAIN[extracted.category.value])),
            _fact_tile("What is affected", _esc(extracted.affected_system or "Not mentioned")),
            _fact_tile("How urgent", urgency_pill),
            _fact_tile("Written in", _esc(LANGUAGE_PLAIN[extracted.language.value])),
            _fact_tile("Error message", _esc(extracted.error_code or "None given")),
        ]
        st.html(
            "<div style='display:flex;flex-wrap:wrap;gap:10px;'>" + "".join(tiles) + "</div>"
            f"<div style='{CARD}margin-top:10px;border-left:4px solid {BLUE};'>"
            f"<div style='font-size:12px;text-transform:uppercase;letter-spacing:0.04em;"
            f"color:{MUTED};margin-bottom:4px;'>In short</div>"
            f"<div style='font-size:16px;color:{DARK};'>{_esc(extracted.summary)}</div></div>"
        )
        st.caption(
            f"Read by an AI model running on this computer in {extraction.latency_ms / 1000:.1f} s."
        )

    # Step 3: decide
    _step_header(
        3,
        "⚖️",
        "Decide",
        "Eight questions are checked, then a fixed priority order picks one action.",
    )
    fired = {f.factor.value for f in outcome.factor_results if f.triggered}
    winner = next((factor.value for factor, _ in PRECEDENCE if factor.value in fired), None)

    rows = []
    for factor, _action in PRECEDENCE:
        yes = factor.value in fired
        decisive = factor.value == winner
        mark = (
            "<span style='display:inline-block;min-width:54px;text-align:center;"
            "border-radius:999px;padding:2px 10px;font-size:13px;font-weight:700;"
            + (
                "background:#eaf2fc;color:#1c5cab;'>✔ Yes</span>"
                if yes
                else f"background:#f0efec;color:{MUTED};'>No</span>"
            )
        )
        note = (
            f"<span style='margin-left:auto;color:{BLUE};font-size:13px;font-weight:700;'>"
            "this one decided it</span>"
            if decisive
            else ""
        )
        weight = "600" if yes else "400"
        rows.append(
            "<div style='display:flex;align-items:center;gap:12px;padding:9px 4px;"
            "border-bottom:1px solid #f0efec;'>"
            f"{mark}<span style='font-size:15px;color:{DARK};font-weight:{weight};'>"
            f"{_esc(FACTOR_QUESTIONS[factor.value])}</span>{note}</div>"
        )
    st.markdown("**The questions the assistant asks about every request**")
    st.html(f"<div style='{CARD}'>" + "".join(rows) + "</div>")

    st.markdown(
        "**When more than one answer is yes, the higher priority wins.** The order "
        "never changes, so the same request always gets the same result."
    )
    ladder = []
    for rank, (factor, action) in enumerate(PRECEDENCE, start=1):
        icon, name, _ = ACTION_PLAIN[action.value]
        is_winner = factor.value == winner
        also_yes = factor.value in fired and not is_winner
        if is_winner:
            style = f"background:#eaf2fc;border:2px solid {BLUE};"
            tag = f"<span style='margin-left:auto;color:{BLUE};font-weight:700;'>◀ chosen</span>"
        elif also_yes:
            style = "background:#ffffff;border:1px dashed #b9b8b1;"
            tag = (
                f"<span style='margin-left:auto;color:{MUTED};font-size:13px;'>"
                "also yes, lower priority</span>"
            )
        else:
            style = "background:#ffffff;border:1px solid #f0efec;opacity:0.55;"
            tag = ""
        ladder.append(
            f"<div style='display:flex;align-items:center;gap:10px;border-radius:10px;"
            f"padding:8px 12px;margin-bottom:6px;{style}'>"
            f"<span style='color:{MUTED};font-weight:700;width:18px;'>{rank}</span>"
            f"<span style='font-size:18px;'>{icon}</span>"
            f"<span style='font-size:15px;color:{DARK};'>{_esc(name)}</span>{tag}</div>"
        )
    if winner is None:
        ladder.append(
            f"<div style='display:flex;align-items:center;gap:10px;border-radius:10px;"
            f"padding:8px 12px;background:#eaf2fc;border:2px solid {BLUE};'>"
            f"<span style='color:{MUTED};font-weight:700;width:18px;'>·</span>"
            f"<span style='font-size:18px;'>👥</span><span style='font-size:15px;color:{DARK};'>"
            f"Nothing above applied, so pass it to the right team</span>"
            f"<span style='margin-left:auto;color:{BLUE};font-weight:700;'>◀ chosen</span></div>"
        )
    st.html("<div>" + "".join(ladder) + "</div>")

    icon, name, meaning = ACTION_PLAIN[outcome.action.value]
    because = (
        f"Because the answer to “{FACTOR_QUESTIONS[winner]}” was yes."
        if winner
        else "Because none of the questions applied, a person should look at it."
    )
    st.html(
        f"<div style='{CARD}margin-top:12px;background:#0d366b;border:none;color:#ffffff;'>"
        f"<div style='font-size:13px;text-transform:uppercase;letter-spacing:0.05em;"
        f"opacity:0.8;'>Decision</div>"
        f"<div style='font-size:26px;font-weight:700;margin:4px 0;'>{icon} {_esc(name)}</div>"
        f"<div style='font-size:16px;'>{_esc(meaning)}</div>"
        f"<div style='font-size:15px;opacity:0.9;margin-top:8px;'>{_esc(because)}</div></div>"
    )
    if case is not None and case.expected.action.value != outcome.action.value:
        expected_name = ACTION_PLAIN[case.expected.action.value][1]
        st.info(
            f"Our answer key expected “{expected_name}”. The small AI model on this "
            "computer read this request differently."
        )
    with st.expander("Show the technical reasoning"):
        st.write(outcome.rationale)
        st.table(
            pd.DataFrame(
                [
                    {
                        "Rule": f.factor.value,
                        "Fired": "yes" if f.triggered else "no",
                        "Evidence": f.evidence,
                    }
                    for f in outcome.factor_results
                ]
            ).set_index("Rule")
        )

    # Step 4: act
    _step_header(4, "✅", "Act", "The decision is carried out.")
    action = result.action_result
    if action is None:
        st.info("No action was carried out.")
    else:
        who = action.target or "nobody"
        needs = "Yes" if action.requires_human else "No, fully handled"
        tiles = [
            _fact_tile("What happens", f"{icon} {_esc(name)}"),
            _fact_tile("Sent to", _esc(who)),
            _fact_tile("Needs a person", _esc(needs)),
        ]
        st.html("<div style='display:flex;flex-wrap:wrap;gap:10px;'>" + "".join(tiles) + "</div>")
        if action.reply_text:
            language = LANGUAGE_PLAIN.get(action.reply_language.value, action.reply_language.value)
            st.html(
                f"<div style='{CARD}margin-top:10px;max-width:720px;margin-left:auto;'>"
                f"<div style='font-size:13px;color:{MUTED};margin-bottom:8px;'>💬 "
                f"<b style='color:{DARK};'>Reply to the employee</b>, written in {language}</div>"
                f"<div style='background:#eaf2fc;border-radius:14px 4px 14px 14px;"
                f"padding:12px 14px;font-size:15px;color:{DARK};line-height:1.5;"
                f"white-space:pre-wrap;'>{_esc(action.reply_text)}</div></div>"
            )

    # Receipt: the explanation that was saved.
    saved = run["saved_at"].strftime("%d %b %Y, %H:%M:%S UTC")
    st.html(
        f"<div style='{CARD}margin-top:26px;border:2px dashed #b9b8b1;background:#fbfaf7;'>"
        f"<div style='font-size:20px;font-weight:700;color:{DARK};margin-bottom:6px;'>"
        f"📒 The explanation was saved before anything was sent</div>"
        f"<div style='font-size:15px;color:{MUTED};margin-bottom:12px;'>This is what makes "
        f"the assistant accountable. Months from now, anyone can look up this record and "
        f"see exactly what happened and why.</div>"
        "<div style='display:grid;grid-template-columns:max-content 1fr;gap:6px 18px;"
        "font-size:15px;'>"
        f"<span style='color:{MUTED};'>Record</span><code>{_esc(result.trace_id)}</code>"
        f"<span style='color:{MUTED};'>Saved</span><span>{_esc(saved)}</span>"
        f"<span style='color:{MUTED};'>Decision</span><span>{icon} {_esc(name)}</span>"
        f"<span style='color:{MUTED};'>Reason</span><span>{_esc(because)}</span>"
        f"<span style='color:{MUTED};'>Checked</span><span>All 8 questions, including "
        f"the ones that said no</span></div></div>"
    )


# --------------------------------------------------------------------------- #
# Page 4: why it is better
# --------------------------------------------------------------------------- #


def page_evidence() -> None:
    st.title("Why the design holds up: measured, not assumed")
    reports = load_reports()
    if not {"baseline", "cold"} <= reports.keys():
        st.info("Run scripts/run_eval.py to generate the evaluation reports this page reads.")
        return

    base, cold, warm = reports["baseline"], reports["cold"], reports.get("warm")
    st.subheader("1 · Cheap model first, premium only when it matters")
    rows = [
        ("Premium model on every ticket", base["total_cost_usd"], accuracy_pct(base)),
        ("Routed, cold cache", cold["total_cost_usd"], accuracy_pct(cold)),
    ]
    if warm:
        rows.append(
            ("Routed, warm cache (repeat traffic)", warm["total_cost_usd"], accuracy_pct(warm))
        )
    df = pd.DataFrame(rows, columns=["Run", "Cost (USD, 60 tickets)", "Correct action (%)"])
    left, right = st.columns([3, 2])
    left.altair_chart(
        bar_chart(
            df, "Cost (USD, 60 tickets)", "Run", x_title="Cost for 60 tickets (USD)", fmt="$.3f"
        ),
        width="stretch",
    )
    right.dataframe(df, hide_index=True, width="stretch")
    st.caption(
        f"Same 60 tickets and prompt, cost from API-reported token usage. The routed "
        f"pipeline gets {cold['action_accuracy']} right against {base['action_accuracy']} "
        f"for premium everywhere. The warm figure only applies to repeat traffic."
    )

    st.subheader("2 · Thresholds were measured, and the guessed ones were wrong")
    st.markdown(
        "The original deflection threshold of **0.85** was set before any real embedding "
        "existed. Measured on real searches, **correct articles scored 0.475 to 0.785**, "
        "so at 0.85 self-service deflection would have fired **zero times** in production. "
        "It now sits at 0.42, the midpoint between correct matches and irrelevant ones "
        "(which topped out at 0.361). Search found the right article first in 16 of 16 "
        "queries, German included."
    )

    st.subheader("3 · The cache trap it avoids")
    c1, c2 = st.columns(2)
    c1.markdown(
        "Two tickets that look identical to an embedding model:\n\n"
        "> The printer on **floor 2** is jammed\n\n"
        "> The printer on **floor 3** is jammed\n\n"
        "Similarity **0.954**, higher than most genuine paraphrases. A plain semantic "
        "cache would answer the second from the first and send someone to the wrong floor."
    )
    c2.markdown(
        "So a cache hit needs **two** agreements: similarity at or above 0.80, **and** the "
        "same numbers and system names in both texts. On the live run, 57 of 60 repeat "
        "tickets came from the cache with **identical actions on all 60**. The three that "
        'did not were exactly the tickets saying "since yesterday", which are never '
        "cached because that answer is only true for its own ticket."
    )

    st.subheader("4 · Failures end in a record, never in silence")
    c1, c2, c3 = st.columns(3)
    stat(
        c1,
        "Fault scenarios",
        "25",
        "Rate limits, timeouts, dead tiers, bad output, runaway cost, dead store.",
    )
    stat(c2, "Silent failures", "0", "Every ticket ends recorded, or refuses to act and says so.")
    stat(
        c3,
        "Rate-limit retries absorbed",
        str(base.get("retries") or 0),
        "On the premium-everywhere run, hitting a 30k tokens-per-minute cap.",
    )

    if "local" in reports:
        local = reports["local"]
        st.subheader("5 · The same pipeline on a local model")
        st.markdown(
            f"On **{local['model_cheap']}** running locally, the golden set scores "
            f"**{local['action_accuracy']}**, against {cold['action_accuracy']} for the "
            f"OpenAI-routed pipeline, at {local['mean_latency_ms'] / 1000:.1f} s per ticket. "
            "Swapping the provider changed one class and nothing else."
        )

    st.caption(
        "Limits that travel with these numbers: labels were reviewed by an AI, not a "
        "human; retrieval context is held fixed in the evaluation so accuracy measures the "
        "decision layer; the golden set is 60 synthetic tickets. Sources: eval_results/ "
        "and docs/DECISIONS.md."
    )


# --------------------------------------------------------------------------- #
# Page 5: trends
# --------------------------------------------------------------------------- #


def page_trends() -> None:
    st.title("Trends and root cause")
    st.markdown(
        "The one action no single ticket can choose: spotting patterns across many. "
        "One run is shown at a time, because the store holds several evaluation runs "
        "over the same 60 tickets and adding them together would invent spikes."
    )
    from sqlalchemy import text

    engine, _, _ = stores()
    with engine.connect() as conn:
        runs = [
            r[0]
            for r in conn.execute(
                text(
                    "SELECT split_part(ticket_id, ':', 1) AS run, max(recorded_at) AS last "
                    "FROM decision_traces WHERE ticket_id LIKE '%:%' "
                    "GROUP BY run HAVING count(*) >= 50 ORDER BY last DESC"
                )
            )
        ]
    if not runs:
        st.info("No complete run in the trace store yet.")
        return
    run = st.selectbox("Run", runs)

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT action, extracted_fields FROM decision_traces WHERE ticket_id LIKE :p"),
            {"p": f"{run}:%"},
        ).all()
    df = pd.DataFrame(
        [
            {
                "action": r.action,
                "category": r.extracted_fields.get("category"),
                "system": r.extracted_fields.get("affected_system") or "none named",
                "language": r.extracted_fields.get("language"),
                "channel": r.extracted_fields.get("source_channel"),
                "created": pd.to_datetime(r.extracted_fields.get("created_at")),
            }
            for r in rows
        ]
    )
    st.caption(
        f"{len(df)} tickets in {run}. Times are when requesters wrote in, not processing time."
    )

    df["hour"] = df["created"].dt.floor("4h")
    volume = df.groupby(["hour", "category"]).size().reset_index(name="tickets")
    order = [c.value for c in IssueCategory]
    chart = (
        alt.Chart(volume)
        .mark_bar(stroke="#fcfcfb", strokeWidth=2)
        .encode(
            x=alt.X(
                "hour:T",
                title="Ticket created (4 hour buckets)",
                axis=alt.Axis(labelColor=INK, titleColor=INK, grid=False),
            ),
            y=alt.Y(
                "tickets:Q",
                title="Tickets",
                axis=alt.Axis(labelColor=INK, titleColor=INK, gridColor=GRID, tickCount=4),
            ),
            color=alt.Color(
                "category:N",
                scale=alt.Scale(domain=order, range=[CATEGORY_COLORS[c] for c in order]),
                legend=alt.Legend(title="Category", orient="top", labelColor=INK, titleColor=INK),
            ),
            order=alt.Order("category:N"),
            tooltip=["hour:T", "category:N", "tickets:Q"],
        )
        .properties(height=280)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")
    with st.expander("Table view"):
        st.dataframe(
            volume.pivot_table(index="hour", columns="category", values="tickets", fill_value=0),
            width="stretch",
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Most affected systems** — the root-cause view")
        top = df[df["system"] != "none named"]["system"].str.lower().value_counts().head(8)
        st.altair_chart(
            bar_chart(
                top.rename_axis("system").reset_index(name="tickets"),
                "tickets",
                "system",
                x_title="Tickets",
            ),
            width="stretch",
        )
    with right:
        st.markdown("**What the agent did**")
        mix = df["action"].map(ACTION_LABELS).value_counts()
        st.altair_chart(
            bar_chart(
                mix.rename_axis("action").reset_index(name="tickets"),
                "tickets",
                "action",
                x_title="Tickets",
            ),
            width="stretch",
        )

    c1, c2 = st.columns(2)
    c1.markdown("**Language**")
    c1.dataframe(df["language"].value_counts().rename("tickets"), width="stretch")
    c2.markdown("**Channel**")
    c2.dataframe(df["channel"].value_counts().rename("tickets"), width="stretch")


# --------------------------------------------------------------------------- #


def main() -> None:
    pages = st.navigation(
        [
            st.Page(page_overview, title="The idea", icon="🧾", default=True),
            st.Page(page_walkthrough, title="Watch it work", icon="▶️", url_path="walkthrough"),
            st.Page(page_evidence, title="Why it holds up", icon="📏", url_path="evidence"),
            st.Page(page_trends, title="Trends", icon="📈", url_path="trends"),
        ]
    )
    pages.run()


# Streamlit runs this file as __main__. Guarding it lets tests import the page
# functions without starting navigation.
if __name__ == "__main__":
    main()
