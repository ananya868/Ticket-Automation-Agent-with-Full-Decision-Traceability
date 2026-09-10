"""Golden set validation. Free, offline, runs in CI.

A golden set is only worth something if its labels are internally consistent
and it actually covers what the system does. These tests check both before any
money is spent measuring a model against it.

The oracle test is the important one: it feeds each case's correct extracted
fields straight into the decision engine. If the engine cannot reach the
labelled action from perfect inputs, the label or the engine is wrong, and a
model accuracy number measured on top of that would be meaningless.
"""

from __future__ import annotations

import re
from collections import Counter

import pytest

from ticket_agent.decision.engine import decide
from ticket_agent.domain.enums import AgentAction, IssueCategory, Language
from ticket_agent.evaluation.golden import load_golden_set
from ticket_agent.pipeline.extraction import SYSTEM_PROMPT


@pytest.fixture(scope="module")
def golden():
    return load_golden_set()


def few_shot_bodies() -> list[str]:
    """The ticket texts quoted as worked examples in the extraction prompt."""
    return [
        " ".join(m.split()) for m in re.findall(r'Ticket: "(.*?)"', SYSTEM_PROMPT, flags=re.DOTALL)
    ]


def tokens(text: str) -> set[str]:
    return {w.strip(".,;:!?'\"").lower() for w in text.split() if w.strip(".,;:!?'\"")}


class TestStructure:
    def test_loads_and_validates(self, golden):
        assert golden.cases

    def test_ids_are_contiguous(self, golden):
        """Gaps usually mean a case was deleted without a note."""
        assert [c.id for c in golden.cases] == [
            f"G{i:03d}" for i in range(1, len(golden.cases) + 1)
        ]

    def test_every_case_explains_its_label(self, golden):
        assert all(len(c.notes) > 20 for c in golden.cases)


class TestCoverage:
    def test_every_selectable_action_is_well_represented(self, golden):
        counts = Counter(c.expected.action for c in golden.cases)
        selectable = set(AgentAction) - {AgentAction.TREND_REPORTING}
        thin = {a.value: counts.get(a, 0) for a in selectable if counts.get(a, 0) < 5}
        assert not thin, f"actions with fewer than 5 cases: {thin}"

    def test_trend_reporting_is_not_a_per_ticket_label(self, golden):
        assert all(c.expected.action is not AgentAction.TREND_REPORTING for c in golden.cases)

    def test_every_category_is_represented(self, golden):
        assert {c.expected.category for c in golden.cases} == set(IssueCategory)

    def test_both_languages_are_substantially_represented(self, golden):
        """Bilingual is a requirement, so neither language can be a token sample."""
        counts = Counter(c.expected.language for c in golden.cases)
        total = len(golden.cases)
        for lang in Language:
            assert counts[lang] / total >= 0.40, f"{lang.value} is {counts[lang]}/{total}"

    def test_includes_conflict_cases(self, golden):
        """Cases where several factors fire and precedence has to decide."""
        conflicts = [c for c in golden.cases if "Conflict case" in c.notes]
        assert len(conflicts) >= 8

    def test_includes_near_miss_cases(self, golden):
        """Cases just the wrong side of a threshold, to catch off-by-one policy."""
        near = [c for c in golden.cases if "Near-miss" in c.notes or "Boundary" in c.notes]
        assert len(near) >= 5


class TestNoLeakage:
    def test_no_case_reuses_a_few_shot_example(self, golden):
        """Scoring the model on its own worked examples would inflate accuracy."""
        examples = few_shot_bodies()
        assert len(examples) >= 3, "could not find the few-shot examples in the prompt"
        for case in golden.cases:
            for example in examples:
                a, b = tokens(case.body), tokens(example)
                overlap = len(a & b) / len(a | b)
                assert overlap < 0.5, (
                    f"{case.id} overlaps {overlap:.0%} with a few-shot example: {example!r}"
                )


class TestOracle:
    def test_engine_reaches_every_label_from_perfect_extraction(self, golden):
        """The label consistency check. Must be 100%, not merely high."""
        wrong = []
        for case in golden.cases:
            outcome = decide(case.decision_context(case.oracle_extraction()))
            if outcome.action is not case.expected.action:
                wrong.append(
                    f"{case.id}: labelled {case.expected.action.value}, engine chose "
                    f"{outcome.action.value}. {outcome.rationale}"
                )
        assert not wrong, "\n".join(wrong)

    def test_conflict_cases_really_have_competing_factors(self, golden):
        """A 'conflict case' where only one factor fires is mislabelled as a test."""
        for case in golden.cases:
            if "Conflict case" not in case.notes:
                continue
            outcome = decide(case.decision_context(case.oracle_extraction()))
            fired = outcome.triggered_factors
            assert len(fired) >= 2, f"{case.id} is marked as a conflict but only {fired} fired"
