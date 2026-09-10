"""How an extraction is compared against a golden label.

These rules are fixed before any evaluation run. Changing a comparison rule
after seeing results is how accuracy numbers get quietly inflated, so every
rule here is deliberately simple and documented, and loosening one is a
visible code change rather than a judgement call made at report time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ticket_agent.domain.enums import URGENCY_RANK, AgentAction
from ticket_agent.domain.ticket import ExtractedTicket
from ticket_agent.evaluation.golden import ExpectedOutcome

#: Fields scored per case, in report order.
SCORED_FIELDS = (
    "category",
    "affected_system",
    "urgency",
    "language",
    "error_code",
    "first_occurrence",
    "ambiguous",
)


def system_matches(got: str | None, aliases: list[str]) -> bool:
    """Null must match null. Otherwise a loose, alias-based containment match.

    Containment in either direction, because "gemeinsames Laufwerk fuer Q3"
    and "shared drive" are both correct extractions of the same system and an
    exact-string rule would mark one of them wrong for no useful reason.
    """
    if not aliases:
        return got is None
    if got is None:
        return False
    value = got.lower().strip()
    return any(alias in value or value in alias for alias in aliases)


def error_code_matches(got: str | None, expected: str | None) -> bool:
    """Exact after trimming and case folding. Null must match null.

    Deliberately strict: an error code is copied, not paraphrased, and a
    paraphrased code is useless for searching logs.
    """
    if expected is None:
        return got is None
    if got is None:
        return False
    return got.strip().casefold() == expected.strip().casefold()


@dataclass(frozen=True)
class FieldScores:
    case_id: str
    fields: dict[str, bool]
    #: Urgency off by exactly one level. Reported separately, never counted as
    #: correct, because "high" versus "blocking" is the difference between a
    #: routed ticket and an escalation.
    urgency_within_one: bool

    @property
    def all_correct(self) -> bool:
        return all(self.fields.values())


def score_extraction(
    case_id: str, got: ExtractedTicket, ambiguous: bool, exp: ExpectedOutcome
) -> FieldScores:
    rank_gap = abs(URGENCY_RANK[got.urgency] - URGENCY_RANK[exp.urgency])
    return FieldScores(
        case_id=case_id,
        fields={
            "category": got.category is exp.category,
            "affected_system": system_matches(got.affected_system, exp.affected_system_any),
            "urgency": got.urgency is exp.urgency,
            "language": got.language is exp.language,
            "error_code": error_code_matches(got.error_code, exp.error_code),
            "first_occurrence": (got.first_occurrence is not None) == exp.has_first_occurrence,
            "ambiguous": ambiguous == exp.ambiguous,
        },
        urgency_within_one=rank_gap <= 1,
    )


@dataclass
class Tally:
    """Correct over total, with no rounding until it is printed."""

    correct: int = 0
    total: int = 0

    def add(self, ok: bool) -> None:
        self.total += 1
        self.correct += int(ok)

    @property
    def rate(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def __str__(self) -> str:
        return f"{self.correct}/{self.total} ({self.rate:.1%})"


@dataclass
class ActionConfusion:
    """Expected action versus chosen action, for every case."""

    pairs: list[tuple[AgentAction, AgentAction]] = field(default_factory=list)

    def add(self, expected: AgentAction, chosen: AgentAction) -> None:
        self.pairs.append((expected, chosen))

    def mistakes(self) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = {}
        for exp, got in self.pairs:
            if exp is not got:
                key = (exp.value, got.value)
                out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def per_action(self) -> dict[str, Tally]:
        out: dict[str, Tally] = {}
        for exp, got in self.pairs:
            out.setdefault(exp.value, Tally()).add(exp is got)
        return dict(sorted(out.items()))
