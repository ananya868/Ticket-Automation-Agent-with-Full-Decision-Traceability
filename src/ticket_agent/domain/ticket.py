"""Ticket schemas.

`ExtractedTicket` is the contract the extraction node must satisfy. It is the
schema handed to the LLM as a structured output, which caps output token bloat
and rejects malformed or hallucinated fields before the decision layer sees
them.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ticket_agent.domain.enums import (
    IssueCategory,
    Language,
    SourceChannel,
    Urgency,
)


def normalize_requester_id(identity: str) -> str:
    """Derive a stable requester ID from whatever identity string arrived.

    The same person shows up as "Anna Müller", "anna.mueller@corp.de", and
    "A. Mueller". Duplicate detection is only meaningful if those collapse to
    one ID, so normalize hard: lowercase, strip the mail domain, fold German
    umlauts, drop non-alphanumerics, then hash for a fixed-width identifier.
    """
    value = identity.strip().lower()
    if "@" in value:
        value = value.split("@", 1)[0]
    folds = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}
    for src, dst in folds.items():
        value = value.replace(src, dst)
    value = re.sub(r"[^a-z0-9]", "", value)
    if not value:
        raise ValueError("requester identity normalized to an empty string")
    return "req_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


class RawTicket(BaseModel):
    """A ticket as it arrives, before any model touches it."""

    model_config = ConfigDict(frozen=True)

    ticket_id: str
    body: str = Field(min_length=1)
    requester_identity: str = Field(min_length=1)
    source_channel: SourceChannel
    created_at: datetime
    has_attachment: bool = False


class ExtractedTicket(BaseModel):
    """The 12 locked data points."""

    model_config = ConfigDict(frozen=True)

    # 1, 2: who asked, and the stable ID that survives naming variants
    requester_identity: str = Field(min_length=1)
    requester_id: str = Field(min_length=1)

    # 3, 4: what is broken and where
    category: IssueCategory
    affected_system: str | None = None

    # 5: explicit words or implicit signals such as repeated failed attempts
    urgency: Urgency

    # 6: agent-written paraphrase, never the raw body
    summary: str = Field(min_length=1, max_length=400)

    # 7, 8: when it started (if stated) and when the ticket was filed
    first_occurrence: datetime | None = None
    created_at: datetime

    # 9: verbatim error text or code, if the ticket carried one
    error_code: str | None = None

    # 10: compact tags driving KB match and duplicate detection
    symptom_keywords: list[str] = Field(default_factory=list, max_length=12)

    # 11, 12: provenance and evidence
    source_channel: SourceChannel
    has_attachment: bool = False

    # Not one of the 12, but required for routing German tickets to German
    # templates and replies.
    language: Language

    @field_validator("symptom_keywords")
    @classmethod
    def _normalize_keywords(cls, values: list[str]) -> list[str]:
        """Lowercase, strip, drop blanks and duplicates, preserve order."""
        seen: dict[str, None] = {}
        for value in values:
            cleaned = value.strip().lower()
            if cleaned:
                seen.setdefault(cleaned, None)
        return list(seen)

    @field_validator("summary")
    @classmethod
    def _summary_is_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("summary must not be blank")
        return cleaned

    @property
    def has_enough_info(self) -> bool:
        """Factor 3 needs a system named or an error code present.

        Without either, the agent has nothing concrete to act on and must ask
        rather than guess.
        """
        return bool(self.affected_system or self.error_code)
