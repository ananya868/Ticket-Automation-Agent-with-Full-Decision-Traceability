"""Semantic cache for extraction results.

A helpdesk queue is repetitive. "I forgot my password", "Passwort vergessen"
and "can you reset my password" are three tickets and one piece of work for
the model. This cache answers the later ones from the first.

**Similarity alone cannot gate this cache.** Measured on the calibration pairs,
"the printer on floor 2 is jammed" and "the printer on floor 3 is jammed"
score 0.954, higher than five of the six genuine paraphrases. A cache hit
replaces the model's reading of a ticket, so serving one of those from the
other is not a slower answer, it is a wrong one: the wrong floor, the wrong
system, the wrong fix.

What separates those pairs is not meaning, it is specifics: a number, or the
name of a system. So a hit needs two independent things to agree:

1. embedding similarity at or above the calibrated threshold, and
2. `specifics_match`, a deterministic check that both texts name the same
   numbers and the same systems.

Two more rules keep it honest:

* **Nothing time-relative is cached.** An extraction that resolved "since
  yesterday" into a timestamp is only true for the ticket it came from, so
  entries carrying a first occurrence are refused at write time.
* **The cache can never fail a ticket.** Every Redis error is swallowed and
  counted as a miss. A cache that takes the queue down when it breaks is worse
  than no cache.

A hit is recorded in the audit trail as `ModelTier.CACHED`, so an auditor sees
that a decision reused an earlier reading rather than making a fresh one.
"""

from __future__ import annotations

import json
import re
import struct
import time
import uuid
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from ticket_agent.retrieval.embeddings import Embedder

KEY_PREFIX = "exc:"
INDEX_BASE = "idx:extraction_cache"

#: Seven days. Long enough that a weekly recurring issue still hits, short
#: enough that a prompt or taxonomy change ages out instead of serving stale
#: readings forever.
DEFAULT_TTL_SECONDS = 7 * 24 * 3600

#: Calibrated: genuine paraphrases scored 0.806 and above, and every pair below
#: this that the guard would have allowed through was a different ticket.
#: See scripts/calibrate_retrieval.py and docs/DECISIONS.md D8.
DEFAULT_THRESHOLD = 0.80

#: System and resource names that change the meaning of an otherwise identical
#: sentence. Seeded from the knowledge base and template vocabulary. Anything
#: missing here is caught by the similarity threshold or produces a miss, never
#: a wrong hit on its own, because the number check runs as well.
SYSTEM_WORDS = frozenset(
    {
        "vpn",
        "wifi",
        "wi-fi",
        "wlan",
        "lan",
        "ethernet",
        "internet",
        "windows",
        "outlook",
        "teams",
        "excel",
        "powerpoint",
        "onenote",
        "word",
        "sap",
        "okta",
        "jira",
        "confluence",
        "sharepoint",
        "citrix",
        "zoom",
        "chrome",
        "salesforce",
        "workday",
        "intranet",
        "acrobat",
        "adobe",
        "printer",
        "drucker",
        "laptop",
        "notebook",
        "monitor",
        "bildschirm",
        "scanner",
        "headset",
        "dock",
        "docking",
        "battery",
        "akku",
        "maus",
        "mouse",
        "tastatur",
        "keyboard",
        "kamera",
        "camera",
        "handy",
        "phone",
        "iphone",
        "android",
        "finance",
        "hr",
        "marketing",
        "sales",
        "vertrieb",
        "buchhaltung",
        "crm",
        "erp",
        "portal",
        "badge",
        "drive",
        "laufwerk",
    }
)

_TOKEN = re.compile(r"[a-zA-ZÀ-ɏ]+|\d+")


@dataclass(frozen=True)
class CacheHit:
    payload: dict
    similarity: float
    key: str
    #: The text the cached entry was extracted from, needed by the guard and
    #: useful in an audit trail.
    source_text: str


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def numbers_in(text: str) -> set[str]:
    return {t for t in _tokens(text) if t.isdigit()}


def systems_in(text: str) -> set[str]:
    return {t for t in _tokens(text) if t in SYSTEM_WORDS}


def specifics_match(left: str, right: str) -> bool:
    """Do these two texts name the same numbers and the same systems?

    This is what stops floor 2 answering for floor 3, and a Windows password
    answering for an SAP one. It is deliberately literal: when in doubt it
    rejects, and a rejection only costs a normal model call.
    """
    return numbers_in(left) == numbers_in(right) and systems_in(left) == systems_in(right)


class SemanticCache:
    """Vector-similarity cache over Redis, gated by a specifics check.

    `namespace` separates entries that must never be shared: a different model
    or a different prompt produces a different reading of the same text, so
    both belong in the key space rather than being silently mixed.
    """

    def __init__(
        self,
        client,
        embedder: Embedder,
        *,
        namespace: str,
        threshold: float = DEFAULT_THRESHOLD,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._threshold = threshold
        self._namespace = namespace
        self._ttl = ttl_seconds
        #: Counters, so the hit rate is reported rather than assumed.
        self.hits = 0
        self.misses = 0
        self.guard_rejections = 0
        self.errors = 0
        self.embedding_cost_usd = 0.0

    @property
    def index_name(self) -> str:
        """The dimension is part of the name.

        A RediSearch index fixes its vector width at creation. Sharing one name
        across embedders of different widths would leave every query failing
        quietly as a miss, which is the worst kind of cache bug: invisible.
        """
        return f"{INDEX_BASE}:{self._embedder.dimensions}"

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def ensure_index(self) -> bool:
        """Create the vector index if missing. False when unavailable."""
        # The stored field is "extraction", not "payload": redis-py reserves
        # "payload" on its Document class and every search result would fail to
        # parse, which this cache would then report as an ordinary miss.
        from redis.commands.search.field import NumericField, TagField, TextField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType

        try:
            self._client.ft(self.index_name).info()
            return True
        except Exception:
            pass
        try:
            self._client.ft(self.index_name).create_index(
                (
                    VectorField(
                        "vector",
                        "HNSW",
                        {
                            "TYPE": "FLOAT32",
                            "DIM": self._embedder.dimensions,
                            "DISTANCE_METRIC": "COSINE",
                        },
                    ),
                    TagField("namespace"),
                    TextField("extraction"),
                    TextField("source"),
                    NumericField("created"),
                ),
                definition=IndexDefinition(prefix=[KEY_PREFIX], index_type=IndexType.HASH),
            )
            return True
        except Exception:
            self.errors += 1
            return False

    def get(self, text: str) -> CacheHit | None:
        """The nearest cached reading of this text, if it is safe to reuse."""
        from redis.commands.search.query import Query

        try:
            vector = self._embed(text)
            query = (
                Query(f"(@namespace:{{{self._namespace}}})=>[KNN 1 @vector $v AS score]")
                .return_fields("extraction", "source", "score")
                .sort_by("score")
                .dialect(2)
            )
            response = self._client.ft(self.index_name).search(
                query, query_params={"v": _to_bytes(vector)}
            )
        except Exception:
            # Redis down, index missing, malformed response: all a miss.
            self.errors += 1
            self.misses += 1
            return None

        if not response.docs:
            self.misses += 1
            return None

        doc = response.docs[0]
        # RediSearch reports cosine distance, where 0 means identical.
        similarity = 1.0 - float(doc.score)
        source = getattr(doc, "source", "")
        if similarity < self._threshold:
            self.misses += 1
            return None
        if not specifics_match(text, source):
            # Close enough to look the same, different in the way that matters.
            self.guard_rejections += 1
            self.misses += 1
            return None

        try:
            payload = json.loads(doc.extraction)
        except (ValueError, AttributeError):
            self.errors += 1
            self.misses += 1
            return None

        self.hits += 1
        return CacheHit(payload=payload, similarity=similarity, key=doc.id, source_text=source)

    def put(self, text: str, parsed: BaseModel) -> bool:
        """Remember this reading. False when refused or not stored.

        Refused when the extraction resolved a relative time expression: that
        answer is only true for the ticket it came from.
        """
        if getattr(parsed, "first_occurrence_iso", None):
            return False
        try:
            key = f"{KEY_PREFIX}{uuid.uuid4().hex}"
            self._client.hset(
                key,
                mapping={
                    "vector": _to_bytes(self._embed(text)),
                    "namespace": self._namespace,
                    "extraction": parsed.model_dump_json(),
                    "source": text[:500],
                    "created": int(time.time()),
                },
            )
            self._client.expire(key, self._ttl)
            return True
        except Exception:
            self.errors += 1
            return False

    def parse_hit[T: BaseModel](self, hit: CacheHit, schema: type[T]) -> T | None:
        """Validate a cached payload against the current schema.

        An entry written before a schema change is discarded rather than forced
        into the new shape.
        """
        try:
            return schema.model_validate(hit.payload)
        except ValidationError:
            self.errors += 1
            return None

    def _embed(self, text: str) -> list[float]:
        result = self._embedder.embed([text])
        self.embedding_cost_usd += result.cost_usd
        return result.vectors[0]


def _to_bytes(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)
