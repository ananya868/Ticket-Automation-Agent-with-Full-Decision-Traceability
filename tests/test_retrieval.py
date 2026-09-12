"""Retrieval against a real Qdrant, with a deterministic fake embedder.

The fake is a bag-of-words hash: shared words produce a high cosine score,
unrelated text produces a low one. That is enough to test what is ours, which
is the filtering, the time windows, the exclusions and the volume arithmetic,
without paying for embeddings or depending on a model's behaviour.

Whether real embeddings actually separate relevant articles from irrelevant
ones is a different question, measured separately on live data.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from tests.conftest import require_service
from ticket_agent.decision.policy import DEFAULT_POLICY
from ticket_agent.domain.enums import IssueCategory
from ticket_agent.retrieval.embeddings import EmbeddingResult
from ticket_agent.retrieval.service import LiveContextBuilder, QdrantRetrieval, query_text
from ticket_agent.retrieval.store import (
    KB_COLLECTION,
    TEMPLATE_COLLECTION,
    QdrantStore,
)

pytestmark = pytest.mark.integration

NOW = datetime(2026, 9, 12, 12, 0, tzinfo=UTC)
DIM = 64


class FakeEmbedder:
    """Deterministic bag-of-words hashing, normalized to unit length."""

    def __init__(self, dimensions: int = DIM) -> None:
        self._dimensions = dimensions
        self.calls = 0

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> EmbeddingResult:
        self.calls += 1
        vectors = []
        for text in texts:
            vec = [0.0] * self._dimensions
            for word in text.lower().split():
                digest = hashlib.sha256(word.encode()).digest()
                vec[int.from_bytes(digest[:4], "big") % self._dimensions] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return EmbeddingResult(vectors, "fake-embedder", input_tokens=len(texts))


@pytest.fixture(scope="module")
def store():
    from qdrant_client import QdrantClient

    from ticket_agent.config import get_settings

    settings = get_settings()
    try:
        client = QdrantClient(url=settings.qdrant_url, timeout=5)
        client.get_collections()
    except Exception as exc:  # pragma: no cover
        require_service("Qdrant", exc)

    qdrant = QdrantStore(client, prefix=f"test_{uuid.uuid4().hex[:8]}_", dimensions=DIM)
    qdrant.ensure_collections()
    yield qdrant
    qdrant.drop_collections()


@pytest.fixture(scope="module")
def embedder():
    return FakeEmbedder()


@pytest.fixture(scope="module")
def seeded(store, embedder):
    """A small knowledge base and template set, indexed once for the module."""
    articles = [
        ("KB-VPN", "VPN disconnects every few minutes", "vpn drops unstable connection cable"),
        ("KB-PW", "Reset your Windows password", "password reset windows portal sms"),
        ("KB-PRINT", "Printer pulls paper crooked", "printer paper jam rollers tray"),
    ]
    store.upsert(
        KB_COLLECTION,
        [
            (
                aid,
                embedder.embed([f"{title} {body}"]).vectors[0],
                {"article_id": aid, "title": title, "body": body},
            )
            for aid, title, body in articles
        ],
    )
    templates = [
        ("TPL-PW-RESET", "password_account", "password reset windows portal sms"),
        ("TPL-HW-SWAP", "hardware_fault", "replace broken hardware device swap"),
    ]
    store.upsert(
        TEMPLATE_COLLECTION,
        [
            (
                tid,
                embedder.embed([text]).vectors[0],
                {"template_id": tid, "category": category, "reply_en": "do the thing"},
            )
            for tid, category, text in templates
        ],
    )
    return store


def ticket(extracted_fixture, **overrides):
    return extracted_fixture.model_copy(update=overrides)


class TestKnowledgeBaseSearch:
    def test_finds_the_matching_article_first(self, seeded, embedder):
        vector = embedder.embed(["vpn drops unstable connection"]).vectors[0]
        hits = seeded.search_kb(vector, limit=3)
        assert hits[0].payload["article_id"] == "KB-VPN"

    def test_unrelated_query_scores_lower_than_a_match(self, seeded, embedder):
        match = seeded.search_kb(embedder.embed(["password reset windows"]).vectors[0])[0]
        unrelated = seeded.search_kb(embedder.embed(["zebra giraffe pineapple"]).vectors[0])[0]
        assert match.score > unrelated.score

    def test_scores_stay_within_zero_and_one(self, seeded, embedder):
        """The decision layer treats these as probabilities."""
        for hit in seeded.search_kb(embedder.embed(["printer paper jam"]).vectors[0], limit=3):
            assert 0.0 <= hit.score <= 1.0


class TestTemplateSearch:
    def test_only_returns_templates_from_the_ticket_category(self, seeded, embedder):
        """A password template must never be offered for a hardware fault."""
        vector = embedder.embed(["password reset windows portal sms"]).vectors[0]
        hits = seeded.search_templates(vector, category="hardware_fault", limit=1)
        assert hits and hits[0].payload["template_id"] == "TPL-HW-SWAP"

    def test_returns_nothing_for_a_category_with_no_templates(self, seeded, embedder):
        vector = embedder.embed(["anything at all"]).vectors[0]
        assert seeded.search_templates(vector, category="access_request") == []


class TestTicketHistory:
    @pytest.fixture(autouse=True)
    def tickets(self, seeded, embedder):
        rows = [
            ("T-RECENT-A", "req_alice", 10, "vpn drops at home"),
            ("T-RECENT-B", "req_bob", 30, "vpn drops at home"),
            ("T-OLD", "req_carol", 60 * 26, "vpn drops at home"),
            ("T-ALICE-OLD", "req_alice", 60 * 24 * 3, "vpn drops at home"),
            ("T-ALICE-ANCIENT", "req_alice", 60 * 24 * 30, "vpn drops at home"),
        ]
        for tid, requester, minutes_ago, text in rows:
            seeded.index_ticket(
                tid,
                embedder.embed([text]).vectors[0],
                requester_id=requester,
                category="network_connectivity",
                created_at=NOW - timedelta(minutes=minutes_ago),
                summary=text,
                keywords=["vpn"],
            )

    def test_recent_search_respects_the_incident_window(self, seeded, embedder):
        vector = embedder.embed(["vpn drops at home"]).vectors[0]
        hits = seeded.search_recent_tickets(vector, since=NOW - timedelta(hours=1))
        found = {h.payload["ticket_id"] for h in hits}
        assert found == {"T-RECENT-A", "T-RECENT-B"}

    def test_a_ticket_is_never_its_own_match(self, seeded, embedder):
        vector = embedder.embed(["vpn drops at home"]).vectors[0]
        hits = seeded.search_recent_tickets(
            vector, since=NOW - timedelta(hours=1), exclude_ticket_id="T-RECENT-A"
        )
        assert "T-RECENT-A" not in {h.payload["ticket_id"] for h in hits}

    def test_requester_history_is_scoped_to_one_person(self, seeded, embedder):
        vector = embedder.embed(["vpn drops at home"]).vectors[0]
        hits = seeded.search_requester_history(
            vector, requester_id="req_alice", since=NOW - timedelta(days=7)
        )
        ids = {h.payload["ticket_id"] for h in hits}
        assert ids == {"T-RECENT-A", "T-ALICE-OLD"}

    def test_requester_history_respects_the_duplicate_window(self, seeded, embedder):
        """The 30 day old ticket is outside the 7 day window."""
        vector = embedder.embed(["vpn drops at home"]).vectors[0]
        hits = seeded.search_requester_history(
            vector, requester_id="req_alice", since=NOW - timedelta(days=7)
        )
        assert "T-ALICE-ANCIENT" not in {h.payload["ticket_id"] for h in hits}


class TestVolumeCounts:
    def test_counts_only_the_requested_window(self, seeded):
        recent = seeded.count_category("network_connectivity", since=NOW - timedelta(hours=1))
        assert recent == 2

    def test_counts_exclude_other_categories(self, seeded):
        assert seeded.count_category("password_account", since=NOW - timedelta(days=365)) == 0


class TestPrepare:
    def test_builds_a_full_decision_context_with_one_embedding_call(
        self, seeded, embedder, extracted
    ):
        before = embedder.calls
        service = QdrantRetrieval(seeded, embedder, policy=DEFAULT_POLICY)
        result = service.prepare("TCK-NEW", extracted, NOW)

        assert embedder.calls == before + 1, "one ticket must cost one embedding call"
        ctx = result.context
        assert ctx.ticket_id == "TCK-NEW"
        assert ctx.kb_matches
        assert ctx.volume is not None
        assert ctx.now == NOW
        assert result.vector

    def test_volume_baseline_excludes_the_current_window(self, seeded, embedder, extracted):
        """Otherwise a spike raises its own baseline and hides itself."""
        service = QdrantRetrieval(seeded, embedder)
        volume = service._volume(IssueCategory.NETWORK_CONNECTIVITY, NOW)
        assert volume.recent_count == 2
        # T-OLD sits 26 hours back, outside the 24 hour baseline span.
        assert volume.baseline_count == 0.0

    def test_indexing_makes_a_ticket_findable(self, seeded, embedder, extracted):
        service = QdrantRetrieval(seeded, embedder)
        fresh = extracted.model_copy(update={"created_at": NOW - timedelta(minutes=5)})
        result = service.prepare("TCK-INDEXED", fresh, NOW)
        service.index("TCK-INDEXED", fresh, result.vector)

        later = service.prepare("TCK-LATER", fresh, NOW)
        assert "TCK-INDEXED" in {t.ticket_id for t in later.context.similar_recent}


class TestQueryText:
    def test_includes_category_system_summary_and_keywords(self, extracted):
        text = query_text(extracted)
        assert "network connectivity" in text
        assert "VPN" in text
        assert "disconnects" in text
        assert "intermittent" in text

    def test_survives_missing_optional_fields(self, extracted):
        bare = extracted.model_copy(update={"affected_system": None, "symptom_keywords": []})
        assert query_text(bare).strip()


class TestLiveContextBuilder:
    """The adapter that lets process_ticket use live retrieval."""

    def test_acts_as_the_context_callback_and_records_cost(self, seeded, embedder, extracted):
        builder = LiveContextBuilder(QdrantRetrieval(seeded, embedder), "TCK-LIVE", NOW)
        context = builder(extracted)

        assert context.ticket_id == "TCK-LIVE"
        assert context.now == NOW
        assert builder.ready_to_index is True

    def test_nothing_to_index_when_retrieval_never_ran(self, seeded, embedder, extracted):
        """The fallback path skips retrieval, so there is no vector to reuse."""
        builder = LiveContextBuilder(QdrantRetrieval(seeded, embedder), "TCK-FELL-BACK", NOW)
        assert builder.ready_to_index is False
        assert builder.index(extracted) is False

    def test_indexing_reuses_the_vector_without_embedding_again(self, seeded, embedder, extracted):
        service = QdrantRetrieval(seeded, embedder)
        builder = LiveContextBuilder(service, "TCK-REUSE", NOW)
        fresh = extracted.model_copy(update={"created_at": NOW - timedelta(minutes=2)})
        builder(fresh)

        before = embedder.calls
        assert builder.index(fresh) is True
        assert embedder.calls == before, "indexing must not pay for a second embedding"

        later = service.prepare("TCK-AFTER", fresh, NOW)
        assert "TCK-REUSE" in {t.ticket_id for t in later.context.similar_recent}
