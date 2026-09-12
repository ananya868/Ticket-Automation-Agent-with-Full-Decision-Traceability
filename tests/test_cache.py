"""Semantic cache tests.

The guard tests are driven by the same calibration pairs the threshold came
from, so the file that justifies the design also proves it keeps working. They
need no embeddings and no network.

The rest run against the real Redis Stack with a deterministic fake embedder,
because what is worth testing here is the index, the threshold, the guard and
the failure behaviour, not a model's output.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import pytest

from tests.conftest import require_service
from tests.faults import Reply, ScriptedLLM
from tests.test_retrieval import DIM, FakeEmbedder
from ticket_agent.cache.semantic import (
    SemanticCache,
    numbers_in,
    specifics_match,
    systems_in,
)
from ticket_agent.config import PROJECT_ROOT, get_settings
from ticket_agent.domain.enums import (
    IssueCategory,
    Language,
    ModelTier,
    SourceChannel,
    Urgency,
)
from ticket_agent.domain.ticket import RawTicket
from ticket_agent.pipeline.extraction import TicketExtraction, extract

CALIBRATION = PROJECT_ROOT / "data" / "knowledge_base" / "retrieval_calibration.json"
CREATED = datetime(2026, 9, 12, 9, 0, tzinfo=UTC)


def cache_pairs():
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))["cache_pairs"]


def extraction(**overrides) -> TicketExtraction:
    base = {
        "category": IssueCategory.PASSWORD_ACCOUNT,
        "affected_system": "Windows",
        "urgency": Urgency.NORMAL,
        "summary": "Requester forgot their Windows password.",
        "first_occurrence_iso": None,
        "error_code": None,
        "symptom_keywords": ["password", "forgot"],
        "language": Language.EN,
        "ambiguous": False,
    }
    base.update(overrides)
    return TicketExtraction(**base)


def ticket(body: str, **overrides) -> RawTicket:
    base = {
        "ticket_id": f"TCK-{uuid.uuid4().hex[:6]}",
        "body": body,
        "requester_identity": "anna.mueller@corp.de",
        "source_channel": SourceChannel.EMAIL,
        "created_at": CREATED,
    }
    base.update(overrides)
    return RawTicket(**base)


class TestSpecificsGuard:
    """No network, no embeddings: the deterministic half of a cache hit."""

    def test_rejects_the_pair_that_similarity_could_not(self):
        """Floor 2 and floor 3 scored 0.954, higher than most real paraphrases."""
        assert not specifics_match(
            "The printer on floor 2 is jammed", "The printer on floor 3 is jammed"
        )

    def test_rejects_a_different_system_with_identical_phrasing(self):
        assert not specifics_match("I forgot my Windows password", "I forgot my SAP password")
        assert not specifics_match("My VPN is not working", "My Wi-Fi is not working")

    def test_rejects_a_different_resource(self):
        assert not specifics_match(
            "I need access to the finance shared drive",
            "I need access to the HR shared drive",
        )

    def test_allows_genuine_paraphrases(self):
        assert specifics_match("I forgot my password", "I have forgotten my password")
        assert specifics_match("Passwort vergessen", "Ich habe mein Passwort vergessen")
        assert specifics_match("My VPN is not working", "VPN is not working for me")

    @pytest.mark.parametrize(
        "pair", [p for p in cache_pairs() if p["same_ticket"]], ids=lambda p: p["a"][:24]
    )
    def test_every_calibrated_paraphrase_passes_the_guard(self, pair):
        assert specifics_match(pair["a"], pair["b"]), pair.get("why", "")

    @pytest.mark.parametrize(
        "pair",
        # Only the pairs the guard is meant to catch. The rest are rejected by
        # the similarity threshold instead, which the calibration records.
        [
            p
            for p in cache_pairs()
            if not p["same_ticket"]
            and (
                numbers_in(p["a"]) != numbers_in(p["b"]) or systems_in(p["a"]) != systems_in(p["b"])
            )
        ],
        ids=lambda p: p["a"][:24],
    )
    def test_dangerous_pairs_are_rejected_by_the_guard(self, pair):
        assert not specifics_match(pair["a"], pair["b"]), pair.get("why", "")

    def test_tokenizer_handles_german_and_punctuation(self):
        assert systems_in("Der Drucker im 3. Stock!") == {"drucker"}
        assert numbers_in("Der Drucker im 3. Stock!") == {"3"}


@pytest.fixture(scope="module")
def redis_client():
    import redis

    settings = get_settings()
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:  # pragma: no cover
        require_service("Redis", exc)
    modules = {m.get("name", "").lower() for m in client.module_list()}
    if "search" not in modules:
        require_service(
            "RediSearch (the semantic cache needs Redis Stack, not plain Redis)",
            RuntimeError(f"modules present: {sorted(modules)}"),
        )
    return client


@pytest.fixture
def cache(redis_client):
    """A cache in its own namespace, cleaned up afterwards."""
    namespace = f"test{uuid.uuid4().hex[:8]}"
    instance = SemanticCache(
        redis_client, FakeEmbedder(DIM), namespace=namespace, threshold=0.80, ttl_seconds=60
    )
    assert instance.ensure_index(), "could not create the vector index"
    yield instance
    for key in redis_client.scan_iter(match="exc:*"):
        redis_client.delete(key)


pytestmark_integration = pytest.mark.integration


@pytest.mark.integration
class TestCacheBehaviour:
    def test_miss_on_an_empty_cache(self, cache):
        assert cache.get("I forgot my password") is None
        assert cache.misses == 1

    def test_stores_and_returns_an_identical_ticket(self, cache):
        cache.put("I forgot my password", extraction())
        hit = cache.get("I forgot my password")
        assert hit is not None
        assert cache.parse_hit(hit, TicketExtraction).affected_system == "Windows"
        assert hit.similarity >= 0.99

    def test_guard_blocks_a_close_but_different_ticket(self, cache):
        """The failure this cache design exists to prevent."""
        cache.put("The printer on floor 2 is jammed", extraction(affected_system="printer"))
        assert cache.get("The printer on floor 3 is jammed") is None
        assert cache.guard_rejections == 1

    def test_unrelated_text_does_not_hit(self, cache):
        cache.put("I forgot my password", extraction())
        assert cache.get("The coffee machine is broken again") is None

    def test_refuses_to_store_a_resolved_relative_time(self, cache):
        """ "Since yesterday" is only true for the ticket it came from."""
        stored = cache.put(
            "VPN drops since yesterday", extraction(first_occurrence_iso="2026-09-11T09:00:00Z")
        )
        assert stored is False
        assert cache.get("VPN drops since yesterday") is None

    def test_namespaces_do_not_share_entries(self, redis_client, cache):
        cache.put("I forgot my password", extraction())
        other = SemanticCache(
            redis_client, FakeEmbedder(DIM), namespace="different-prompt", threshold=0.80
        )
        assert other.get("I forgot my password") is None

    def test_entries_carry_a_ttl(self, redis_client, cache):
        cache.put("I forgot my password", extraction())
        key = next(redis_client.scan_iter(match="exc:*"))
        assert 0 < redis_client.ttl(key) <= 60

    def test_a_broken_redis_is_a_miss_not_a_failure(self):
        import redis

        broken = SemanticCache(
            redis.Redis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=1),
            FakeEmbedder(DIM),
            namespace="broken",
        )
        assert broken.get("anything") is None
        assert broken.put("anything", extraction()) is False
        assert broken.errors >= 2

    def test_payload_from_an_older_schema_is_discarded(self, cache):
        cache.put("I forgot my password", extraction())
        hit = cache.get("I forgot my password")

        class Stricter(TicketExtraction):
            required_new_field: str

        assert cache.parse_hit(hit, Stricter) is None
        assert cache.errors >= 1


@pytest.mark.integration
class TestExtractionUsesTheCache:
    """Uses identical text on purpose.

    The fake embedder is lexical, so it scores real paraphrases around 0.67,
    well under the calibrated 0.80. That paraphrases do hit is established by
    the calibration measurement and the guard tests; what these check is the
    wiring, which identical text exercises deterministically.
    """

    def test_second_identical_ticket_makes_no_model_call(self, cache):
        llm = ScriptedLLM({get_settings().model_cheap: [Reply(extraction())]})
        first = extract(ticket("I forgot my password"), llm, cache=cache)
        assert first.from_cache is False
        assert llm.calls_to(get_settings().model_cheap) == 1

        second = extract(ticket("I forgot my password"), llm, cache=cache)
        assert second.from_cache is True
        assert second.model_tier is ModelTier.CACHED
        assert second.cost_usd == 0.0
        assert second.attempts == 0
        # The scripted model had exactly one reply queued. A second call would
        # have raised, so this proves no model call was made.
        assert llm.calls_to(get_settings().model_cheap) == 1

    def test_cached_reading_still_produces_a_complete_ticket(self, cache):
        llm = ScriptedLLM({get_settings().model_cheap: [Reply(extraction())]})
        extract(ticket("I forgot my password"), llm, cache=cache)
        second = extract(ticket("I forgot my password"), llm, cache=cache)

        assert second.extracted.category is IssueCategory.PASSWORD_ACCOUNT
        assert second.extracted.requester_id.startswith("req_")
        # Facts the system knows come from this ticket, not the cached one.
        assert second.extracted.created_at == CREATED

    def test_baseline_mode_never_uses_the_cache(self, cache):
        """The baseline prices an unoptimised pipeline, so caching would flatter it."""
        llm = ScriptedLLM({get_settings().model_premium: [Reply(extraction())] * 2})
        body = "I forgot my password"
        extract(ticket(body), llm, force_baseline=True, cache=cache)
        second = extract(ticket(body), llm, force_baseline=True, cache=cache)
        assert second.from_cache is False
        assert llm.calls_to(get_settings().model_premium) == 2
