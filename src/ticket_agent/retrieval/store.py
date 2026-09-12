"""Qdrant collections and queries.

Three collections, because they answer three different questions:

* `kb_articles`   what has been written about this problem
* `fix_templates` is there a standard fix the agent may apply
* `tickets`       has this been seen before, by this person or by others

The ticket collection is what makes duplicate detection and incident spotting
possible, and it is also the reason processed tickets are indexed after a
decision: the agent's memory of the queue is built from its own work.

Scores are clamped to [0, 1]. Cosine similarity is defined on [-1, 1], and the
decision layer's thresholds are probabilities, so a negative similarity is
floored rather than allowed to become a nonsensical confidence.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from qdrant_client import QdrantClient, models

from ticket_agent.config import get_settings

KB_COLLECTION = "kb_articles"
TEMPLATE_COLLECTION = "fix_templates"
TICKET_COLLECTION = "tickets"

#: Qdrant accepts only UUIDs or unsigned integers as point IDs, so business
#: keys are hashed into a stable UUID. The same article always lands on the
#: same point, which makes re-seeding idempotent.
_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def point_id(value: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, value))


def clamp(score: float) -> float:
    return max(0.0, min(1.0, score))


@dataclass(frozen=True)
class Hit:
    """One search result, already in the shape the decision layer wants."""

    score: float
    payload: dict


class QdrantStore:
    def __init__(
        self,
        client: QdrantClient | None = None,
        *,
        prefix: str = "",
        dimensions: int | None = None,
    ) -> None:
        settings = get_settings()
        self._client = client or QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=10
        )
        self._prefix = prefix
        self._dimensions = dimensions or settings.embedding_dim

    @property
    def client(self) -> QdrantClient:
        return self._client

    def name(self, collection: str) -> str:
        return f"{self._prefix}{collection}"

    def ensure_collections(self, *, recreate: bool = False) -> None:
        for collection in (KB_COLLECTION, TEMPLATE_COLLECTION, TICKET_COLLECTION):
            full = self.name(collection)
            if recreate and self._client.collection_exists(full):
                self._client.delete_collection(full)
            if not self._client.collection_exists(full):
                self._client.create_collection(
                    full,
                    vectors_config=models.VectorParams(
                        size=self._dimensions, distance=models.Distance.COSINE
                    ),
                )

    def drop_collections(self) -> None:
        for collection in (KB_COLLECTION, TEMPLATE_COLLECTION, TICKET_COLLECTION):
            full = self.name(collection)
            if self._client.collection_exists(full):
                self._client.delete_collection(full)

    # --- writing ---

    def upsert(self, collection: str, points: list[tuple[str, list[float], dict]]) -> None:
        if not points:
            return
        self._client.upsert(
            self.name(collection),
            points=[
                models.PointStruct(id=point_id(key), vector=vector, payload=payload)
                for key, vector, payload in points
            ],
        )

    def index_ticket(
        self,
        ticket_id: str,
        vector: list[float],
        *,
        requester_id: str,
        category: str,
        created_at: datetime,
        summary: str,
        keywords: list[str],
    ) -> None:
        """Remember a processed ticket so later tickets can be compared to it."""
        self.upsert(
            TICKET_COLLECTION,
            [
                (
                    ticket_id,
                    vector,
                    {
                        "ticket_id": ticket_id,
                        "requester_id": requester_id,
                        "category": category,
                        # Stored as epoch seconds as well, because Qdrant range
                        # filters need a number, and every history query is a
                        # range over time.
                        "created_ts": created_at.timestamp(),
                        "created_at": created_at.isoformat(),
                        "summary": summary,
                        "keywords": keywords,
                    },
                )
            ],
        )

    # --- reading ---

    def _query(
        self,
        collection: str,
        vector: list[float],
        *,
        limit: int,
        query_filter: models.Filter | None = None,
    ) -> list[Hit]:
        response = self._client.query_points(
            self.name(collection),
            query=vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return [Hit(score=clamp(p.score), payload=p.payload or {}) for p in response.points]

    def search_kb(self, vector: list[float], *, limit: int = 3) -> list[Hit]:
        return self._query(KB_COLLECTION, vector, limit=limit)

    def search_templates(self, vector: list[float], *, category: str, limit: int = 1) -> list[Hit]:
        """Templates are matched within a category. A password template must
        never be offered for a hardware fault, however close the wording."""
        return self._query(
            TEMPLATE_COLLECTION,
            vector,
            limit=limit,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(key="category", match=models.MatchValue(value=category))
                ]
            ),
        )

    def search_recent_tickets(
        self,
        vector: list[float],
        *,
        since: datetime,
        exclude_ticket_id: str | None = None,
        limit: int = 20,
    ) -> list[Hit]:
        return self._query(
            TICKET_COLLECTION,
            vector,
            limit=limit,
            query_filter=self._ticket_filter(since=since, exclude_ticket_id=exclude_ticket_id),
        )

    def search_requester_history(
        self,
        vector: list[float],
        *,
        requester_id: str,
        since: datetime,
        exclude_ticket_id: str | None = None,
        limit: int = 10,
    ) -> list[Hit]:
        return self._query(
            TICKET_COLLECTION,
            vector,
            limit=limit,
            query_filter=self._ticket_filter(
                since=since, exclude_ticket_id=exclude_ticket_id, requester_id=requester_id
            ),
        )

    def count_category(
        self, category: str, *, since: datetime, until: datetime | None = None
    ) -> int:
        result = self._client.count(
            self.name(TICKET_COLLECTION),
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(key="category", match=models.MatchValue(value=category)),
                    models.FieldCondition(
                        key="created_ts",
                        range=models.Range(
                            gte=since.timestamp(),
                            lt=until.timestamp() if until else None,
                        ),
                    ),
                ]
            ),
            exact=True,
        )
        return result.count

    @staticmethod
    def _ticket_filter(
        *,
        since: datetime,
        exclude_ticket_id: str | None = None,
        requester_id: str | None = None,
    ) -> models.Filter:
        must: list[models.FieldCondition] = [
            models.FieldCondition(key="created_ts", range=models.Range(gte=since.timestamp()))
        ]
        if requester_id is not None:
            must.append(
                models.FieldCondition(
                    key="requester_id", match=models.MatchValue(value=requester_id)
                )
            )
        must_not = []
        if exclude_ticket_id is not None:
            # Retrieval can return the ticket under evaluation once it has been
            # indexed. A ticket is never its own duplicate.
            must_not.append(
                models.FieldCondition(
                    key="ticket_id", match=models.MatchValue(value=exclude_ticket_id)
                )
            )
        return models.Filter(must=must, must_not=must_not or None)
