"""Turns an extracted ticket into the evidence the decision layer needs.

One embedding call per ticket, reused for all five lookups and for indexing
the ticket afterwards. Embedding once and querying many times is the whole
reason this sits in a service rather than inside each factor.

What this deliberately does not do is decide anything. It returns scores and
rows; the thresholds that turn a score into an action stay in the decision
policy, where they are versioned, tested and visible in an audit record.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from ticket_agent.decision.context import (
    DecisionContext,
    KBMatch,
    SimilarTicket,
    TemplatedFix,
    VolumeStats,
)
from ticket_agent.decision.policy import DEFAULT_POLICY, DecisionPolicy
from ticket_agent.domain.enums import IssueCategory
from ticket_agent.domain.ticket import ExtractedTicket
from ticket_agent.retrieval.embeddings import Embedder
from ticket_agent.retrieval.store import QdrantStore

#: How far back the rolling baseline for volume spikes looks, and the window
#: it is averaged over. A day of history compared against the last hour.
BASELINE_SPAN = timedelta(hours=24)


@dataclass(frozen=True)
class RetrievalResult:
    context: DecisionContext
    #: Kept so the ticket can be indexed without embedding it twice.
    vector: list[float]
    cost_usd: float
    latency_ms: float


def query_text(extracted: ExtractedTicket) -> str:
    """What gets embedded for a ticket.

    The agent-written summary carries the meaning, the category and system
    anchor it, and the keywords carry the German or English surface terms the
    summary may have paraphrased away.
    """
    parts = [
        extracted.category.value.replace("_", " "),
        extracted.affected_system or "",
        extracted.summary,
        " ".join(extracted.symptom_keywords),
    ]
    return " ".join(p for p in parts if p).strip()


class QdrantRetrieval:
    def __init__(
        self,
        store: QdrantStore,
        embedder: Embedder,
        *,
        policy: DecisionPolicy = DEFAULT_POLICY,
        kb_limit: int = 3,
        similar_limit: int = 20,
        history_limit: int = 10,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._policy = policy
        self._kb_limit = kb_limit
        self._similar_limit = similar_limit
        self._history_limit = history_limit

    def prepare(self, ticket_id: str, extracted: ExtractedTicket, now: datetime) -> RetrievalResult:
        """Gather every piece of evidence for one ticket.

        Raises whatever the vector store or embedder raises. The caller turns
        that into a degraded decision, so an outage costs evidence rather than
        the ticket.
        """
        embedding = self._embedder.embed([query_text(extracted)])
        vector = embedding.vectors[0]

        kb_hits = self._store.search_kb(vector, limit=self._kb_limit)
        template_hits = self._store.search_templates(
            vector, category=extracted.category.value, limit=1
        )
        similar_hits = self._store.search_recent_tickets(
            vector,
            since=now - self._policy.incident_window,
            exclude_ticket_id=ticket_id,
            limit=self._similar_limit,
        )
        history_hits = self._store.search_requester_history(
            vector,
            requester_id=extracted.requester_id,
            since=now - self._policy.duplicate_window,
            exclude_ticket_id=ticket_id,
            limit=self._history_limit,
        )
        volume = self._volume(extracted.category, now)

        context = DecisionContext(
            ticket_id=ticket_id,
            extracted=extracted,
            kb_matches=[
                KBMatch(
                    article_id=h.payload.get("article_id", "unknown"),
                    title=h.payload.get("title", ""),
                    score=h.score,
                    excerpt=h.payload.get("body", "")[:500],
                )
                for h in kb_hits
            ],
            templated_fix=(
                TemplatedFix(
                    template_id=template_hits[0].payload.get("template_id", "unknown"),
                    category=extracted.category,
                    score=template_hits[0].score,
                    body=template_hits[0].payload.get("reply_en", "")[:2000],
                )
                if template_hits
                else None
            ),
            similar_recent=[self._to_similar(h) for h in similar_hits],
            requester_history=[self._to_similar(h) for h in history_hits],
            volume=volume,
            now=now,
        )
        return RetrievalResult(
            context=context,
            vector=vector,
            cost_usd=embedding.cost_usd,
            latency_ms=embedding.latency_ms,
        )

    def index(self, ticket_id: str, extracted: ExtractedTicket, vector: list[float]) -> None:
        """Add a processed ticket to the agent's memory of the queue."""
        self._store.index_ticket(
            ticket_id,
            vector,
            requester_id=extracted.requester_id,
            category=extracted.category.value,
            created_at=extracted.created_at,
            summary=extracted.summary,
            keywords=extracted.symptom_keywords,
        )

    def _volume(self, category: IssueCategory, now: datetime) -> VolumeStats:
        """Tickets in the last window against the average of the day before.

        The baseline excludes the current window on purpose. Including it would
        let a spike raise its own baseline and hide itself.
        """
        window = self._policy.incident_window
        recent = self._store.count_category(category.value, since=now - window)
        baseline_start = now - window - BASELINE_SPAN
        baseline_total = self._store.count_category(
            category.value, since=baseline_start, until=now - window
        )
        windows = BASELINE_SPAN / window
        return VolumeStats(
            category=category,
            recent_count=recent,
            baseline_count=baseline_total / windows if windows else 0.0,
        )

    @staticmethod
    def _to_similar(hit) -> SimilarTicket:
        payload = hit.payload
        return SimilarTicket(
            ticket_id=payload.get("ticket_id", "unknown"),
            requester_id=payload.get("requester_id", "unknown"),
            category=IssueCategory(payload.get("category", IssueCategory.OTHER.value)),
            created_at=datetime.fromisoformat(payload["created_at"]),
            score=hit.score,
            summary=payload.get("summary", "")[:400],
        )


class LiveContextBuilder:
    """Adapts retrieval to the callback `process_ticket` expects.

    `process_ticket` asks for a callable that turns an extracted ticket into a
    decision context. Retrieval needs more than that: it also produces the
    vector, which is worth keeping so the ticket can be indexed afterwards
    without paying to embed it a second time.

    Indexing happens after the decision is recorded, never before. A ticket
    that failed to process should not become evidence for the next one, and a
    ticket indexed before its own lookups would find itself.
    """

    def __init__(self, retrieval: QdrantRetrieval, ticket_id: str, now: datetime) -> None:
        self._retrieval = retrieval
        self._ticket_id = ticket_id
        self._now = now
        self._vector: list[float] | None = None
        #: Embedding cost for this ticket, to add to its model cost.
        self.cost_usd = 0.0
        self.latency_ms = 0.0

    def __call__(self, extracted: ExtractedTicket) -> DecisionContext:
        result = self._retrieval.prepare(self._ticket_id, extracted, self._now)
        self._vector = result.vector
        self.cost_usd += result.cost_usd
        self.latency_ms += result.latency_ms
        return result.context

    @property
    def ready_to_index(self) -> bool:
        return self._vector is not None

    def index(self, extracted: ExtractedTicket) -> bool:
        """Remember this ticket. Returns False when there is nothing to index.

        Nothing to index means retrieval never ran, which happens when
        extraction failed and the ticket took the fallback path.
        """
        if self._vector is None:
            return False
        self._retrieval.index(self._ticket_id, extracted, self._vector)
        return True
