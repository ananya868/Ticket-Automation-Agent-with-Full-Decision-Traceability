"""Embed the knowledge base and fix templates into Qdrant.

    python scripts/seed_qdrant.py            # create collections if missing, upsert
    python scripts/seed_qdrant.py --recreate # drop and rebuild from scratch

Idempotent: every article and template has a stable point ID derived from its
business key, so re-running updates in place rather than duplicating.

Costs a fraction of a cent. Embedding is billed per token, and the whole
knowledge base is a few thousand tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ticket_agent.config import get_settings  # noqa: E402
from ticket_agent.retrieval.embeddings import OpenAIEmbedder  # noqa: E402
from ticket_agent.retrieval.store import (  # noqa: E402
    KB_COLLECTION,
    TEMPLATE_COLLECTION,
    QdrantStore,
)

KB_PATH = ROOT / "data" / "knowledge_base" / "kb_articles.json"
TEMPLATES_PATH = ROOT / "data" / "knowledge_base" / "fix_templates.json"


def article_text(article: dict) -> str:
    """Title, body and tags. Titles alone are too short to match reliably."""
    return f"{article['title']}. {article['body']} {' '.join(article.get('tags', []))}"


def template_text(template: dict) -> str:
    """Both languages in one vector, so a German ticket matches an English template."""
    return f"{template['match_text']} {template.get('match_text_de', '')}".strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recreate", action="store_true", help="drop collections first")
    args = parser.parse_args()

    settings = get_settings()
    embedder = OpenAIEmbedder()
    store = QdrantStore(dimensions=embedder.dimensions)
    store.ensure_collections(recreate=args.recreate)

    articles = json.loads(KB_PATH.read_text(encoding="utf-8"))["articles"]
    templates = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["templates"]

    # One request per collection rather than one per row: same token cost,
    # one round trip, one hit against the request rate limit.
    article_vectors = embedder.embed([article_text(a) for a in articles]).vectors
    store.upsert(
        KB_COLLECTION,
        [(a["article_id"], vector, a) for a, vector in zip(articles, article_vectors, strict=True)],
    )

    template_vectors = embedder.embed([template_text(t) for t in templates]).vectors
    store.upsert(
        TEMPLATE_COLLECTION,
        [
            (t["template_id"], vector, t)
            for t, vector in zip(templates, template_vectors, strict=True)
        ],
    )

    print(f"model         {embedder.model} ({embedder.dimensions} dimensions)")
    print(f"qdrant        {settings.qdrant_url}")
    print(f"kb articles   {len(articles)} upserted into {store.name(KB_COLLECTION)}")
    print(f"templates     {len(templates)} upserted into {store.name(TEMPLATE_COLLECTION)}")
    print(f"embedding cost ${embedder.total_cost_usd:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
