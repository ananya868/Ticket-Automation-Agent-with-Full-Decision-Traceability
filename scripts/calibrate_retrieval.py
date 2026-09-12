"""Measure real retrieval quality and pick thresholds from the measurement.

    python scripts/seed_qdrant.py      # first, so the collections exist
    python scripts/calibrate_retrieval.py

Two things happen here.

First, search quality is measured: does the right article come back, and does
it come back first. That is the retrieval evaluation, independent of the
golden ticket set.

Second, thresholds are chosen from the score distributions. The policy's
original numbers were written before any embedding existed, on the assumption
that similarity behaves like a probability. It does not: cosine similarity
between a short ticket and a full article sits far lower than intuition
suggests, so the original 0.85 deflection threshold would have meant
deflection never fired at all.

Queries here are deliberately not golden-set tickets. Thresholds tuned on the
evaluation data would make the evaluation meaningless.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ticket_agent.retrieval.embeddings import OpenAIEmbedder  # noqa: E402
from ticket_agent.retrieval.store import QdrantStore  # noqa: E402

CALIBRATION = ROOT / "data" / "knowledge_base" / "retrieval_calibration.json"


def summarise(name: str, scores: list[float]) -> None:
    if not scores:
        print(f"  {name:<28} (none)")
        return
    print(
        f"  {name:<28} n={len(scores):<3} min={min(scores):.3f} "
        f"median={statistics.median(scores):.3f} max={max(scores):.3f}"
    )


def best_threshold(positives: list[float], negatives: list[float]) -> tuple[float, float]:
    """Threshold maximising F1, scanned over every observed score."""
    best, best_f1 = 0.0, -1.0
    for candidate in sorted({round(s, 3) for s in positives + negatives}):
        tp = sum(1 for s in positives if s >= candidate)
        fp = sum(1 for s in negatives if s >= candidate)
        fn = len(positives) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best, best_f1 = candidate, f1
    return best, best_f1


def report_threshold(name: str, positives: list[float], negatives: list[float]) -> None:
    """Print the F1-optimal threshold and the safer midpoint of the gap.

    The F1-optimal value sits exactly on the highest negative, so one slightly
    better negative would start firing. The midpoint of the gap keeps a margin
    on both sides, and that is the value adopted into the policy.
    """
    if not positives:
        return
    threshold, f1 = best_threshold(positives, negatives)
    print(f"\n{name}: F1-optimal threshold {threshold:.3f} (F1 {f1:.2f})")
    if negatives:
        lowest, highest = min(positives), max(negatives)
        gap = lowest - highest
        print(f"  lowest correct {lowest:.3f} vs highest wrong {highest:.3f}, gap {gap:+.3f}")
        if gap > 0:
            print(f"  midpoint of the gap {(lowest + highest) / 2:.3f}  <- adopt this")
        else:
            # No threshold separates these. Saying "adopt the midpoint" here
            # would invent a safe-looking number for an unsafe situation.
            tp = sum(1 for s in positives if s >= threshold)
            fp = sum(1 for s in negatives if s >= threshold)
            fn = len(positives) - tp
            print("  DISTRIBUTIONS OVERLAP: no threshold separates these cases.")
            print(
                f"  at {threshold:.3f}: {tp} caught, {fn} missed, {fp} false "
                f"({tp}/{tp + fp} precision). A second signal is needed, not a "
                f"better threshold."
            )


def main() -> int:
    data = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    queries = data["queries"]
    template_queries = data["template_queries"]
    template_negatives = data["template_negative_queries"]

    embedder = OpenAIEmbedder()
    store = QdrantStore(dimensions=embedder.dimensions)

    print("=" * 78)
    print("KNOWLEDGE BASE SEARCH")
    print("=" * 78)

    vectors = embedder.embed([q["text"] for q in queries]).vectors
    hit_at_1 = hit_at_3 = 0
    answerable = [q for q in queries if q["expected_article_id"]]
    correct_scores: list[float] = []
    wrong_top_scores: list[float] = []
    unanswerable_top_scores: list[float] = []

    for query, vector in zip(queries, vectors, strict=True):
        hits = store.search_kb(vector, limit=3)
        top = hits[0] if hits else None
        top_id = top.payload.get("article_id") if top else None
        top_score = top.score if top else 0.0
        expected = query["expected_article_id"]
        ranked = [h.payload.get("article_id") for h in hits]

        if expected is None:
            unanswerable_top_scores.append(top_score)
            mark = "none expected"
        else:
            if top_id == expected:
                hit_at_1 += 1
                correct_scores.append(top_score)
                mark = "hit@1"
            else:
                wrong_top_scores.append(top_score)
                mark = f"hit@{ranked.index(expected) + 1}" if expected in ranked else "MISS"
            if expected in ranked:
                hit_at_3 += 1
        print(f"{mark:<14} {top_score:.3f}  {str(top_id):<8} <- {query['text'][:58]}")

    print(f"\nrecall@1 {hit_at_1}/{len(answerable)}   recall@3 {hit_at_3}/{len(answerable)}")
    print("\nscore distributions")
    summarise("correct article, top hit", correct_scores)
    summarise("answerable but not top", wrong_top_scores)
    summarise("nothing relevant exists", unanswerable_top_scores)
    report_threshold("deflection", correct_scores, unanswerable_top_scores)

    print("\n" + "=" * 78)
    print("TEMPLATE MATCHING")
    print("=" * 78)

    t_vectors = embedder.embed([q["text"] for q in template_queries]).vectors
    template_correct = 0
    template_scores: list[float] = []
    for query, vector in zip(template_queries, t_vectors, strict=True):
        hits = store.search_templates(vector, category=query["category"], limit=1)
        top = hits[0] if hits else None
        top_id = top.payload.get("template_id") if top else None
        score = top.score if top else 0.0
        template_scores.append(score)
        ok = top_id == query["expected_template_id"]
        template_correct += ok
        print(
            f"{'ok' if ok else 'WRONG':<16} {score:.3f}  {str(top_id):<16} <- {query['text'][:50]}"
        )

    print(f"\ntemplate top-1 correct {template_correct}/{len(template_queries)}\n")

    # Password-category tickets that no template should answer. Auto-resolve
    # closes a ticket with no human in the loop, so a false match here means a
    # wrong reply sent to a real person, and in the compromise case a security
    # incident quietly closed.
    negative_vectors = embedder.embed([q["text"] for q in template_negatives]).vectors
    negative_scores: list[float] = []
    for query, vector in zip(template_negatives, negative_vectors, strict=True):
        hits = store.search_templates(vector, category=query["category"], limit=1)
        score = hits[0].score if hits else 0.0
        negative_scores.append(score)
        print(f"{'must not match':<16} {score:.3f}  {'':<16} <- {query['text'][:50]}")

    print()
    summarise("template, should match", template_scores)
    summarise("template, must not match", negative_scores)
    report_threshold("auto-resolve", template_scores, negative_scores)

    print("\n" + "=" * 78)
    print("TICKET TO TICKET SIMILARITY (duplicate detection and incident grouping)")
    print("=" * 78)

    # A different distribution from ticket-to-article: two tickets about the
    # same fault are written alike, so scores run higher and a threshold
    # borrowed from the knowledge base would flag unrelated tickets as
    # duplicates. The negatives are deliberately hard, mostly the same system
    # or application with a different fault, because that is the mistake that
    # would merge two real problems into one.
    pairs = data["ticket_pairs"]
    texts = [t for pair in pairs for t in (pair["a"], pair["b"])]
    pair_vectors = embedder.embed(texts).vectors

    same_scores: list[float] = []
    different_scores: list[float] = []
    for index, pair in enumerate(pairs):
        left, right = pair_vectors[2 * index], pair_vectors[2 * index + 1]
        # OpenAI embeddings are unit length, so the dot product is the cosine.
        score = max(0.0, min(1.0, sum(x * y for x, y in zip(left, right, strict=True))))
        (same_scores if pair["same_issue"] else different_scores).append(score)
        label = "same" if pair["same_issue"] else "different"
        print(f"{label:<10} {score:.3f}  {pair['a'][:34]:<34} | {pair['b'][:34]}")

    print()
    summarise("same issue", same_scores)
    summarise("different issue", different_scores)
    report_threshold("duplicate and incident", same_scores, different_scores)

    print("\n" + "=" * 78)
    print("SEMANTIC CACHE (when may one ticket reuse another's extraction)")
    print("=" * 78)

    # The strictest threshold in the system. A cache hit replaces the model's
    # reading of a ticket, so a false hit is not a slower answer, it is a wrong
    # one: the wrong system, the wrong fix, or the wrong floor of the building.
    cache_pairs = data["cache_pairs"]
    cache_texts = [t for pair in cache_pairs for t in (pair["a"], pair["b"])]
    cache_vectors = embedder.embed(cache_texts).vectors

    same_ticket: list[float] = []
    different_ticket: list[float] = []
    for index, pair in enumerate(cache_pairs):
        left, right = cache_vectors[2 * index], cache_vectors[2 * index + 1]
        score = max(0.0, min(1.0, sum(x * y for x, y in zip(left, right, strict=True))))
        (same_ticket if pair["same_ticket"] else different_ticket).append(score)
        label = "same" if pair["same_ticket"] else "different"
        print(f"{label:<10} {score:.3f}  {pair['a'][:32]:<32} | {pair['b'][:32]}")

    print()
    summarise("same ticket, may reuse", same_ticket)
    summarise("different, must not reuse", different_ticket)
    report_threshold("cache", same_ticket, different_ticket)

    print(f"\nembedding cost for this calibration ${embedder.total_cost_usd:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
