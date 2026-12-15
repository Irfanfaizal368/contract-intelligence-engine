"""Retrieval benchmark on the CUAD test split (102 real commercial contracts).

For every clause question that has a gold answer, a retrieved chunk is a hit if it
overlaps a gold span. Reports Recall@k and MRR@10 for BM25, dense, hybrid (RRF)
and hybrid + cross-encoder rerank, plus latency and how well the top rerank score
separates questions whose clause exists from those where it is absent.

Usage: python -m eval.retrieval_eval [--limit N]
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cie.config import Settings
from cie.service import Engine
from cie.store import Store

from .cuad import build_questions, load_contracts, overlaps

MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
KS = [1, 3, 5, 10]
OUT = Path(__file__).resolve().parent / "results"


def auroc(pos: list[float], neg: list[float]) -> float:
    """Probability a present clause outranks an absent one, with half credit for ties."""
    if not pos or not neg or not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError("AUROC requires finite scores from both classes")
    negatives = np.sort(neg)
    lower = np.searchsorted(negatives, pos, side="left")
    lower_or_equal = np.searchsorted(negatives, pos, side="right")
    return float((lower + lower_or_equal).mean() / (2 * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="number of CUAD test contracts (default all 102)")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be a positive integer")

    settings = Settings()
    engine = Engine(settings, llm=None, store=Store(":memory:"))
    if not (engine.embedder and engine.embedder.available and engine.reranker and engine.reranker.available):
        raise RuntimeError("Full retrieval evaluation requires the embedding and reranking models")
    contracts = load_contracts(args.limit)

    t = time.perf_counter()
    questions, unmapped, doc_ids = [], 0, {}
    for c in contracts:
        doc, _ = engine.ingest(f"{c['title'][:80]}.txt", c["paragraphs"][0]["context"].encode())
        doc_ids[c["title"]] = doc.id
        qs, u = build_questions(c, engine.store.get_text(doc.id))
        questions += qs
        unmapped += u
    ingest_s = time.perf_counter() - t
    answerable = [q for q in questions if q.gold]
    absent = [q for q in questions if not q.gold]
    total_chars = sum(len(c["paragraphs"][0]["context"]) for c in contracts)
    print(
        f"{len(contracts)} contracts, {len(engine.index.chunks)} chunks, ingest {ingest_s:.1f}s; "
        f"{len(answerable)} answerable / {len(absent)} absent questions"
    )

    results = {}
    per_category = defaultdict(list)
    rerank_top = {"present": [], "absent": []}
    for mode in MODES:
        hits_at = {k: 0 for k in KS}
        rr, lat = [], []
        for q in answerable + (absent if mode == "hybrid_rerank" else []):
            timings = {}
            t = time.perf_counter()
            hits = engine.search(q.query, [doc_ids[q.contract]], top_k=10, mode=mode, timings=timings)
            elapsed = (time.perf_counter() - t) * 1000
            if mode == "hybrid_rerank":
                if not hits or "rerank" not in hits[0].scores:
                    raise RuntimeError("Missing rerank score; refusing to publish a partial benchmark")
                rerank_top["present" if q.gold else "absent"].append(hits[0].scores["rerank"])
            if not q.gold:
                continue
            lat.append(elapsed)
            rank = next((i + 1 for i, h in enumerate(hits) if overlaps(h.chunk.start, h.chunk.end, q.gold)), None)
            for k in KS:
                hits_at[k] += bool(rank and rank <= k)
            rr.append(1 / rank if rank else 0.0)
            if mode == "hybrid_rerank":
                per_category[q.category].append(bool(rank and rank <= 5))
        n = len(answerable)
        results[mode] = {
            **{f"recall@{k}": round(hits_at[k] / n, 4) for k in KS},
            "mrr@10": round(statistics.mean(rr), 4),
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        }
        print(mode, results[mode])

    thr = settings.abstain_rerank_score
    pres, absn = rerank_top["present"], rerank_top["absent"]
    abstain = {
        "auroc_top_rerank_score": round(auroc(pres, absn), 4),
        "threshold": thr,
        "present_kept": round(sum(s >= thr for s in pres) / len(pres), 4),
        "absent_flagged": round(sum(s < thr for s in absn) / len(absn), 4),
    }
    cats = sorted(((round(sum(v) / len(v), 3), len(v), k) for k, v in per_category.items()))
    report = {
        "dataset": "CUAD v1 test split (CC BY 4.0)",
        "contracts": len(contracts),
        "contract_chars": total_chars,
        "chunks": len(engine.index.chunks),
        "answerable_questions": len(answerable),
        "absent_questions": len(absent),
        "unmapped_gold_spans": unmapped,
        "ingest_seconds": round(ingest_s, 1),
        "ingest_chunks_per_second": round(len(engine.index.chunks) / ingest_s, 1),
        "settings": {
            k: getattr(settings, k)
            for k in ("embedding_model", "reranker_model", "chunk_max_chars", "candidate_k", "rerank_k")
        },
        "retrieval": results,
        "abstention_signal": abstain,
        "recall@5_by_category": [{"category": k, "recall@5": r, "n": n} for r, n, k in cats],
    }
    OUT.mkdir(exist_ok=True)
    stem = "cuad_retrieval" if args.limit is None else f"cuad_retrieval_{args.limit}"
    (OUT / f"{stem}_scores.json").write_text(json.dumps(rerank_top, indent=2))
    (OUT / f"{stem}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(abstain))
    print("worst categories:", cats[:5])
    print("best categories:", cats[-5:])


if __name__ == "__main__":
    main()
