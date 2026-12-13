"""Hybrid retrieval: BM25 + dense embeddings fused with RRF, then cross-encoder rerank."""

import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from .models_ml import Embedder, Reranker
from .store import StoredChunk

STOPWORDS = set(
    "a an and are as at be by for from has have if in into is it its of on or such that the "
    "their then there these they this to was will with any all shall may which who what when "
    "where whether does do did can could would should under upon other than i we you our your "
    "contract agreement".split()
)


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    for suffix in ("ing", "ed", "es"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def index_text(chunk: StoredChunk) -> str:
    return f"{chunk.section}\n{chunk.text}"


@dataclass
class Hit:
    chunk: StoredChunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)
    ranks: dict[str, int] = field(default_factory=dict)


class HybridIndex:
    def __init__(self, embedder: Embedder | None, reranker: Reranker | None):
        self.embedder = embedder
        self.reranker = reranker
        self.chunks: list[StoredChunk] = []
        self._bm25: BM25Okapi | None = None
        self._dense: np.ndarray | None = None
        self._doc_ids = np.array([], dtype=object)
        self._lock = threading.RLock()

    def rebuild(self, chunks: list[StoredChunk], embeddings: list[bytes | None]):
        with self._lock:
            self.chunks = chunks
            self._doc_ids = np.array([c.document_id for c in chunks], dtype=object)
            self._bm25 = BM25Okapi([tokenize(index_text(c)) for c in chunks]) if chunks else None
            if chunks and all(e is not None for e in embeddings):
                self._dense = np.vstack([np.frombuffer(e, dtype=np.float32) for e in embeddings])
            else:
                self._dense = None

    @property
    def dense_ready(self) -> bool:
        return self._dense is not None and self.embedder is not None

    def search(
        self,
        query: str,
        document_ids: list[str] | None = None,
        top_k: int = 6,
        candidate_k: int = 30,
        rerank_k: int = 20,
        mode: str = "hybrid_rerank",
        timings: dict | None = None,
    ) -> list[Hit]:
        """mode: bm25 | dense | hybrid | hybrid_rerank"""
        timings = timings if timings is not None else {}
        with self._lock:
            if not self.chunks:
                return []
            mask = np.isin(self._doc_ids, list(document_ids)) if document_ids else np.ones(len(self.chunks), dtype=bool)
            if not mask.any():
                return []
            idx = np.flatnonzero(mask)

            rankings: dict[str, list[int]] = {}
            raw: dict[str, np.ndarray] = {}
            t = time.perf_counter()
            if mode in ("bm25", "hybrid", "hybrid_rerank") or not self.dense_ready:
                tokens = tokenize(query)
                bm = np.asarray(self._bm25.get_scores(tokens))[idx]
                ranking_scores = bm
                if bm.max() <= 0 and (mode == "bm25" or not self.dense_ready):
                    # Zero/negative IDF can bury matches behind unrelated clauses in small corpora.
                    terms = set(tokens)
                    ranking_scores = np.array([sum(t in self._bm25.doc_freqs[i] for t in terms) for i in idx])
                order = idx[np.argsort(-ranking_scores, kind="stable")][:candidate_k]
                rankings["bm25"] = [i for i in order if self._score_at(bm, idx, i) > 0] or list(order)
                raw["bm25"] = dict(zip(idx, bm))
            timings["bm25_ms"] = (time.perf_counter() - t) * 1000

            if mode in ("dense", "hybrid", "hybrid_rerank") and self.dense_ready:
                t = time.perf_counter()
                qv = self.embedder.embed_query(query)
                sims = self._dense[idx] @ qv
                order = idx[np.argsort(-sims, kind="stable")][:candidate_k]
                rankings["dense"] = list(order)
                raw["dense"] = dict(zip(idx, sims))
                timings["dense_ms"] = (time.perf_counter() - t) * 1000

            fused: dict[int, float] = {}
            ranks: dict[int, dict[str, int]] = {}
            for name, order in rankings.items():
                for r, i in enumerate(order):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + r + 1)
                    ranks.setdefault(i, {})[name] = r + 1
            candidates = sorted(fused, key=lambda i: -fused[i])
            hits = [
                Hit(
                    chunk=self.chunks[i],
                    score=fused[i],
                    scores={k: float(v[i]) for k, v in raw.items() if i in v},
                    ranks=ranks[i],
                )
                for i in candidates
            ]

        if mode == "hybrid_rerank" and self.reranker is not None and self.reranker.available and hits:
            t = time.perf_counter()
            head = hits[:rerank_k]
            scores = self.reranker.score(query, [index_text(h.chunk)[:2000] for h in head])
            for h, s in zip(head, scores):
                h.scores["rerank"] = s
                h.score = s
            hits = sorted(head, key=lambda h: -h.score)
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000
        return hits[:top_k]

    @staticmethod
    def _score_at(scores: np.ndarray, idx: np.ndarray, i: int) -> float:
        return float(scores[np.searchsorted(idx, i)])
