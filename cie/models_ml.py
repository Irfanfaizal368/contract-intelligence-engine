"""Lazy-loaded local ONNX models (no GPU or API key needed)."""

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self.error: str | None = None

    def _load(self):
        if self._model is None and self.error is None:
            with self._lock:
                if self._model is None and self.error is None:
                    try:
                        from fastembed import TextEmbedding

                        self._model = TextEmbedding(self.model_name)
                    except Exception as exc:  # network or model download failure
                        self.error = f"{type(exc).__name__}: {exc}"
                        log.warning("Dense embeddings unavailable, using BM25 only: %s", self.error)
        return self._model

    @property
    def available(self) -> bool:
        return self._load() is not None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        vecs = np.array(list(model.passage_embed(texts)), dtype=np.float32)
        return _normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._load()
        return _normalize(np.array(list(model.query_embed([text])), dtype=np.float32))[0]


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self.error: str | None = None

    def _load(self):
        if self._model is None and self.error is None:
            with self._lock:
                if self._model is None and self.error is None:
                    try:
                        from fastembed.rerank.cross_encoder import TextCrossEncoder

                        self._model = TextCrossEncoder(self.model_name)
                    except Exception as exc:
                        self.error = f"{type(exc).__name__}: {exc}"
                        log.warning("Reranker unavailable: %s", self.error)
        return self._model

    @property
    def available(self) -> bool:
        return self._load() is not None

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._load().rerank(query, texts)]


def _normalize(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norms, 1e-12, None)
