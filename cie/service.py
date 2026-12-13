"""Engine: wires parsing, storage, retrieval and the LLM together."""

import hashlib
import logging
import time
from dataclasses import asdict

from .chunking import chunk_document
from .config import Settings
from .errors import FileTooLarge, LLMError, NotFound
from .llm import LLM, build_llm
from .models_ml import Embedder, Reranker
from .parsing import parse_document
from .qa import (
    SYSTEM_PROMPT,
    Answer,
    build_user_prompt,
    extractive_answer,
    injection_warnings,
    parse_llm_json,
    verify_citations,
)
from .retrieval import HybridIndex, index_text
from .store import Document, Store

log = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "The provided contract text does not appear to address this question."


class Engine:
    def __init__(self, settings: Settings, llm: LLM | None | str = "auto", store: Store | None = None):
        self.settings = settings
        self.store = store or Store(settings.data_dir / "cie.sqlite3")
        self.embedder = Embedder(settings.embedding_model) if settings.use_dense else None
        self.reranker = Reranker(settings.reranker_model) if settings.use_reranker else None
        self.index = HybridIndex(self.embedder, self.reranker)
        self.llm = build_llm(settings) if llm == "auto" else llm
        self._refresh()

    def _refresh(self):
        chunks, embeddings = self.store.all_chunks()
        self.index.rebuild(chunks, embeddings)

    def _filenames(self) -> dict[str, str]:
        return {d.id: d.filename for d in self.store.list_documents()}

    # ---- documents -------------------------------------------------------
    def ingest(self, filename: str, data: bytes) -> tuple[Document, bool]:
        """Returns (document, created). Re-uploading identical bytes returns the existing doc."""
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise FileTooLarge(f"File exceeds {self.settings.max_upload_mb} MB.")
        sha = hashlib.sha256(data).hexdigest()
        existing = self.store.find_by_hash(sha)
        if existing:
            return existing, False
        parsed = parse_document(filename, data, self.settings.max_pages)
        chunks = chunk_document(
            parsed,
            self.settings.chunk_max_chars,
            self.settings.chunk_min_chars,
            self.settings.chunk_overlap_sentences,
        )
        embeddings = None
        if self.embedder is not None and self.embedder.available:
            embeddings = self.embedder.embed_documents([f"{c.section}\n{c.text}" for c in chunks])
        doc = self.store.add(filename, sha, parsed.text, parsed.page_count, chunks, embeddings, parsed.warnings)
        self._refresh()
        log.info("ingested %s (%d chunks)", filename, len(chunks))
        return doc, True

    def delete(self, doc_id: str):
        if not self.store.delete(doc_id):
            raise NotFound(f"Document '{doc_id}' not found.")
        self._refresh()

    def _check_docs(self, document_ids: list[str] | None):
        if not self.index.chunks:
            raise NotFound("No documents have been uploaded yet.")
        if document_ids:
            known = set(self._filenames())
            missing = [d for d in document_ids if d not in known]
            if missing:
                raise NotFound(f"Unknown document id(s): {', '.join(missing)}")

    # ---- retrieval -------------------------------------------------------
    def search(self, query: str, document_ids=None, top_k=None, mode="hybrid_rerank", timings=None):
        self._check_docs(document_ids)
        s = self.settings
        return self.index.search(query, document_ids, top_k or s.top_k, s.candidate_k, s.rerank_k, mode, timings)

    # ---- QA --------------------------------------------------------------
    def ask(self, question: str, document_ids: list[str] | None = None, top_k: int | None = None) -> Answer:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        hits = self.search(question, document_ids, top_k, timings=timings)
        filenames = self._filenames()
        sources = [
            {
                "source_id": f"S{i}",
                "chunk_id": h.chunk.id,
                "document_id": h.chunk.document_id,
                "filename": filenames.get(h.chunk.document_id),
                "section": h.chunk.section,
                "page_start": h.chunk.page_start,
                "page_end": h.chunk.page_end,
                "start": h.chunk.start,
                "end": h.chunk.end,
                "score": round(h.score, 4),
                "scores": {k: round(v, 4) for k, v in h.scores.items()},
                "text": h.chunk.text,
            }
            for i, h in enumerate(hits, 1)
        ]
        warnings = injection_warnings(hits)
        top_rerank = hits[0].scores.get("rerank") if hits else None
        weak = top_rerank is not None and top_rerank < self.settings.abstain_rerank_score

        result = Answer(
            question=question,
            answer="",
            found=False,
            mode="extractive",
            citations=[],
            sources=sources,
            warnings=warnings,
            timings_ms=timings,
        )

        if self.llm is not None and not weak:
            result.mode = f"llm:{self.llm.name}"
            try:
                out = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, hits, filenames))
                timings["llm_ms"] = out.latency_ms
                result.usage = {
                    "input_tokens": out.input_tokens,
                    "output_tokens": out.output_tokens,
                    "cost_usd": out.cost_usd,
                }
                data = parse_llm_json(out.text)
                cits, rejected = verify_citations(data["citations"], hits, filenames)
                result.answer = str(data["answer"]).strip()
                result.found = bool(data.get("found")) and bool(cits)
                result.citations = cits
                if rejected:
                    warnings.append(
                        f"{rejected} citation(s) from the model could not be matched to the source text "
                        "and were removed."
                    )
                if data.get("found") and not cits:
                    warnings.append("The model gave an answer without a verifiable citation; treat it as unsupported.")
                    result.answer = f"{NOT_FOUND_ANSWER} (Unverified model answer withheld.)"
                    result.found = False
            except (LLMError, ValueError) as exc:
                log.warning("LLM failed, falling back to extractive: %s", exc)
                warnings.append(f"LLM unavailable ({type(exc).__name__}); showing extractive answer.")
                result.degraded = True
                result.mode = "extractive"

        if result.mode == "extractive":
            if weak or (top_rerank is not None and top_rerank < self.settings.extractive_abstain_rerank_score):
                result.answer, result.found = NOT_FOUND_ANSWER, False
                warnings.append("No retrieved clause is a strong match for this question.")
            else:
                scorer = self.reranker.score if self.reranker and self.reranker.available else None
                answer, cits = extractive_answer(question, hits, filenames, scorer)
                result.answer, result.citations, result.found = answer or NOT_FOUND_ANSWER, cits, bool(cits)
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        result.timings_ms = {k: round(v, 1) for k, v in timings.items()}
        return result

    def health(self) -> dict:
        return {
            "status": "ok",
            "documents": len(self.store.list_documents()),
            "chunks": len(self.index.chunks),
            "llm": self.llm.name if self.llm else "extractive (no API key configured)",
            "dense_retrieval": bool(self.embedder and self.embedder.available),
            "reranker": bool(self.reranker and self.reranker.available),
        }


def answer_to_dict(a: Answer) -> dict:
    return asdict(a)


__all__ = ["Engine", "answer_to_dict", "index_text"]
