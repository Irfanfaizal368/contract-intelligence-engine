"""Engine: wires parsing, storage, retrieval and the LLM together."""

import hashlib
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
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
    Citation,
    build_sources_block,
    build_user_prompt,
    extractive_answer,
    injection_warnings,
    parse_json_object,
    parse_llm_json,
    verify_citations,
)
from .report import REPORT_SYSTEM_PROMPT, TERMS, build_report_prompt, risk_for
from .retrieval import Hit, HybridIndex, index_text, tokenize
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
        # Keyword-only Q&A needs overlap even when IDF is nonpositive. Reports use their own term anchors.
        if hits and hits[0].scores.keys() == {"bm25"} and hits[0].scores["bm25"] <= 0:
            terms = set(tokenize(question))
            hits = [h for h in hits if terms.intersection(tokenize(index_text(h.chunk)))]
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

        if self.llm is not None and hits and not weak:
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
            result.answer, result.citations = (
                (NOT_FOUND_ANSWER, []) if weak else self._extractive(question, hits, filenames)
            )
            result.found = bool(result.citations)
            if not result.found:
                warnings.append("No retrieved clause is a strong match for this question.")
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        result.timings_ms = {k: round(v, 1) for k, v in timings.items()}
        return result

    def _extractive(
        self, question: str, hits: list[Hit], filenames: dict[str, str], require=None
    ) -> tuple[str, list[Citation]]:
        top = hits[0].scores.get("rerank") if hits else None
        if not hits or (top is not None and top < self.settings.extractive_abstain_rerank_score):
            return NOT_FOUND_ANSWER, []
        scorer = self.reranker.score if self.reranker and self.reranker.available else None
        answer, cits = extractive_answer(question, hits, filenames, scorer, require)
        return (answer, cits) if cits else (NOT_FOUND_ANSWER, [])

    def report(self, doc_id: str) -> dict:
        """Key-terms risk report for one contract. One LLM call for all terms, extractive fallback per term."""
        doc = self.store.get_document(doc_id)
        if doc is None:
            raise NotFound(f"Document '{doc_id}' not found.")
        t0 = time.perf_counter()
        filenames = self._filenames()
        k = self.settings.report_hits_per_term
        # ONNX inference releases the GIL, so parallel term queries speed up report retrieval.
        with ThreadPoolExecutor(max_workers=4) as pool:
            found_hits = pool.map(lambda t: self.search(t.question, [doc_id], top_k=k), TERMS)
            term_hits = dict(zip((t.key for t in TERMS), found_hits))
        # Round-robin over terms (best hit of every term first) until the prompt budget is used.
        union: list[Hit] = []
        budget = self.settings.report_max_source_chars
        for rank in range(k):
            for hits in term_hits.values():
                if rank < len(hits) and all(hits[rank].chunk.id != u.chunk.id for u in union):
                    if len(hits[rank].chunk.text) <= budget:
                        union.append(hits[rank])
                        budget -= len(hits[rank].chunk.text)
        timings = {"retrieval_ms": (time.perf_counter() - t0) * 1000}
        warnings = injection_warnings(union)
        mode, degraded, usage, llm_terms = "extractive", False, {}, {}

        if self.llm is not None and union:
            mode = f"llm:{self.llm.name}"
            try:
                prompt = build_report_prompt(TERMS, term_hits, union, build_sources_block(union, filenames))
                out = self.llm.complete(REPORT_SYSTEM_PROMPT, prompt, max_tokens=self.settings.report_max_output_tokens)
                timings["llm_ms"] = out.latency_ms
                usage = {"input_tokens": out.input_tokens, "output_tokens": out.output_tokens, "cost_usd": out.cost_usd}
                data = parse_json_object(out.text)
                llm_terms = data.get("terms", data)
                if not isinstance(llm_terms, dict):
                    raise ValueError("LLM report JSON has no 'terms' object")
                if not any(isinstance(llm_terms.get(t.key), dict) for t in TERMS):
                    raise ValueError("LLM report JSON has no usable terms")
            except (LLMError, ValueError) as exc:
                log.warning("LLM report failed, falling back to extractive: %s", exc)
                warnings.append(f"LLM unavailable ({type(exc).__name__}); showing extractive report.")
                mode, degraded, llm_terms = "extractive", True, {}

        items, rejected_total = [], 0
        pos = {h.chunk.id: i for i, h in enumerate(union, 1)}

        def extract(t):
            answer, cits = self._extractive(t.question, term_hits[t.key], filenames, t.anchor)
            ids = {}
            for c in cits:
                ids[c.source_id] = c.source_id = f"S{pos[c.chunk_id]}" if c.chunk_id in pos else c.chunk_id
            return re.sub(r"\[(S\d+)\]", lambda m: f"[{ids.get(m.group(1), m.group(1))}]", answer), cits

        for t in TERMS:
            d = llm_terms.get(t.key) if mode != "extractive" else None
            if isinstance(d, dict):
                raw = d.get("citations") if isinstance(d.get("citations"), list) else []
                cits, rejected = verify_citations(raw, union, filenames)
                rejected_total += rejected
                answer = str(d.get("answer", "")).strip() if cits else NOT_FOUND_ANSWER
                if d.get("found") and not cits:
                    # The model says the clause exists but its quote failed verification: look for verified
                    # evidence extractively instead of either trusting the model or dropping the term.
                    answer, cits = extract(t)
                    if not cits:
                        answer = f"{NOT_FOUND_ANSWER} (Unverified model answer withheld.)"
                found = bool(cits) and bool(d.get("found"))
            else:
                answer, cits = extract(t)
                found = bool(cits)
            risk, reason = risk_for(t, found)
            items.append(
                {
                    "key": t.key,
                    "label": t.label,
                    "question": t.question,
                    "found": found,
                    "answer": answer,
                    "risk": risk,
                    "risk_reason": reason,
                    "citations": [asdict(c) for c in cits],
                }
            )
        if rejected_total:
            warnings.append(
                f"{rejected_total} model citation(s) could not be matched to the contract and were removed."
            )
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        order = {"high": 0, "review": 1}
        return {
            "document_id": doc_id,
            "filename": doc.filename,
            "mode": mode,
            "degraded": degraded,
            "summary": {
                "terms": len(items),
                "found": sum(i["found"] for i in items),
                "high": sum(i["risk"] == "high" for i in items),
                "review": sum(i["risk"] == "review" for i in items),
                "flags": [
                    i["label"] for i in sorted(items, key=lambda i: order.get(i["risk"], 9)) if i["risk"] in order
                ],
            },
            "items": items,
            "warnings": warnings,
            "usage": usage,
            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
        }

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
