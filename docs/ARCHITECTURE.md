# Architecture

## Overview

```mermaid
flowchart LR
    U[Browser UI / API client] -->|POST /documents| API[FastAPI app<br/>cie/api.py]
    U -->|POST /ask, /search| API
    API --> ENG[Engine<br/>cie/service.py]

    subgraph Ingestion
        P[parse_document<br/>PDF · DOCX · TXT] --> C[chunk_document<br/>clause-aware]
        C --> E[bge-small embeddings<br/>local ONNX]
    end
    ENG --> P
    E --> DB[(SQLite<br/>documents · chunks · vectors)]
    C --> DB
    DB --> IDX[HybridIndex<br/>in memory]

    subgraph Query
        IDX --> BM[BM25]
        IDX --> DN[Dense cosine]
        BM --> RRF[Reciprocal rank fusion]
        DN --> RRF
        RRF --> RR[Cross-encoder rerank<br/>MiniLM-L6]
        RR --> GATE{top score below<br/>threshold?}
        GATE -->|yes| NF[Not found]
        GATE -->|no| LLM[LLM provider<br/>OpenAI · Anthropic · Groq · Gemini · Ollama]
        LLM --> V[Citation verifier]
        LLM -. error/timeout/bad JSON .-> EX[Extractive fallback]
        GATE -->|no LLM configured| EX
    end
    ENG --> IDX
    V --> ANS[Answer + verified citations<br/>doc · section · page · char offsets]
    EX --> ANS
```

## Request flow

### Upload (`POST /documents`)
1. **Limits.** The body is read up to `CIE_MAX_UPLOAD_MB` + 1 byte, so oversized uploads are rejected (413) without buffering the whole file.
2. **Deduplication.** The SHA-256 of the bytes is looked up; re-uploads return the existing document with `duplicate: true`.
3. **Parsing** (`cie/parsing.py`). PDF via `pypdf` (page boundaries kept), DOCX via `python-docx` (paragraphs and tables), TXT/MD with encoding fallback. Text is normalised once (NFKC, whitespace, de-hyphenation). After that the text is never rewritten: **character offsets into it are the coordinate system for chunks, citations and evaluation.**
4. **Chunking** (`cie/chunking.py`). Boundaries come from section headings: line-start headings (`12.3`, `ARTICLE IV`, `Section 5`, ALL-CAPS titles) and inline headings after a sentence end. The inline case matters because many real contracts (SEC exhibits, PDF exports) lose their line breaks. Sub-clauses `(a)` stay with their parent. Short sections merge forward only within the same top-level number. Long sections are windowed on sentence boundaries with one sentence of overlap. Each chunk gets a contextual label such as `8. Limitation of Liability > 8.2 Each party's total...`, which is prepended for BM25, embeddings and reranking.
5. **Embedding.** Chunks are embedded with `BAAI/bge-small-en-v1.5` (384-dim, ONNX via `fastembed`, CPU) and stored as float32 blobs in SQLite. If the model cannot be loaded, the system keeps working with BM25 only and `/health` reports `dense_retrieval: false`.

### Question (`POST /ask`)
1. **Validation.** Pydantic checks the question (3–1000 characters after whitespace collapse), `top_k` (1–20) and that every `document_ids` entry exists.
2. **Retrieval** (`cie/retrieval.py`). BM25 and dense search each return 30 candidates within the selected documents. They are fused with reciprocal rank fusion (k=60), and the top 20 are rescored by a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
3. **Abstention gate.** If the best rerank score is below `CIE_ABSTAIN_RERANK_SCORE` (default −9), the answer is "not found" and no LLM call is made. The threshold was chosen on CUAD so that ~96% of questions whose clause exists still pass (see `eval/results`). In extractive mode there is no LLM to answer "not found", so a stricter threshold applies (`CIE_EXTRACTIVE_ABSTAIN_RERANK_SCORE`, default −5). The trade-off is measured in the README.
4. **Generation** (`cie/llm.py`, `cie/qa.py`). Sources are sent as `<source id="S1" document=... section=... pages=...>` blocks. The system prompt says source text is untrusted data and requires JSON: `{found, answer, citations: [{source, quote}]}`. Temperature is 0.
5. **Citation verification.** Each quote is located in the cited chunk: exact match after case/whitespace/quote-style normalisation first, then a fuzzy match (≥85% of characters matched in a span no longer than 1.3× the quote). Unmatched quotes and unknown source IDs are removed and reported in `warnings`. If the model claims `found: true` but no citation survives, the answer is withheld. Verified citations carry absolute character offsets, so the UI highlights the exact span in the original document.
6. **Response.** Answer, `found`, verified citations (document, section, pages, offsets), the retrieved sources with per-stage scores, warnings, token usage, estimated cost and per-stage timings.

### Risk report (`GET /documents/{id}/report`)
A first-pass key-terms review of one contract: 16 terms (term/expiry, auto-renewal, non-renewal notice, termination for convenience, governing law, liability cap, uncapped liability, assignment, change of control, non-compete, exclusivity, IP assignment, minimum commitment, liquidated damages, audit rights, insurance). Each term maps to a CUAD category, which is what makes the report measurable (`eval/report_eval.py`).
1. **Retrieval per term.** Each term has a fixed question (`cie/report.py`); the normal hybrid + rerank search returns its top 3 clauses within the contract.
2. **One LLM call for all terms.** The per-term hits are merged round-robin (every term's best clause first) and de-duplicated into one source list, capped at `CIE_REPORT_MAX_SOURCE_CHARS` (~4.5k tokens). The prompt lists each term with the sources most relevant to it. One call instead of 16 keeps a report inside a free-tier 8k tokens/min limit and cuts cost and latency.
3. **Same verification as `/ask`.** Every term's citations are checked against the source text. A term the model marks `found` without a surviving citation is withheld. Quotes shortened with "..." are accepted only if every fragment appears, in order and close together; the citation then covers the real contiguous span, so the displayed quote is still verbatim.
4. **Offline / fallback.** Without an LLM, or if the call fails, each term is answered extractively. Each term also has an anchor pattern (e.g. exclusivity must say "exclusive" but not "exclusive jurisdiction"; insurance must mention insurance), so a high-scoring but unrelated clause is not reported as evidence.
5. **Risk rules are explicit code, not model output.** `risk_for()` maps found/missing to `high`, `review`, `ok` or `none`, e.g. a missing liability cap is high risk, a non-compete is high risk, auto-renewal is flagged for review so the non-renewal deadline gets diarised. The UI sorts flags by severity and exports the table as CSV.

## Failure handling

| Failure | Behaviour |
|---|---|
| Unsupported type, empty file, non-PDF with `.pdf` extension, corrupt DOCX | 415 / 422 with a structured `{"error": {code, message, request_id}}` body |
| Password-protected PDF | 422 `parse_error` "PDF is password protected." |
| Scanned PDF with no text layer | 422 `no_extractable_text` with an OCR hint; partially scanned PDFs are accepted with a per-page warning |
| File too large / too many pages | 413 / 422 |
| No documents, unknown document ID | 404 |
| Invalid request body | 422 `validation_error` naming the field |
| LLM timeout, rate limit, 5xx | SDK retries (`CIE_LLM_MAX_RETRIES`, exponential backoff), then the extractive fallback with `degraded: true` and a warning |
| LLM returns non-JSON or malformed JSON | Lenient parse (strips code fences, extracts the first `{...}`), otherwise the extractive fallback |
| Provider rejects its own JSON-mode output (Groq `Failed to generate JSON`) | One retry without JSON mode, then the lenient parser |
| Model claims a term exists but its quote fails verification (report) | Anchored extractive search for verified evidence; withheld if none |
| LLM cites text that is not in the source | Citation removed. If none remain, the answer is withheld |
| LLM quote shortened with "..." or using typographic dashes | Fragments matched in order and mapped to the real contiguous span; dash variants are normalised |
| Report prompt larger than the provider's token limit | Sources are capped by `CIE_REPORT_MAX_SOURCE_CHARS`, best clause per term first |
| Prompt injection inside a contract | Sources are fenced and declared untrusted, matching sentences are flagged in `warnings` and excluded from extractive answers |
| Embedding/reranker model unavailable | BM25-only / no-rerank mode, reported by `/health` |
| Public deployment abuse | Optional per-IP limit on `/ask`, `/documents` uploads and reports (`CIE_RATE_LIMIT_PER_MIN`) → 429 `rate_limited` |
| Unhandled exception | 500 with request ID; stack trace only in server logs |

Every response carries an `x-request-id` header, and each request is logged with method, path, status and latency.

## Design decisions

- **Hybrid retrieval over pure vectors.** Contract questions mix exact terms ("Section 9.3", "indemnif*", "Delaware") with paraphrase ("can they cancel early?"). BM25 handles the first, embeddings the second, and RRF needs no score calibration. The CUAD numbers in the README show what each stage adds.
- **Local models for retrieval.** Embedding and reranking run on CPU via ONNX, so ingestion has no API cost and no contract text leaves the machine until the generation step. That step can also stay local with Ollama.
- **Verification instead of trusting the model.** The system never shows a citation it could not find in the source. This turns "the model says so" into a check anyone can repeat.
- **SQLite + in-memory index.** For a single team's contract set (thousands of documents, ~100k chunks) a brute-force cosine over a NumPy matrix takes milliseconds and avoids running a vector database. `HybridIndex` is the seam where pgvector, Qdrant or OpenSearch would replace it at larger scale.
- **Provider-agnostic LLM layer.** One `complete(system, user)` interface. OpenAI, Groq, Gemini and Ollama all use the OpenAI-compatible client with different base URLs, and Anthropic uses its own SDK. Tests use a scripted `FakeLLM`.

## Limitations

- No OCR: scanned PDFs are rejected with a clear message instead of being processed.
- Heading detection is heuristic. Unusual numbering (e.g. `§`-only, deeply nested letters) falls back to sentence windows, which still retrieve but give less useful section labels.
- Cross-document questions ("compare the liability caps in all contracts") work when the relevant clauses rank in the top-k, but there is no per-document map-reduce yet.
- Single-process index: horizontal scaling needs a shared vector store.
