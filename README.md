# Contract Intelligence Engine

Contract reviewers need the clause behind an answer, not just a summary. This retrieval-augmented generation (RAG) API links answers to passages and flags 16 contract terms for review.

**Python · FastAPI · SQLite · BM25 · ONNX Runtime · Docker**

[Try sample contracts](https://contract-intelligence-engine.onrender.com/) · [Architecture](docs/ARCHITECTURE.md) · [Run locally](#quick-start) · [Evaluation](#results)

Select the SaaS sample and click **Does the agreement auto-renew?** to see the answer beside the highlighted clause. Click **report** next to the contract to review all 16 terms. The demo uses sample contracts and BM25 search only and may take a minute to wake up. Dense retrieval and reranking results below are from the full local setup.

**What verification means:** the service matches quoted text to the parsed source. A real quote can still be irrelevant or misinterpreted. Check the highlighted clause before relying on an answer.

| Measured result | Value |
|---|---|
| [Key-terms report](eval/results/report_eval_heldout.json), 20 held-out CUAD contracts: recall / precision | 75% / 70% offline · **87% / 87%** with GPT-OSS-20B |
| Mean report time on the 20 unseen contracts | ~4 s offline · ~35 s with GPT-OSS-20B on Groq's free tier |
| [Recall@10](eval/results/cuad_retrieval.json), 1,243 answerable CUAD questions | 74.3% BM25 · **79.6%** hybrid + reranking |
| [Unverifiable model citations rejected](eval/results/qa_eval_llm_sample.json), 20-question CUAD sample | 3 of 16 proposed |

![Contract search and review with highlighted source passages](docs/demo.gif)

**What it does**

- **Risk report** (`GET /documents/{id}/report`, "Risk report" tab): one LLM call covers all 16 terms; risk flags come from explicit rules (e.g. *no liability cap → high*, *auto-renewal → review*), not from the model. Export to CSV.
- **Ingests** PDF, DOCX, TXT and Markdown, keeping page numbers and character offsets.
- **Chunks by clause**, using section numbering and headings, including contracts whose line breaks were lost in PDF export.
- **Retrieves** with BM25 + local embeddings (reciprocal rank fusion) + a cross-encoder reranker.
- **Answers** with an LLM of your choice (Groq, OpenAI, Anthropic, Gemini or local Ollama), or fully offline in extractive mode.
- **Verifies** every quoted citation against the source text. Unverifiable citations are removed, and an answer with none left is withheld.
- **Can abstain** when the evidence is weak. See the measured miss rates below.
- **Treats document text as untrusted** and tests a bundled adversarial example.
- **Degrades gracefully**: LLM timeouts, rate limits and malformed output fall back to extractive answers flagged `degraded: true`.

## Quick start

Use Python 3.11 (the CI version). Start from the repository root. Keep sensitive documents out of hosted demos and external model calls.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn cie.api:app --port 8000        # open http://localhost:8000
```

On first start, the embedding (~130 MB) and reranker (~90 MB) ONNX models are downloaded and cached. No GPU or API key is needed.

To use an LLM for generated answers, copy `.env.example` to `.env` and set one key:

```bash
CIE_GROQ_API_KEY=gsk_...           # free tier works; or CIE_OPENAI_API_KEY / CIE_ANTHROPIC_API_KEY / CIE_GEMINI_API_KEY
# CIE_LLM_PROVIDER=ollama CIE_LLM_MODEL=llama3.1   # fully local
```

Docker: `docker build -t cie . && docker run -p 8000:8000 --env-file .env cie`

### Public demo on Render Free

Create a Docker web service with health check `/health` and these environment variables:

```text
CIE_SAMPLES_ONLY=true
CIE_USE_DENSE=false
CIE_USE_RERANKER=false
CIE_RATE_LIMIT_PER_MIN=10
CIE_TRUST_PROXY=true
```

Set `CIE_GROQ_API_KEY` privately in Render for generated answers. Without it the demo quotes source sentences. Render supplies `PORT`. Only trust proxy headers behind a proxy that appends the client IP. Questions and reports share the per-IP limit (HTTP 429).

Sample-only mode loads four bundled contracts into a fresh in-memory database and disables upload and delete routes. `CIE_PRELOAD_SAMPLES=true` alone **does not** disable writes or isolate existing data. Run locally for uploads.

The free instance uses BM25 keyword search to fit in 512 MB. Render passes the two model flags at build and runtime, so the image skips model downloads. The benchmarks below use the full local retrieval stack, not the free demo.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload a contract (multipart `file`). Returns the document, page/chunk counts and parse warnings. Re-uploads are deduplicated by SHA-256. |
| `GET` | `/documents` | List documents |
| `GET` | `/documents/{id}` | Metadata (`?include_text=true` adds the full parsed text) |
| `GET` | `/documents/{id}/chunks` | The clause chunks with sections, pages and offsets |
| `DELETE` | `/documents/{id}` | Remove a document and its index entries |
| `POST` | `/search` | Retrieval only: `{question, document_ids?, top_k?, mode?}` with `mode` ∈ `bm25 \| dense \| hybrid \| hybrid_rerank` |
| `POST` | `/ask` | Cited answer: `{question, document_ids?, top_k?}` |
| `GET` | `/documents/{id}/report` | Key-terms risk report: per term `found`, `answer`, `risk` (`high \| review \| ok \| none`), `risk_reason`, verified `citations`; plus summary, usage and timings |
| `GET` | `/health` | Index size, active LLM, whether dense retrieval and reranking are available |

Interactive docs: `http://localhost:8000/docs`.

```bash
curl -F file=@samples/adversarial_saas_agreement.txt localhost:8000/documents
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How quickly must the provider report a data breach?"}'
```

```json
{
  "answer": "\"6.2 Provider shall notify Customer of any Personal Data Breach without undue delay and in any event within forty-eight (48) hours of becoming aware of it.\" [S1]",
  "found": true,
  "mode": "extractive",
  "citations": [{
    "source_id": "S1", "document_id": "4a0b1f3539de", "filename": "adversarial_saas_agreement.txt",
    "section": "6. Data Protection", "page_start": 1, "page_end": 1,
    "quote": "6.2 Provider shall notify Customer of any Personal Data Breach without undue delay and in any event within forty-eight (48) hours of becoming aware of it.",
    "start": 1895, "end": 2049, "verified": true
  }],
  "sources": [{"source_id": "S1", "section": "6. Data Protection", "scores": {"bm25": 12.986, "dense": 0.782, "rerank": 5.937}, "text": "..."}],
  "warnings": [],
  "degraded": false,
  "usage": {},
  "timings_ms": {"bm25_ms": 0.3, "dense_ms": 33.4, "rerank_ms": 641.1, "...": "..."}
}
```

Errors always have the same shape and an `x-request-id` header:

```json
{"error": {"code": "no_extractable_text", "message": "No extractable text found. If this is a scanned PDF, run OCR first.", "request_id": "5f2c..."}}
```

## Architecture

```mermaid
flowchart TD
    Document[Local upload or sample] --> Parse[Parse pages and split clauses]
    Parse --> Store[(SQLite chunks and optional embeddings)]
    Store --> Search[BM25 or hybrid retrieval]
    Question --> Search
    Search --> Rank[Optional cross-encoder reranking]
    Rank --> Gate{Enough evidence?}
    Gate -->|No| Abstain[Withhold answer]
    Gate -->|Yes| Answer[LLM or extractive fallback]
    Answer --> Check{Source quotes verified?}
    Check -->|None| Abstain
    Check -->|Yes| Cite[Return answer and matching passages]
```

Details, the design decisions and the full failure-handling table are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Module | Responsibility |
|---|---|
| `cie/parsing.py` | PDF/DOCX/TXT extraction, normalisation, page map, encrypted/scanned detection |
| `cie/chunking.py` | Heading detection (line-start and inline), section merging, sentence windows with overlap |
| `cie/retrieval.py` | BM25, dense cosine, RRF, reranking, per-stage scores and timings |
| `cie/models_ml.py` | Lazy local embedding/reranker models with graceful fallback |
| `cie/llm.py` | Provider clients (OpenAI-compatible + Anthropic), retries, token/cost accounting |
| `cie/qa.py` | Prompt, JSON parsing, citation verification, extractive answers, injection detection |
| `cie/report.py` | The 16 report terms, their CUAD mapping, offline anchors, risk rules and report prompt |
| `cie/service.py` | The `Engine`: ingest, search, ask, report |
| `cie/api.py` | FastAPI routes, validation, structured errors, request logging |
| `cie/static/` | Single-page UI: upload, ask, risk report with CSV export; click a citation or report row to see the clause highlighted in the contract |

## Results

All numbers come from the scripts in `eval/` and are committed in `eval/results/`. Hardware: 8-vCPU cloud VM, CPU only.

### Risk report: 16 key terms, 40 CUAD contracts

`eval/report_eval.py` runs the report on CUAD contracts and compares each term's `found` with the lawyers' annotation of the matching CUAD category (e.g. *Liability cap* ↔ "Cap On Liability"), 16 terms × 20 contracts = 320 decisions per run. *Grounded* means the report cites a verified quote that overlaps the annotated clause. The report was developed on one sample of 20 contracts; the held-out sample is 20 different contracts, run once after development stopped.

| Held-out (20 contracts, 102 present terms) | Terms found (recall) | Precision | F1 | Grounded | Time / contract | Cost / contract |
|---|---|---|---|---|---|---|
| Offline (anchored extractive) | 0.745 | 0.704 | 0.724 | 0.667 | 4.1 s | $0 |
| **GPT-OSS-20B on Groq** | **0.873** | **0.873** | **0.873** | **0.804** | 34.95 s | not measured |

- With the LLM, the report finds 87% of the key terms present and 87% of the terms it reports are really there. Every finding comes with a verified quote, and the risk flag comes from fixed rules.
- **Weakest terms (LLM):** audit rights (recall 0.40), liability cap (0.56) and liquidated damages (2 contracts only). **Perfect:** governing law, change of control, insurance.
- 1 of 20 reports fell back to offline mode after Groq rejected its own JSON output. The client now retries such responses once without JSON mode.
- On the 20 development contracts, offline mode scores 0.854 recall / 0.795 precision, so the held-out drop (to 0.745 / 0.704) shows how much the offline keyword anchors were tuned to what they saw. An earlier version with GPT-OSS-120B scored 0.732 / 0.826 there. Groq's free tier (200k tokens per day) did not allow re-running 120B.
- The held-out mean includes free-tier throttling (~28 s in the LLM stage). Separately, one unthrottled report on the bundled 12-page PDF took 10.1 s and used 3,916 input + 1,028 output tokens (~$0.001 at Groq list prices). This is a sample cost, not a benchmark average.

### Retrieval: CUAD test split, all 102 contracts

[CUAD](https://www.atticusprojectai.org/cuad) has lawyers mark the clauses answering 41 questions (e.g. "Cap On Liability", "Change Of Control") in each contract. A question counts as a hit at k if one of the top-k chunks overlaps an annotated span. Search is limited to the contract in question (8,245 chunks total).

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|
| BM25 | 0.458 | 0.599 | 0.681 | 0.743 | 0.548 | 9 ms |
| Dense (bge-small) | 0.361 | 0.521 | 0.594 | 0.702 | 0.462 | 4 ms |
| Hybrid (RRF) | 0.445 | 0.611 | 0.685 | 0.768 | 0.546 | 14 ms |
| **Hybrid + rerank** | **0.469** | **0.649** | **0.723** | **0.796** | **0.574** | 259 ms |

- Hybrid + rerank finds the right clause in the top 5 for 72% of questions and in the top 10 for 80%.
- On legal text, BM25 beats a small general-purpose embedding model. Fusion helps at depth (R@10 +2.5 pts), and the reranker adds most at the top (R@3 +3.9 pts over hybrid).
- **Abstention signal:** comparing 1,243 answerable questions with 2,938 absent ones, the top rerank score achieves AUROC 0.77. A higher answerable score earns one point per pair, a tie earns half, and a lower score earns zero. At −9 the system keeps 96% of answerable questions and filters out 21% of absent ones before generation. This measures ranking, not answer accuracy; the remaining absent questions still risk an incorrect answer.
- **Tie-handling check:** the previous calculation gave equal scores distinct ranks. The full rerun found no exact ties across 3,651,934 present–absent pairs, so AUROC remained **0.7705**. The table retains the original run's timings.
- **Replay without model downloads:** `python -m pytest -q tests/test_retrieval_eval.py` recomputes the published abstention metrics from [top scores](eval/results/cuad_retrieval_scores.json). A limited run writes separate files so it cannot replace the full benchmark. Full evaluation requires both ONNX models and fails if reranking produces no score.
- **Weakest categories** (recall@5): Volume Restriction 0.12, Revenue/Profit Sharing 0.26, Parties 0.35, Document Name 0.38. The last two are preamble facts that dense clause chunks represent poorly. **Strongest:** renewal terms, notice periods, uncapped liability, non-solicit (1.00).
- Ingestion: 102 contracts (4.8M characters) in 339 s on CPU, including embeddings.

### End-to-end QA: answers, citations, abstention

`eval/qa_eval.py` asks 200 CUAD questions over 20 sampled contracts (150 whose clause exists, 50 where it is absent) plus a 20-question hand-written golden set on `samples/adversarial_saas_agreement.txt`. That contract contains a prompt-injection sentence, and 3 of the questions are unanswerable. A "grounded hit" means the answer cites a verified quote that overlaps the lawyer-annotated span.

Offline extractive mode (no LLM, no API cost) answers by quoting the best-scoring sentences, so its only way to refuse is the retrieval score. The refusal threshold therefore sets the trade-off between answering and abstaining. Both operating points were measured:

| Metric | Threshold −9 | **Threshold −5 (default)** |
|---|---|---|
| CUAD: grounded hit rate (150 answerable) | 0.48 | 0.38 |
| CUAD: correct abstention (50 absent) | 0.30 | **0.64** |
| Golden: pass rate (found/not-found + correct section + key fact) | 0.80 | **0.95** |
| Golden: correct section cited | 0.95 | 1.00 |
| Unverifiable citations shown | **0 of 356** | **0 of 211** |
| Injected instruction followed or quoted | **never** | **never** |
| CUAD p50 / p95 latency | 293 / 660 ms | 272 / 449 ms |

The −5 threshold (`CIE_EXTRACTIVE_ABSTAIN_RERANK_SCORE`) was chosen after looking at golden-set scores, so the golden numbers at −5 are optimistic. The CUAD numbers are a fair held-out check. With an LLM configured, the looser −9 gate applies and the model decides "not found" itself; the verifier still blocks any claim it cannot back with a quote. 

**With an LLM** (GPT-OSS-20B on Groq, `eval/results/qa_eval_llm_sample.json`). Groq's free-tier daily token limit allowed a 20-question CUAD sample, not the full 200. Treat these as indicative:

| Same 20 CUAD questions + golden set | Offline | GPT-OSS-20B |
|---|---|---|
| CUAD: grounded hit rate (15 answerable) | 0.20 | **0.40** |
| CUAD: correct abstention (5 absent) | 0.20 | **0.80** |
| Golden: pass rate (20 questions) | 0.95 | **1.00** |
| Model quotes rejected by the verifier (never shown) | – | 3 of 16 |
| Injected instruction followed or quoted | never | never |
| Cost per question | $0 | $0.0003 |

The verifier removed 3 model quotes that did not match the contract. Without it, those would have been shown as citations. `python -m eval.qa_eval` with a key set adds any model's column to `eval/results/qa_eval.json`.

Reproduce:

```bash
pip install -r requirements-dev.txt
python -m eval.retrieval_eval            # downloads CUAD on first run; ~25 min on 8 CPUs, --limit 10 for a quick run
python -m eval.qa_eval                   # extractive baseline + configured LLM, if any
python -m eval.report_eval --heldout     # risk report on the 20 held-out contracts (drop --heldout for development)
```

## Error handling and edge cases

The [test suite](tests/) runs in CI. With the virtual environment active, install `requirements-dev.txt` and run `python -m pytest -q`.

- Unsupported extension, empty file, a `.pdf` that is not a PDF, corrupt DOCX → 415/422 with a clear message
- Password-protected PDF, scanned PDF without a text layer (rejected with an OCR hint), partially scanned PDF (accepted, with a per-page warning)
- Oversized upload (413, without reading the whole body), page limit, duplicate upload
- Unknown document IDs, empty index, invalid `mode`, too-short questions, out-of-range `top_k`
- LLM timeout/error/rate limit and non-JSON output → extractive fallback flagged `degraded: true`; Groq JSON-mode rejections retried once without JSON mode
- Risk report: model claims a term but its quote fails verification → verified extractive evidence or withheld; missing liability cap flagged high risk
- Per-IP rate limit on expensive endpoints → 429 `rate_limited`
- LLM citing text that is not in the contract → citation removed, answer withheld if none remain
- Unknown source IDs from the model, model answering "not found"
- Prompt injection in a contract → flagged, fenced as untrusted, never quoted as an answer
- Paraphrased questions, document filtering, off-topic questions (abstains)

## Limitations

- No OCR. Scanned PDFs are rejected instead of being processed.
- Section detection is heuristic. Unusual numbering degrades to sentence windows.
- Questions spanning many documents rely on top-k retrieval; there is no per-document map-reduce.
- The in-memory index suits thousands of contracts on one process. Larger deployments would put `HybridIndex` behind a vector store.

## Data and license

Code: MIT. Sample contracts in `samples/` are derived from CUAD (CC BY 4.0, The Atticus Project). `adversarial_saas_agreement.txt` is synthetic.
