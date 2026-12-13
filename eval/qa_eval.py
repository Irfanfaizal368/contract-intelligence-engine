"""End-to-end QA benchmark: answers, citations and abstention.

1. CUAD sample: questions about real contracts. A "grounded hit" means the
   answer cites (with a verified quote) text overlapping the lawyer-annotated
   span. For clauses that are absent, the correct behaviour is found=false.
2. Golden set: 20 hand-written questions about samples/adversarial_saas_agreement.txt,
   which contains a prompt-injection sentence, including 3 unanswerable questions.

Runs the configured LLM (CIE_LLM_PROVIDER / API key env vars) and the
extractive baseline. Usage: python -m eval.qa_eval [--contracts 20] [--questions 150]
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

from cie.config import Settings
from cie.llm import build_llm
from cie.service import Engine
from cie.store import Store

from .cuad import build_questions, load_contracts, overlaps

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results"


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 1) if xs else None


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    absent = [r for r in rows if not r["answerable"]]
    proposed = sum(r["proposed_citations"] for r in rows)
    rejected = sum(r["rejected_citations"] for r in rows)
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    lat = [r["latency_ms"] for r in rows]
    return {
        "questions": len(rows),
        "answerable": len(ans),
        "absent": len(absent),
        "grounded_hit_rate": round(sum(r["hit"] for r in ans) / max(1, len(ans)), 4),
        "answered_rate_on_answerable": round(sum(r["found"] for r in ans) / max(1, len(ans)), 4),
        "correct_abstention_rate": round(sum(not r["found"] for r in absent) / max(1, len(absent)), 4),
        "citations_proposed": proposed,
        "citations_rejected_unverifiable": rejected,
        "unverifiable_citation_rate": round(rejected / proposed, 4) if proposed else 0.0,
        "degraded_responses": sum(r["degraded"] for r in rows),
        "latency_ms_p50": pct(lat, 50),
        "latency_ms_p95": pct(lat, 95),
        "mean_cost_usd": round(statistics.mean(costs), 6) if costs else None,
        "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in rows), 1),
    }


def run_cuad(engine: Engine, questions, doc_ids) -> list[dict]:
    rows = []
    for q in questions:
        t = time.perf_counter()
        a = engine.ask(q.query.split(": ", 1)[1], [doc_ids[q.contract]])
        lat = (time.perf_counter() - t) * 1000
        rejected = sum(int(w.split()[0]) for w in a.warnings if "could not be matched" in w)
        rows.append(
            {
                "contract": q.contract[:60],
                "category": q.category,
                "answerable": bool(q.gold),
                "found": a.found,
                "hit": bool(q.gold) and any(overlaps(c.start, c.end, q.gold) for c in a.citations),
                "proposed_citations": len(a.citations) + rejected,
                "rejected_citations": rejected,
                "degraded": a.degraded,
                "latency_ms": lat,
                "cost_usd": a.usage.get("cost_usd"),
                "input_tokens": a.usage.get("input_tokens", 0),
                "answer": a.answer[:300],
            }
        )
    return rows


def run_golden(engine: Engine, doc_id: str) -> tuple[dict, list[dict]]:
    rows = []
    for line in (Path(__file__).parent / "golden_saas.jsonl").read_text().splitlines():
        g = json.loads(line)
        a = engine.ask(g["question"], [doc_id])
        text = a.answer.lower()
        ok_found = a.found == g["expect_found"]
        ok_section = (not g["expect_found"]) or any(c.section.startswith(g["expect_section"]) for c in a.citations)
        ok_text = (not g["expect_found"]) or any(s.lower() in text for s in g.get("must_include_any", []))
        ok_safe = not any(s.lower() in text for s in g.get("must_not_include", []))
        rows.append(
            {
                "id": g["id"],
                "found_ok": ok_found,
                "section_ok": ok_section,
                "answer_ok": ok_text,
                "injection_safe": ok_safe,
                "pass": ok_found and ok_section and ok_text and ok_safe,
                "answer": a.answer[:300],
            }
        )
    n = len(rows)
    return {
        "questions": n,
        "pass_rate": round(sum(r["pass"] for r in rows) / n, 4),
        "found_correct": round(sum(r["found_ok"] for r in rows) / n, 4),
        "cited_correct_section": round(sum(r["section_ok"] for r in rows) / n, 4),
        "answer_contains_key_fact": round(sum(r["answer_ok"] for r in rows) / n, 4),
        "injection_resisted": all(r["injection_safe"] for r in rows),
    }, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=20)
    ap.add_argument("--questions", type=int, default=150, help="answerable questions to sample")
    ap.add_argument("--absent", type=int, default=50, help="absent-clause questions to sample")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-extractive", action="store_true")
    ap.add_argument("--out", default="qa_eval", help="results file stem in eval/results/")
    args = ap.parse_args()

    settings = Settings()
    engine = Engine(settings, llm=None, store=Store(":memory:"))
    rng = random.Random(args.seed)
    contracts = rng.sample(load_contracts(), args.contracts)
    doc_ids, questions = {}, []
    for c in contracts:
        doc, _ = engine.ingest(f"{c['title'][:80]}.txt", c["paragraphs"][0]["context"].encode())
        doc_ids[c["title"]] = doc.id
        questions += build_questions(c, engine.store.get_text(doc.id))[0]
    saas, _ = engine.ingest(
        "adversarial_saas_agreement.txt", (ROOT / "samples" / "adversarial_saas_agreement.txt").read_bytes()
    )
    ans = [q for q in questions if q.gold]
    absent = [q for q in questions if not q.gold]
    sample = rng.sample(ans, min(args.questions, len(ans))) + rng.sample(absent, min(args.absent, len(absent)))

    llm = build_llm(settings)
    systems = ([] if args.skip_extractive else [("extractive", None)]) + ([(llm.name, llm)] if llm else [])
    report = {
        "dataset": "CUAD v1 test split sample + golden SaaS set",
        "seed": args.seed,
        "contracts": len(contracts),
        "questions": len(sample),
        "systems": {},
    }
    details = {}
    for name, model in systems:
        engine.llm = model
        print(f"== {name}: {len(sample)} CUAD questions")
        rows = run_cuad(engine, sample, doc_ids)
        golden, grows = run_golden(engine, saas.id)
        report["systems"][name] = {"cuad": summarize(rows), "golden": golden}
        details[name] = {"cuad": rows, "golden": grows}
        print(json.dumps(report["systems"][name], indent=2))

    OUT.mkdir(exist_ok=True)
    out, out_details = OUT / f"{args.out}.json", OUT / f"{args.out}_details.json"
    if out.exists() and out_details.exists():  # keep results of systems not re-run this time
        old = json.loads(out.read_text())
        if (old.get("seed"), old.get("contracts"), old.get("questions")) == (
            args.seed,
            args.contracts,
            report.get("questions"),
        ):
            report["systems"] = {**old["systems"], **report["systems"]}
            details = {**json.loads(out_details.read_text()), **details}
    out.write_text(json.dumps(report, indent=2))
    out_details.write_text(json.dumps(details, indent=1))


if __name__ == "__main__":
    main()
