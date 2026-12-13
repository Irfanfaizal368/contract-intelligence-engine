"""Risk-report benchmark on CUAD: does the report find each key term, and cite the right clause?

For every (contract, term) pair the CUAD annotation says whether the clause exists.
- detection: precision / recall / F1 of ``found`` against clause presence.
- grounded: share of present clauses where a verified citation overlaps the annotated span.
- per contract: wall-clock time, LLM tokens and cost.

Usage: python -m eval.report_eval [--contracts 20] [--seed 11]
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from cie.config import Settings
from cie.llm import build_llm
from cie.report import TERMS
from cie.service import Engine
from cie.store import Store

from .cuad import build_questions, load_contracts, overlaps

OUT = Path(__file__).resolve().parent / "results"


def prf(rows):
    tp = sum(r["found"] and r["present"] for r in rows)
    fp = sum(r["found"] and not r["present"] for r in rows)
    fn = sum(not r["found"] and r["present"] for r in rows)
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else None
    present = [x for x in rows if x["present"]]
    return {
        "pairs": len(rows),
        "present": len(present),
        "precision": round(p, 3) if p is not None else None,
        "recall": round(r, 3) if r is not None else None,
        "f1": round(f1, 3) if f1 is not None else None,
        "grounded_rate": round(sum(x["grounded"] for x in present) / len(present), 3) if present else None,
    }


def run(engine, contracts, doc_ids, gold):
    rows, per_contract = [], []
    for c in contracts:
        t = time.perf_counter()
        rep = engine.report(doc_ids[c["title"]])
        per_contract.append(
            {
                "seconds": time.perf_counter() - t,
                "usage": rep["usage"],
                "degraded": rep["degraded"],
                "timings_ms": rep["timings_ms"],
            }
        )
        for item in rep["items"]:
            spans = gold[c["title"]].get(next(t.cuad_category for t in TERMS if t.key == item["key"]), [])
            rows.append(
                {
                    "contract": c["title"],
                    "term": item["key"],
                    "present": bool(spans),
                    "found": item["found"],
                    "grounded": any(
                        ci["start"] is not None and overlaps(ci["start"], ci["end"], spans) for ci in item["citations"]
                    ),
                    "answer": item["answer"][:300],
                }
            )
    secs = [p["seconds"] for p in per_contract]
    costs = [p["usage"].get("cost_usd") for p in per_contract if p["usage"].get("cost_usd") is not None]
    summary = {
        "overall": prf(rows),
        "by_term": {t.key: prf([r for r in rows if r["term"] == t.key]) for t in TERMS},
        "seconds_per_contract": {"mean": round(statistics.mean(secs), 2), "max": round(max(secs), 2)},
        "stage_seconds_per_contract": {
            stage: round(statistics.mean(p["timings_ms"].get(f"{stage}_ms", 0) for p in per_contract) / 1000, 2)
            for stage in ("retrieval", "llm")
        },
        "degraded_reports": sum(p["degraded"] for p in per_contract),
    }
    if costs:
        summary["cost_usd_per_contract"] = round(statistics.mean(costs), 5)
    if any(p["usage"] for p in per_contract):
        summary["tokens_per_contract"] = {
            k: round(statistics.mean(p["usage"].get(k, 0) for p in per_contract))
            for k in ("input_tokens", "output_tokens")
        }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--skip-extractive", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument(
        "--heldout",
        action="store_true",
        help="evaluate contracts disjoint from the --seed sample (that sample was used while developing the report)",
    )
    args = ap.parse_args()

    settings = Settings()
    engine = Engine(settings, llm=None, store=Store(":memory:"))
    contracts = random.Random(args.seed).sample(load_contracts(), args.contracts)
    split = "development"
    if args.heldout:
        dev = {c["title"] for c in contracts}
        rest = [c for c in load_contracts() if c["title"] not in dev]
        contracts, split = random.Random(args.seed + 1).sample(rest, args.contracts), "held-out"
    doc_ids, gold = {}, {}
    for c in contracts:
        doc, _ = engine.ingest(f"{c['title'][:80]}.txt", c["paragraphs"][0]["context"].encode())
        doc_ids[c["title"]] = doc.id
        qs = build_questions(c, engine.store.get_text(doc.id))[0]
        gold[c["title"]] = {q.category: q.gold for q in qs}

    llm = None if args.skip_llm else build_llm(settings)
    systems = ([] if args.skip_extractive else [("extractive", None)]) + ([(llm.name, llm)] if llm else [])
    report = {"dataset": "CUAD v1 test split sample", "seed": args.seed, "contracts": len(contracts), "split": split}
    report["systems"] = {}
    details = {}
    for name, model in systems:
        engine.llm = model
        print(f"== {name}: {len(contracts)} contracts x {len(TERMS)} terms")
        report["systems"][name], details[name] = run(engine, contracts, doc_ids, gold)
        print(json.dumps({k: v for k, v in report["systems"][name].items() if k != "by_term"}, indent=2))

    OUT.mkdir(exist_ok=True)
    stem = "report_eval_heldout" if args.heldout else "report_eval"
    out, out_details = OUT / f"{stem}.json", OUT / f"{stem}_details.json"
    if out.exists() and out_details.exists():  # keep results of systems not re-run this time
        old = json.loads(out.read_text())
        if (old.get("seed"), old.get("contracts"), old.get("split", split)) == (args.seed, args.contracts, split):
            report["systems"] = {**old["systems"], **report["systems"]}
            details = {**json.loads(out_details.read_text()), **details}
    out.write_text(json.dumps(report, indent=2))
    out_details.write_text(json.dumps(details, indent=1))


if __name__ == "__main__":
    main()
