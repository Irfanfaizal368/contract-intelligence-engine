"""Load CUAD (Contract Understanding Atticus Dataset) and map gold spans onto parsed text."""

import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

CUAD_ZIP = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
CACHE = Path(__file__).resolve().parent / ".cache"


@dataclass
class Question:
    contract: str
    category: str
    query: str
    gold: list[tuple[int, int]]  # spans in parsed text; empty = clause absent


def ensure_cuad() -> Path:
    path = CACHE / "test.json"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        zpath = CACHE / "data.zip"
        print(f"Downloading CUAD from {CUAD_ZIP} ...")
        urllib.request.urlretrieve(CUAD_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extract("test.json", CACHE)
    return path


def load_contracts(limit: int | None = None) -> list[dict]:
    with open(ensure_cuad()) as f:
        data = json.load(f)["data"]
    return data[:limit] if limit else data


def question_text(raw: str) -> tuple[str, str]:
    category = re.search(r'related to "(.+?)"', raw).group(1)
    details = raw.split("Details:", 1)[1].strip()
    return category, f"{category}: {details}"


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def map_span(original: str, parsed: str, start: int, answer: str) -> tuple[int, int] | None:
    """Find the gold answer in the parsed text, choosing the occurrence nearest its original position."""
    target = _squash(answer)
    if not target:
        return None
    pattern = r"\s+".join(re.escape(tok) for tok in target.split(" "))
    expected = start * len(parsed) / max(1, len(original))
    best = None
    for m in re.finditer(pattern, parsed):
        d = abs(m.start() - expected)
        if best is None or d < best[0]:
            best = (d, m.start(), m.end())
    return (best[1], best[2]) if best else None


def build_questions(contract: dict, parsed_text: str) -> tuple[list[Question], int]:
    para = contract["paragraphs"][0]
    ctx = para["context"]
    out, unmapped = [], 0
    for qa in para["qas"]:
        category, query = question_text(qa["question"])
        spans = []
        for a in qa["answers"]:
            span = map_span(ctx, parsed_text, a["answer_start"], a["text"])
            if span:
                spans.append(span)
            else:
                unmapped += 1
        if qa["answers"] and not spans:
            continue
        out.append(Question(contract["title"], category, query, spans))
    return out, unmapped


def overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < e and s < end for s, e in spans)
