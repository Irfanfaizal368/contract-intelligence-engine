"""Uses the real local ONNX models (downloaded on first run)."""

import pytest

from cie.config import Settings
from cie.service import Engine
from cie.store import Store

from .conftest import SAMPLES


@pytest.fixture(scope="module")
def full_engine(tmp_path_factory):
    e = Engine(Settings(data_dir=tmp_path_factory.mktemp("d")), llm=None, store=Store(":memory:"))
    if not (e.embedder.available and e.reranker.available):
        pytest.skip("local models unavailable")
    e.ingest("saas.txt", (SAMPLES / "adversarial_saas_agreement.txt").read_bytes())
    e.ingest("supply.txt", (SAMPLES / "lohas_supply_contract.txt").read_bytes())
    return e


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Is there a cap on damages?", "8.2"),
        ("How quickly must a data breach be reported?", "6.2"),
        ("Can the price go up when the contract renews?", "3.3"),
        ("What happens if availability drops?", "5.2"),
    ],
)
def test_paraphrased_questions_hit_right_clause(full_engine, question, expected):
    doc_id = next(d.id for d in full_engine.store.list_documents() if d.filename == "saas.txt")
    hits = full_engine.search(question, [doc_id], top_k=3)
    assert any(
        h.chunk.section.startswith(expected) or f"\n{expected}" in h.chunk.text or h.chunk.text.startswith(expected)
        for h in hits
    ), [h.chunk.section for h in hits]


def test_document_filter(full_engine):
    supply = next(d.id for d in full_engine.store.list_documents() if d.filename == "supply.txt")
    hits = full_engine.search("governing law", [supply])
    assert hits and all(h.chunk.document_id == supply for h in hits)


def test_off_topic_question_abstains(full_engine):
    a = full_engine.ask("What is the chief executive's annual bonus?")
    assert not a.found
