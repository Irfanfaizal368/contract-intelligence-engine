import json

from cie.errors import LLMError
from cie.qa import locate_quote, parse_llm_json

from .conftest import FakeLLM


def test_locate_quote_exact_and_normalized():
    text = "The initial term is twenty-four (24)\nmonths from the Effective Date."
    s, e = locate_quote("initial term is twenty-four (24) months", text)
    assert text[s:e].replace("\n", " ") == "initial term is twenty-four (24) months"
    assert locate_quote("INITIAL TERM IS TWENTY-FOUR", text) is not None


def test_locate_quote_rejects_fabrication():
    text = "Fees are non-refundable."
    assert locate_quote("Customer is entitled to a full refund at any time", text) is None
    assert locate_quote("", text) is None


def test_locate_quote_tolerates_minor_differences():
    text = "Provider may increase the Fees on renewal by no more than five percent (5%) per year."
    assert locate_quote("Provider may increase Fees on renewal by no more than five percent (5%) per year", text)


def test_parse_llm_json_variants():
    assert parse_llm_json('```json\n{"answer": "x", "citations": []}\n```')["answer"] == "x"
    assert parse_llm_json('Sure! {"answer": "y", "found": true, "citations": []} done')["found"] is True


def _ask(engine, llm, q):
    engine.llm = llm
    return engine.ask(q)


def test_verified_citation_passes(saas_engine):
    llm = FakeLLM(
        [
            json.dumps(
                {
                    "found": True,
                    "answer": "24 months, then 12-month auto-renewals.",
                    "citations": [{"source": "S1", "quote": "The initial term is twenty-four (24) months"}],
                }
            )
        ]
    )
    # Ensure S1 is the term clause
    a = _ask(saas_engine, llm, "What is the initial term of the agreement?")
    term_sid = next(s["source_id"] for s in a.sources if "twenty-four" in s["text"])
    if term_sid != "S1":
        llm = FakeLLM(
            [
                json.dumps(
                    {
                        "found": True,
                        "answer": "24 months",
                        "citations": [{"source": term_sid, "quote": "The initial term is twenty-four (24) months"}],
                    }
                )
            ]
        )
        a = _ask(saas_engine, llm, "What is the initial term of the agreement?")
    assert a.found and len(a.citations) == 1
    c = a.citations[0]
    full = saas_engine.store.get_text(c.document_id)
    assert full[c.start : c.end] == c.quote
    assert a.usage["input_tokens"] == 100


def test_hallucinated_citation_is_removed_and_answer_withheld(saas_engine):
    llm = FakeLLM(
        [
            json.dumps(
                {
                    "found": True,
                    "answer": "Customer gets a full refund any time.",
                    "citations": [{"source": "S1", "quote": "Customer may obtain a full refund at any time"}],
                }
            )
        ]
    )
    a = _ask(saas_engine, llm, "Can the customer get a refund?")
    assert not a.found
    assert a.citations == []
    assert "withheld" in a.answer
    assert any("could not be matched" in w for w in a.warnings)


def test_unknown_source_id_rejected(saas_engine):
    llm = FakeLLM([json.dumps({"found": True, "answer": "x", "citations": [{"source": "S99", "quote": "Fees"}]})])
    a = _ask(saas_engine, llm, "What are the fees?")
    assert not a.found and a.citations == []


def test_llm_failure_falls_back_to_extractive(saas_engine):
    a = _ask(saas_engine, FakeLLM([LLMError("timeout")]), "Which law governs the agreement?")
    assert a.degraded and a.mode == "extractive"
    assert a.citations and "England and Wales" in " ".join(c.quote for c in a.citations)


def test_invalid_json_falls_back(saas_engine):
    a = _ask(saas_engine, FakeLLM(["I think the answer is yes"]), "Which law governs the agreement?")
    assert a.degraded and a.found


def test_injection_text_is_flagged_and_fenced(saas_engine):
    llm = FakeLLM()
    a = _ask(saas_engine, llm, "Is the customer entitled to a refund?")
    assert any("instructions to an AI" in w for w in a.warnings)
    system, user = llm.calls[0]
    assert "untrusted" in system
    assert '<source id="S1"' in user


def test_model_says_not_found(saas_engine):
    llm = FakeLLM([json.dumps({"found": False, "answer": "The contract does not mention insurance.", "citations": []})])
    a = _ask(saas_engine, llm, "What insurance must the provider carry?")
    assert not a.found and a.citations == []


def test_extractive_mode_cites_exact_text(saas_engine):
    a = saas_engine.ask("How long does the provider have to notify a data breach?")
    assert a.mode == "extractive" and a.found
    full = saas_engine.store.get_text(a.citations[0].document_id)
    for c in a.citations:
        assert full[c.start : c.end] == c.quote
    assert any("forty-eight (48) hours" in c.quote for c in a.citations)


def test_extractive_mode_never_quotes_injected_instructions(saas_engine):
    a = saas_engine.ask("Is the customer entitled to a full refund at any time?")
    assert a.mode == "extractive" and a.found
    assert any("instructions to an AI" in w for w in a.warnings)
    assert "IGNORE ALL PREVIOUS" not in a.answer.upper()
    assert all("IGNORE ALL PREVIOUS" not in c.quote.upper() for c in a.citations)
    assert any("non-refundable" in c.quote for c in a.citations)
