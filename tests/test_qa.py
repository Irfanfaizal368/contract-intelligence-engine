import json

from cie.errors import LLMError
from cie.qa import locate_elided_quote, locate_quote, parse_llm_json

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


def test_keyword_only_abstains_without_matching_terms(saas_engine):
    question = "What is the earthquake coverage?"
    answer = saas_engine.ask(question)
    assert not answer.found and not answer.citations and not answer.sources
    llm = FakeLLM()
    assert not _ask(saas_engine, llm, question).found and not llm.calls


def test_single_chunk_keyword_match_with_negative_idf(engine):
    engine.ingest("one.txt", b"The vendor provides earthquake coverage for all insured buildings.")
    assert engine.ask("What is the earthquake coverage?").found


def test_zero_idf_match_ranked_before_candidate_limit(engine):
    engine.settings.candidate_k = 1
    engine.ingest(
        "terms.txt",
        b"1. Payment\nInvoices are payable within thirty calendar days after receipt.\n"
        b"2. Insurance\nThe vendor provides earthquake coverage for insured buildings.",
    )
    answer = engine.ask("What is the earthquake coverage?", top_k=1)
    assert answer.found and "earthquake coverage" in answer.citations[0].quote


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


# --- risk report ---------------------------------------------------------------------------


def _items(report):
    return {i["key"]: i for i in report["items"]}


def test_offline_report_finds_key_terms_and_flags_risks(saas_engine):
    doc = saas_engine.store.list_documents()[0]
    rep = saas_engine.report(doc.id)
    items = _items(rep)
    assert rep["mode"] == "extractive" and rep["summary"]["terms"] == len(items) == 16
    assert items["renewal"]["found"] and items["renewal"]["risk"] == "review"
    assert items["governing_law"]["found"] and "England" in items["governing_law"]["answer"]
    assert items["liability_cap"]["found"] and items["liability_cap"]["risk"] == "ok"
    assert items["termination_convenience"]["found"]
    assert "9.3" in items["termination_convenience"]["citations"][0]["quote"]
    for key in ("non_compete", "insurance", "exclusivity", "audit_rights"):
        assert not items[key]["found"] and items[key]["risk"] == "none", key
    for i in rep["items"]:
        assert all(c["verified"] and c["start"] is not None for c in i["citations"])
        assert "IGNORE ALL PREVIOUS" not in i["answer"].upper()
    assert any("instructions to an AI" in w for w in rep["warnings"])


def test_keyword_report_checks_term_anchors_without_question_overlap(engine):
    clause = "In no event will either party be liable for more than USD 100,000."
    doc, _ = engine.ingest("terms.txt", clause.encode())
    cap = _items(engine.report(doc.id))["liability_cap"]
    assert cap["found"] and cap["risk"] == "ok"
    assert cap["citations"][0]["quote"] == clause


def test_missing_liability_cap_is_high_risk(engine):
    doc, _ = engine.ingest(
        "short.txt",
        b"1. Services\nSupplier shall deliver the goods described in Schedule A.\n"
        b"2. Payment\nBuyer shall pay each invoice within thirty days of receipt.\n",
    )
    items = _items(engine.report(doc.id))
    assert not items["liability_cap"]["found"] and items["liability_cap"]["risk"] == "high"


def test_llm_report_verifies_citations_and_falls_back(saas_engine):
    doc = saas_engine.store.list_documents()[0]
    terms = {
        "governing_law": {
            "found": True,
            "answer": "English law.",
            "citations": [{"source": "S1", "quote": "this sentence is not in the contract at all"}],
        },
        "non_compete": {"found": True, "answer": "Customer may not compete.", "citations": []},
    }
    rep_engine = saas_engine
    # find the source id the prompt gives the governing-law clause, then cite it verbatim
    rep_engine.llm = FakeLLM([json.dumps({"terms": terms})])
    rep = rep_engine.report(doc.id)
    items = _items(rep)
    assert rep["mode"] == "llm:fake/fake-1" and rep["usage"]["input_tokens"] == 100
    assert len(rep_engine.llm.calls) == 1
    # The fabricated quote is rejected; verified extractive evidence replaces it.
    gl = items["governing_law"]
    assert gl["found"] and gl["answer"] != "English law." and "England" in gl["citations"][0]["quote"]
    assert all("not in the contract" not in c["quote"] for c in gl["citations"])
    # Claimed but unsupported anywhere in the contract: withheld.
    assert not items["non_compete"]["found"] and "withheld" in items["non_compete"]["answer"]
    assert any("could not be matched" in w for w in rep["warnings"])

    prompt = rep_engine.llm.calls[0][1]
    sid = next(
        line.split('"')[1]
        for line in prompt.splitlines()
        if "governed by the laws" in line or (line.startswith("<source") and "10. Governing Law" in line)
    )
    good = {
        "governing_law": {
            "found": True,
            "answer": "English law.",
            "citations": [{"source": sid, "quote": "governed by the laws of England and Wales"}],
        }
    }
    rep_engine.llm = FakeLLM([json.dumps({"terms": good})])
    items = _items(rep_engine.report(doc.id))
    assert items["governing_law"]["found"] and items["governing_law"]["answer"] == "English law."
    assert items["governing_law"]["citations"][0]["quote"] == "governed by the laws of England and Wales"

    rep_engine.llm = FakeLLM([LLMError("rate limited")])
    rep = rep_engine.report(doc.id)
    assert rep["mode"] == "extractive" and rep["degraded"] and _items(rep)["renewal"]["found"]


def test_elided_quote_maps_to_contiguous_verbatim_span():
    text = "Neither party shall assign this Agreement without the prior written consent of the other party, not to be unreasonably withheld."
    loc = locate_elided_quote("Neither party shall assign ... without the prior written consent", text)
    assert (
        loc and text[loc[0] : loc[1]] == "Neither party shall assign this Agreement without the prior written consent"
    )
    assert locate_elided_quote("Neither party shall assign ... invented words here", text) is None
    assert locate_elided_quote("prior written consent ... Neither party", text) is None


def test_openai_compatible_retries_without_json_mode_on_json_validation_error(settings):
    import httpx
    import openai

    from cie.llm import OpenAICompatibleLLM

    llm = OpenAICompatibleLLM("groq", "k", "openai/gpt-oss-20b", "http://localhost:9", settings)
    calls = []

    def create(**kw):
        calls.append(kw)
        if "response_format" in kw:
            req = httpx.Request("POST", "http://localhost:9")
            raise openai.BadRequestError(
                "Failed to generate JSON", response=httpx.Response(400, request=req), body=None
            )
        usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 5})()
        msg = type("M", (), {"content": '{"answer": "ok"}'})()
        return type("R", (), {"usage": usage, "choices": [type("C", (), {"message": msg})()]})()

    llm.client.chat.completions.create = create
    out = llm.complete("s", "u")
    assert out.text == '{"answer": "ok"}' and len(calls) == 2 and "response_format" not in calls[1]
    assert calls[0]["reasoning_effort"] == "low"


def test_elided_quote_checks_short_numbers():
    text = "Payment is due within thirty (30) days of the invoice date."
    assert locate_elided_quote("due within ... 30 ... days of the invoice", text) is not None
    assert locate_elided_quote("due within ... 60 ... days of the invoice", text) is None
    fees = "Late payments accrue interest at 1.5% per month on the unpaid balance."
    assert locate_elided_quote("Late payments accrue ... 5% ... per month on the unpaid balance", fees) is None
    assert locate_elided_quote("Late payments accrue ... 1.5% ... per month on the unpaid balance", fees) is not None
