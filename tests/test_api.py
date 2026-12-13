from .conftest import SAMPLES


def upload(client, name):
    with open(SAMPLES / name, "rb") as f:
        return client.post("/documents", files={"file": (name, f)})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["llm"].startswith("extractive")
    assert "x-request-id" in r.headers


def test_upload_list_ask_delete(client):
    r = upload(client, "adversarial_saas_agreement.txt")
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["chunk_count"] > 5

    dup = upload(client, "adversarial_saas_agreement.txt")
    assert dup.status_code == 200 and dup.json()["duplicate"] and dup.json()["id"] == doc["id"]

    assert [d["id"] for d in client.get("/documents").json()] == [doc["id"]]
    assert client.get(f"/documents/{doc['id']}?include_text=true").json()["text"].startswith("SOFTWARE")
    assert len(client.get(f"/documents/{doc['id']}/chunks").json()) == doc["chunk_count"]

    r = client.post("/ask", json={"question": "What is the liability cap?", "document_ids": [doc["id"]]})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] and body["sources"] and "total_ms" in body["timings_ms"]

    r = client.post("/search", json={"question": "governing law", "mode": "bm25"})
    assert r.json()["results"][0]["section"].startswith("10")

    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_upload_pdf_and_docx(client):
    assert upload(client, "paxmedica_master_services_agreement.pdf").json()["page_count"] == 5
    assert upload(client, "arconic_trademark_license_agreement.docx").status_code == 201


def test_errors_are_structured(client):
    r = client.post("/ask", json={"question": "anything?"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"

    r = client.post("/documents", files={"file": ("x.exe", b"MZ")})
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_file_type"

    r = client.post("/documents", files={"file": ("x.pdf", b"hello")})
    assert r.status_code == 422

    upload(client, "adversarial_saas_agreement.txt")
    for body in ({"question": "  "}, {"question": "x" * 1001}, {}, {"question": "ok?", "top_k": 99}):
        r = client.post("/ask", json=body)
        assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"

    r = client.post("/ask", json={"question": "governing law?", "document_ids": ["nope"]})
    assert r.status_code == 404 and "nope" in r.json()["error"]["message"]

    r = client.post("/search", json={"question": "law", "mode": "magic"})
    assert r.status_code == 422


def test_upload_too_large(client, engine):
    engine.settings.max_upload_mb = 0
    r = upload(client, "adversarial_saas_agreement.txt")
    assert r.status_code == 413


def test_report_endpoint(client):
    doc = upload(client, "adversarial_saas_agreement.txt").json()
    r = client.get(f"/documents/{doc['id']}/report")
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "adversarial_saas_agreement.txt" and len(body["items"]) == 16
    assert {"terms", "found", "high", "review", "flags"} <= body["summary"].keys()
    missing = client.get("/documents/nope/report")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"


def test_rate_limit_applies_to_expensive_endpoints_only(engine):
    from fastapi.testclient import TestClient

    from cie.api import create_app

    engine.settings.rate_limit_per_min = 2
    c = TestClient(create_app(engine))
    assert all(c.post("/ask", json={"question": "liability cap?"}).status_code != 429 for _ in range(2))
    r = c.post("/ask", json={"question": "liability cap?"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited" and "x-request-id" in r.headers
    assert c.get("/health").status_code == 200
    spoof = {"x-forwarded-for": "10.0.0.9"}
    assert c.post("/ask", json={"question": "liability cap?"}, headers=spoof).status_code == 429
    engine.settings.trust_proxy = True
    proxied = {"x-forwarded-for": "1.2.3.4, 10.0.0.9"}
    assert c.post("/ask", json={"question": "liability cap?"}, headers=proxied).status_code != 429


def test_preload_samples(settings):
    from fastapi.testclient import TestClient

    from cie.api import create_app
    from cie.service import Engine
    from cie.store import Store

    settings.preload_samples = True
    with TestClient(create_app(Engine(settings, llm=None, store=Store(":memory:")))) as c:
        assert len(c.get("/documents").json()) == 4


def test_sample_demo_isolated_and_read_only(settings):
    from fastapi.testclient import TestClient

    from cie.api import create_app
    from cie.service import Engine

    settings.llm_provider = "extractive"
    local = Engine(settings)
    old, _ = local.ingest("private.txt", (SAMPLES / "lohas_supply_contract.txt").read_bytes())
    settings.samples_only = True
    with TestClient(create_app(local)) as c:
        assert c.get("/health").json()["samples_only"]
        docs = c.get("/documents").json()
        assert len(docs) == 4 and old.id not in {d["id"] for d in docs}
        assert c.get(f"/documents/{old.id}").status_code == 404
        for response in (upload(c, "lohas_supply_contract.txt"), c.delete(f"/documents/{docs[0]['id']}")):
            assert response.status_code == 405 and "GET" in response.headers["allow"]
            err = response.json()["error"]
            assert err["code"] == "http_error" and err["request_id"] == response.headers["x-request-id"]
        assert len(c.get(f"/documents/{docs[0]['id']}/report").json()["items"]) == 16
        assert c.post("/ask", json={"question": "What is the governing law?"}).status_code == 200
