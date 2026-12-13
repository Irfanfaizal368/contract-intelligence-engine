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
