import hashlib
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import rag


def fake_embed(texts):
    """Deterministic bag-of-words embedding: similar words -> similar vectors."""
    out = []
    for t in texts:
        v = np.zeros(64)
        for w in t.lower().split():
            v[int(hashlib.md5(w.strip(".,?:").encode()).hexdigest(), 16) % 64] += 1
        out.append(v.tolist())
    return out


def make_pdf(pages):
    fpdf = pytest.importorskip("fpdf")
    pdf = fpdf.FPDF()
    for text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "store", rag.DocumentStore(tmp_path))
    monkeypatch.setattr(main, "embed_texts", fake_embed)
    monkeypatch.setattr(main, "chat", lambda system, user: "The total is 4,250 [1]." if "[1]" in user else "?")
    return TestClient(main.app)


def test_chunk_pages_tracks_pages_and_overlap():
    chunks = rag.chunk_pages(["a " * 10, "b " * 10], size=8, overlap=2)
    assert chunks[0].page == 1 and chunks[-1].page == 2
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    with pytest.raises(ValueError):
        rag.chunk_pages(["x"], size=2, overlap=2)


def test_top_k_ranks_relevant_chunk_first():
    chunks = [rag.Chunk("weather is sunny today", 1), rag.Chunk("invoice total amount due", 2)]
    doc = rag.Document("d", "f", chunks, rag.normalise(fake_embed([c.text for c in chunks])), 10, 2)
    hits = rag.top_k(np.array(fake_embed(["what is the invoice total"])[0]), doc, k=1)
    assert hits[0][0].page == 2


def test_upload_ask_list_delete_and_persistence(client, tmp_path):
    pdf = make_pdf(["Welcome page about the company.", "Invoice total amount due: 4,250 USD including VAT."])
    r = client.post("/upload", files={"file": ("Invoice.PDF", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["pages"] == 2 and doc["chunks"] >= 1

    r = client.post("/ask", json={"document_id": doc["document_id"], "question": "What is the invoice total?"})
    assert r.status_code == 200
    body = r.json()
    assert "4,250" in body["answer"] and body["sources"][0]["ref"] == 1

    reloaded = rag.DocumentStore(tmp_path)  # survives a restart
    assert reloaded.get(doc["document_id"]).filename == "Invoice.PDF"

    assert [d["document_id"] for d in client.get("/documents").json()] == [doc["document_id"]]
    assert client.delete(f"/documents/{doc['document_id']}").status_code == 200
    assert client.get("/documents").json() == []


def test_unrelated_question_returns_no_sources(client, monkeypatch):
    monkeypatch.setattr(main, "MIN_SCORE", 0.99)
    pdf = make_pdf(["Invoice total 100 USD."])
    doc = client.post("/upload", files={"file": ("a.pdf", pdf, "application/pdf")}).json()
    r = client.post("/ask", json={"document_id": doc["document_id"], "question": "weather in Paris"}).json()
    assert r["sources"] == [] and "does not" in r["answer"]


def test_rejects_bad_uploads(client):
    assert client.post("/upload", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 400
    assert client.post("/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")}).status_code == 400
    blank = make_pdf([""])
    assert client.post("/upload", files={"file": ("blank.pdf", blank, "application/pdf")}).status_code == 422


def test_ask_unknown_document_and_validation(client):
    assert client.post("/ask", json={"document_id": "nope", "question": "x"}).status_code == 404
    assert client.post("/ask", json={"document_id": "nope", "question": ""}).status_code == 422


def test_missing_api_key_gives_503(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(main, "_client", None)
    with pytest.raises(main.HTTPException) as exc:
        main.get_client()
    assert exc.value.status_code == 503


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "DocuQuery" in r.text
