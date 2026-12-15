import pytest
from fastapi.testclient import TestClient

from app.api import main as api
from app.pipeline import RAGPipeline


@pytest.fixture()
def client(settings, monkeypatch):
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setitem(api._state, "pipeline", RAGPipeline(settings))
    api.app.dependency_overrides[api.get_settings_dep] = lambda: settings
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "offline_demo" in body["configs"]


def test_upload_rejects_non_pdf(client):
    r = client.post("/documents", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_upload_list_query_flow(client, sample_pdf):
    r = client.post("/documents", files={"file": ("sample.pdf", sample_pdf.read_bytes(), "application/pdf")})
    assert r.status_code == 200 and r.json()["num_pages"] == 3
    assert len(client.get("/documents").json()) == 1
    q = client.post("/query", json={"question": "What is hybrid search?", "config_id": "offline_demo"})
    body = q.json()
    assert q.status_code == 200 and body["citations"] and "total" in body["timings_ms"]
    assert set(body["usage"]) == {"tokens_in", "tokens_out", "cost_usd"}


def test_query_overrides_and_unknown_config(client, sample_pdf):
    client.post("/documents", files={"file": ("sample.pdf", sample_pdf.read_bytes(), "application/pdf")})
    ok = client.post(
        "/query",
        json={
            "question": "attention",
            "config_id": "offline_demo",
            "config_overrides": {"retriever": {"type": "bm25"}, "top_k": 2},
        },
    )
    assert ok.status_code == 200 and len(ok.json()["sources"]) == 2
    assert client.post("/query", json={"question": "x", "config_id": "missing"}).status_code == 404


def test_query_without_documents_is_400(client):
    assert client.post("/query", json={"question": "x", "config_id": "offline_demo"}).status_code == 400


def test_stream_and_compare(client, sample_pdf):
    client.post("/documents", files={"file": ("sample.pdf", sample_pdf.read_bytes(), "application/pdf")})
    r = client.post("/query/stream", json={"question": "What is attention?", "config_id": "offline_demo"})
    assert r.status_code == 200 and '"done": true' in r.text
    c = client.post("/compare", json={"question": "attention", "config_ids": ["offline_demo", "offline_demo"]})
    assert c.status_code == 200 and "offline_demo" in c.json()["results"]
    assert client.post("/compare", json={"question": "x", "config_ids": ["offline_demo"]}).status_code == 422


def test_benchmark_endpoints(client, settings):
    assert client.get("/benchmark").json() == {"runs": []}
    assert client.get("/benchmark/does-not-exist").status_code == 404
    assert client.get("/benchmark/..%2Fetc").status_code in (400, 404)
    assert client.post("/benchmark/run", json={"sweep": "nope.yaml"}).status_code == 404
