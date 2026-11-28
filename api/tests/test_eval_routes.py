"""Keep evaluation evidence behind the opt-in API routes."""

from dataclasses import replace

from fastapi.testclient import TestClient

from app.main import app


def test_evaluation_evidence_is_opt_in(monkeypatch):
    monkeypatch.setenv("RETRIEVER", "stub")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("RAGOPS_EVALUATION", raising=False)
    request = {"question": "What is this service for?"}
    with TestClient(app) as client:
        assert client.post("/api/eval/ask", json=request).status_code == 404
        assert client.post("/api/eval/retrieve", json=request).status_code == 404
        app.state.settings = replace(app.state.settings, evaluation_enabled=True)
        ordinary = client.post("/api/ask", json=request).json()
        evaluation = client.post("/api/eval/ask", json=request).json()
        noise = client.post("/api/eval/retrieve", json=request).json()
    assert "evidence" not in ordinary
    assert evaluation["response"]["answer"] == ordinary["answer"]
    assert evaluation["response"]["cached"] is False
    assert evaluation["retriever"] == "stub"
    assert evaluation["relevance_floor"] == app.state.settings.relevance_floor
    assert evaluation["evidence"]["passages"][0]["text"]
    assert evaluation["evidence"]["pipeline_error"] is None
    assert noise == ordinary["retrieved"]
