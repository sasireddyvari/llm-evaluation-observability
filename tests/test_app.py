from unittest.mock import Mock

from fastapi.testclient import TestClient

import app
import evaluation
from rag import answer

client = TestClient(app.app)


def test_deterministic_retrieval():
    result = answer("standard shipping")
    assert result.document_ids[0] == "shipping"
    assert "3 to 5" in result.text
    assert result.input_tokens is None


def test_unknown_question():
    assert not answer("volcano eruption").contexts


def test_api_metrics(monkeypatch):
    monkeypatch.delenv("ENABLE_GENERATION", raising=False)
    response = client.post("/ask", json={"question": "standard shipping"})
    assert response.status_code == 200
    assert response.json()["mode"] == "deterministic"
    metrics = client.get("/metrics/").text
    assert 'rag_requests_total{status="ok"}' in metrics
    assert "rag_request_duration_seconds_bucket" in metrics
    assert "standard shipping" not in metrics


def test_evaluation_disabled(monkeypatch):
    monkeypatch.delenv("ENABLE_EVALUATION", raising=False)
    assert client.post("/evaluate").status_code == 403


def test_evaluation_auth_and_metrics(monkeypatch):
    monkeypatch.setenv("ENABLE_EVALUATION", "1")
    monkeypatch.setenv("EVAL_KEY", "x" * 32)
    assert client.post("/evaluate").status_code == 401
    def fake(observe, **kwargs):
        observe("deepeval", "faithfulness", 0.8)
        return [{"framework": "deepeval", "scores": {"faithfulness": 0.8}}]
    monkeypatch.setattr(app, "evaluate_suite", fake)
    assert client.post("/evaluate", headers={"Authorization": "Bearer " + "x" * 32}).status_code == 200
    metrics = client.get("/metrics/").text
    assert 'rag_evaluation_score_count{framework="deepeval",metric="faithfulness"}' in metrics
    assert 'rag_evaluation_latest_score{framework="deepeval",metric="faithfulness"} 0.8' in metrics


def test_evaluation_scores_separate_and_invalid_rejected(monkeypatch):
    monkeypatch.setattr(evaluation, "deepeval_scores",
                        lambda *args: {k: .8 for k in evaluation.METRICS["deepeval"]})
    monkeypatch.setattr(evaluation, "ragas_scores",
                        lambda *args: {k: float("nan") for k in evaluation.METRICS["ragas"]})
    observe = Mock()
    result = evaluation.evaluate_suite(observe)
    assert len(result) == 6
    assert observe.call_count == 12
    assert all("error" in row for row in result if row["framework"] == "ragas")
