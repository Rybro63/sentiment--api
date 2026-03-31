"""
Tests for the Sentiment Analysis API.

Run with:
    pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_model(monkeypatch):
    """Patch app.model so tests don't need a real .pkl file."""
    import app.model as m

    def fake_load():
        m._pipeline = MagicMock()

    def fake_is_loaded():
        return True

    def fake_predict(text: str) -> dict:
        positive_words = {"great", "fantastic", "excellent", "amazing", "love", "wonderful", "best"}
        negative_words = {"terrible", "awful", "horrible", "worst", "bad", "hate", "boring"}
        words = set(text.lower().split())
        if words & positive_words:
            return {"sentiment": "positive", "confidence": 0.92, "label": 1}
        elif words & negative_words:
            return {"sentiment": "negative", "confidence": 0.89, "label": 0}
        else:
            return {"sentiment": "uncertain", "confidence": 0.55, "label": 1}

    monkeypatch.setattr(m, "load_model", fake_load)
    monkeypatch.setattr(m, "is_loaded", fake_is_loaded)
    monkeypatch.setattr(m, "predict", fake_predict)

    fake_load()


@pytest.fixture
def client():
    from app.main import app
    return TestClient(app)


# ---------------------------------------------------------------------------
# Root & health
# ---------------------------------------------------------------------------

class TestRoot:
    def test_root_returns_200(self, client):
        r = client.get("/")
        assert r.status_code == 200

    def test_root_has_endpoints(self, client):
        data = r = client.get("/").json()
        assert "endpoints" in data

    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["model_loaded"] is True


# ---------------------------------------------------------------------------
# /predict
# ---------------------------------------------------------------------------

class TestPredict:
    def test_positive_review(self, client):
        r = client.post("/predict", json={"text": "This movie was absolutely fantastic!"})
        assert r.status_code == 200
        body = r.json()
        assert body["sentiment"] == "positive"
        assert body["confidence"] > 0.5

    def test_negative_review(self, client):
        r = client.post("/predict", json={"text": "Terrible film, I hate it, worst ever."})
        assert r.status_code == 200
        assert r.json()["sentiment"] == "negative"

    def test_uncertain_review(self, client):
        r = client.post("/predict", json={"text": "It was a film. Things happened."})
        assert r.status_code == 200
        assert r.json()["sentiment"] == "uncertain"

    def test_response_schema(self, client):
        r = client.post("/predict", json={"text": "Great movie!"})
        body = r.json()
        assert "sentiment" in body
        assert "confidence" in body
        assert "label" in body
        assert isinstance(body["confidence"], float)
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["label"] in (0, 1)

    def test_empty_string_rejected(self, client):
        r = client.post("/predict", json={"text": ""})
        assert r.status_code == 422

    def test_missing_text_field_rejected(self, client):
        r = client.post("/predict", json={})
        assert r.status_code == 422

    def test_whitespace_only_rejected(self, client):
        r = client.post("/predict", json={"text": "   "})
        assert r.status_code == 422

    def test_long_input(self, client):
        long_text = "This was amazing! " * 500
        r = client.post("/predict", json={"text": long_text})
        assert r.status_code == 200

    def test_non_english_input(self, client):
        r = client.post("/predict", json={"text": "Das war ein wunderbarer Film!"})
        assert r.status_code == 200
        assert r.json()["sentiment"] in ("positive", "negative", "uncertain")

    def test_special_characters(self, client):
        r = client.post("/predict", json={"text": "Wow!!! 🎉🎉 Best. Movie. Ever!!!"})
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# /batch
# ---------------------------------------------------------------------------

class TestBatch:
    def test_batch_returns_list(self, client):
        r = client.post("/batch", json={"texts": ["Great!", "Terrible."]})
        assert r.status_code == 200
        body = r.json()
        assert "results" in body
        assert len(body["results"]) == 2

    def test_batch_each_has_schema(self, client):
        r = client.post("/batch", json={"texts": ["Excellent film!", "Boring and awful."]})
        for result in r.json()["results"]:
            assert "sentiment" in result
            assert "confidence" in result
            assert "label" in result

    def test_batch_empty_list_rejected(self, client):
        r = client.post("/batch", json={"texts": []})
        assert r.status_code == 422

    def test_batch_single_item(self, client):
        r = client.post("/batch", json={"texts": ["Amazing!"]})
        assert r.status_code == 200
        assert len(r.json()["results"]) == 1

    def test_batch_large(self, client):
        texts = ["Great movie!"] * 50
        r = client.post("/batch", json={"texts": texts})
        assert r.status_code == 200
        assert len(r.json()["results"]) == 50
