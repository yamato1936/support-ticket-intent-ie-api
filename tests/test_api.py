from fastapi.testclient import TestClient

from src.api import app


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": "My BTC withdrawal has been pending for six hours."},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "withdrawal_delay"
    assert body["entities"]["asset"] == "BTC"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["explanation"]


def test_predict_rejects_empty_text() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": ""})

    assert response.status_code == 422

