"""
Tests de l'API REST (FastAPI TestClient).
Lancer avec: pytest tests/test_api.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "status" in body and "version" in body


def test_predict_valid_input():
    r = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["churn_prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0


def test_predict_invalid_input_missing_field():
    bad_payload = dict(SAMPLE_PAYLOAD)
    del bad_payload["Contract"]
    r = client.post("/predict", json=bad_payload)
    assert r.status_code == 422


def test_predict_invalid_type():
    bad_payload = dict(SAMPLE_PAYLOAD)
    bad_payload["tenure"] = "beaucoup"
    r = client.post("/predict", json=bad_payload)
    assert r.status_code == 422


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert "features" in body or "model_type" in body
