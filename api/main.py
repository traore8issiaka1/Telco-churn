"""
API REST de prédiction du churn client (Telco Customer Churn).

Endpoints:
  GET  /health       -> statut du service + version du modèle
  POST /predict       -> prédiction (0/1) + probabilité de churn pour un client
  GET  /model-info    -> métadonnées du modèle, features attendues, performance

Lancement local:
  uvicorn api.main:app --reload --port 8000

Exemples curl : voir README.md
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import pandas as pd
import json
import os

APP_VERSION = "1.0.0"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_pipeline.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Prédit la probabilité de résiliation (churn) d'un client télécom.",
    version=APP_VERSION,
)

_model = None
_metadata = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(status_code=503, detail="Modèle non chargé (fichier introuvable).")
        _model = joblib.load(MODEL_PATH)
    return _model


def get_metadata():
    global _metadata
    if _metadata is None:
        if not os.path.exists(METADATA_PATH):
            raise HTTPException(status_code=503, detail="Métadonnées du modèle introuvables.")
        with open(METADATA_PATH) as f:
            _metadata = json.load(f)
    return _metadata


class CustomerInput(BaseModel):
    gender: str = Field(..., examples=["Female"])
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str = Field(..., examples=["Yes"])
    Dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: Optional[float] = Field(None, ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 1, "PhoneService": "No",
                "MultipleLines": "No phone service", "InternetService": "DSL",
                "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
                "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    }


class PredictionOutput(BaseModel):
    churn_prediction: int
    churn_label: str
    churn_probability: float
    threshold_used: float


def add_engineered_features(row: dict) -> dict:
    row = dict(row)
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    row["nb_services"] = sum(1 for c in service_cols if row.get(c) == "Yes")
    tenure = row.get("tenure", 0) or 0
    row["charges_par_mois_anciennete"] = row["MonthlyCharges"] / (tenure + 1)
    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6", "7-12", "13-24", "25-48", "49-72"]
    bucket = "49-72"
    for b, lab in zip(bins[1:], labels):
        if tenure <= b:
            bucket = lab
            break
    row["tenure_bucket"] = bucket
    if row.get("TotalCharges") is None:
        row["TotalCharges"] = row["MonthlyCharges"] * (tenure if tenure > 0 else 1)
    return row


@app.get("/health")
def health():
    model_loaded = os.path.exists(MODEL_PATH)
    return {
        "status": "ok" if model_loaded else "degraded",
        "version": APP_VERSION,
        "model_loaded": model_loaded,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    model = get_model()
    meta = get_metadata()
    threshold = meta.get("decision_threshold", 0.5)

    row = add_engineered_features(customer.model_dump())
    X = pd.DataFrame([row])

    try:
        proba = float(model.predict_proba(X)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Erreur de prédiction: {e}")

    pred = int(proba >= threshold)
    return PredictionOutput(
        churn_prediction=pred,
        churn_label="Yes" if pred == 1 else "No",
        churn_probability=round(proba, 4),
        threshold_used=threshold,
    )


@app.get("/model-info")
def model_info():
    meta = get_metadata()
    return meta
