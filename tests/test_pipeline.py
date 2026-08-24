"""
Tests du pipeline de prédiction du churn (Mission 5).
Lancer avec: pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import joblib
import pandas as pd
import numpy as np
import pytest

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "churn_pipeline.joblib")

SAMPLE_ROW = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
    "nb_services": 1, "charges_par_mois_anciennete": 14.925, "tenure_bucket": "0-6",
}


@pytest.fixture(scope="module")
def model():
    assert os.path.exists(MODEL_PATH), "Le pipeline entraîné doit être présent (model/churn_pipeline.joblib)"
    return joblib.load(MODEL_PATH)


def test_model_loads(model):
    assert model is not None


def test_output_shape(model):
    X = pd.DataFrame([SAMPLE_ROW])
    pred = model.predict(X)
    assert pred.shape == (1,)


def test_probabilities_in_range(model):
    X = pd.DataFrame([SAMPLE_ROW] * 5)
    proba = model.predict_proba(X)
    assert proba.shape == (5, 2)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_handles_missing_values(model):
    row = dict(SAMPLE_ROW)
    row["TotalCharges"] = None
    row["OnlineSecurity"] = None
    X = pd.DataFrame([row])
    # ne doit pas lever d'exception grâce à l'imputation dans le pipeline
    proba = model.predict_proba(X)
    assert proba.shape == (1, 2)


def test_expected_features_present(model):
    # Le modèle final est un CalibratedClassifierCV enveloppant le Pipeline
    # (estimator initial, avant calibration croisée).
    base_pipe = model.estimator if hasattr(model, "estimator") else model
    pre = base_pipe.named_steps["pre"]
    num_cols, cat_cols = [], []
    for name, trans, cols in pre.transformers:
        if name == "num":
            num_cols = list(cols)
        elif name == "cat":
            cat_cols = list(cols)
    expected = set(num_cols) | set(cat_cols)
    assert expected.issubset(set(SAMPLE_ROW.keys())), f"Colonnes manquantes: {expected - set(SAMPLE_ROW.keys())}"


def test_performance_on_reference_set(model):
    """Vérifie que la performance sur un mini jeu de référence reste correcte."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from data_prep import load_raw, add_engineered_features, get_feature_target, ALL_NUM_COLS, ALL_CAT_COLS
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score

    df = load_raw(os.path.join(os.path.dirname(__file__), "..", "data", "Telco-Customer-Churn.csv"))
    df = add_engineered_features(df)
    X, y = get_feature_target(df)
    X = X[ALL_NUM_COLS + ALL_CAT_COLS]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # mini jeu de référence: 200 premiers exemples du test set
    X_ref, y_ref = X_test.iloc[:200], y_test.iloc[:200]
    pred = model.predict(X_ref)
    score = f1_score(y_ref, pred)
    assert score > 0.40, f"F1 trop bas sur le jeu de référence: {score:.3f}"
