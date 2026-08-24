"""
Chargement et préparation des données Telco Customer Churn.
Toutes les transformations APPRISES (imputation, encodage, scaling) sont
définies ici sous forme de sklearn Pipeline / ColumnTransformer, afin
qu'elles soient toujours fit() sur le train uniquement (pas de fuite).
"""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

RAW_PATH = "data/Telco-Customer-Churn.csv"

BASE_NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
BASE_CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

ENGINEERED_NUM_COLS = ["nb_services", "charges_par_mois_anciennete"]
ENGINEERED_CAT_COLS = ["tenure_bucket"]


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Charge le CSV brut. TotalCharges est lu en texte car il contient des
    chaines vides ('') pour les 11 clients avec tenure=0 (nouveaux clients)."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering NON appris (règles fixes, pas de statistique apprise
    sur les données -> peut être appliqué avant ou après le split sans fuite).
    Les features qui APPRENNENT des statistiques (ex. target encoding) devraient
    être placées dans le ColumnTransformer, fit sur le train uniquement.
    """
    df = df.copy()

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["nb_services"] = (df[service_cols] == "Yes").sum(axis=1)

    # ratio charges mensuelles / ancienneté (evite division par 0 pour tenure=0)
    df["charges_par_mois_anciennete"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6", "7-12", "13-24", "25-48", "49-72"]
    df["tenure_bucket"] = pd.cut(df["tenure"], bins=bins, labels=labels).astype(str)

    return df


def get_feature_target(df: pd.DataFrame):
    df = df.drop(columns=["customerID"])
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])
    return X, y


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """ColumnTransformer: toutes les statistiques (médiane, mode, modalités
    one-hot) sont apprises via fit(), qui ne doit être appelé que sur le train."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


ALL_NUM_COLS = BASE_NUM_COLS + ENGINEERED_NUM_COLS
ALL_CAT_COLS = BASE_CAT_COLS + ENGINEERED_CAT_COLS
