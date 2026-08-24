# Prédiction du Churn Client — Telco Customer Churn

Projet final (capstone) — Module Supervised Learning, Master IA.
Prédit la probabilité de résiliation (churn) d'un client télécom, afin de cibler une campagne de rétention.

## 1. Problème

- **Dataset** : Telco Customer Churn (IBM Sample), ~7 043 clients, 20 features (démographie, services souscrits, contrat, facturation).
- **Tâche** : classification binaire (`Churn`: Yes/No).
- **Objectif métier** : identifier les clients à risque pour une offre de rétention ciblée, en tenant compte du fait qu'un churner manqué (faux négatif) coûte bien plus cher qu'une offre envoyée à tort (faux positif).
- **Déséquilibre** : ~26,5 % de churn (modéré).

Voir `reports/rapport_final.pdf` pour le cadrage complet (Mission 0), l'analyse exploratoire (Mission 1) et la démarche détaillée.

## 2. Modèle

- **Algorithme final** : `RandomForestClassifier` optimisé (Optuna, 50 essais, 7 hyperparamètres), encapsulé dans un `Pipeline` scikit-learn (imputation + encodage + scaling → modèle), puis calibré (`CalibratedClassifierCV`, méthode isotonique).
- **Performance (test, seuil métier = 0.10)** : F1 = 0.548, Recall = 0.968, ROC-AUC = 0.845.
- **Seuil de décision** : 0.10, optimisé pour minimiser le coût métier (FN = 380 €, FP = 30 €) plutôt que fixé arbitrairement à 0.5.
- Détails complets : `model/model_card.md`.

## 3. Structure du dépôt

```
.
├── data/                    # Dataset brut (CSV)
├── notebooks/
│   └── churn_analysis.ipynb # EDA + pipeline + benchmark + tuning + SHAP (Missions 0-4), exécuté
├── src/
│   ├── data_prep.py         # Chargement, feature engineering, ColumnTransformer
│   └── tune_rf.py           # Script de tuning Optuna (Random Forest)
├── model/
│   ├── churn_pipeline.joblib      # Pipeline final sérialisé (calibré)
│   ├── model_metadata.json        # Métadonnées (features, hyperparamètres, perf)
│   ├── model_card.md              # Model card
│   └── shap_importance.csv
├── api/
│   └── main.py               # API FastAPI (/health, /predict, /model-info)
├── tests/
│   ├── test_pipeline.py      # Tests du pipeline ML (pytest)
│   └── test_api.py           # Tests de l'API (pytest + TestClient)
├── figures/                  # Graphiques générés (EDA, SHAP, calibration, seuil)
├── reports/
│   └── rapport_final.pdf     # Rapport complet (≤12 pages)
└── requirements.txt
```

## 4. Installation

```bash
python -m venv venv-churn
venv-churn\Scripts\activate
pip install -r requirements.txt
```

## 5. Lancer le notebook

```bash
jupyter notebook notebooks/churn_analysis.ipynb
```

Le notebook est entièrement ré-exécutable de bout en bout (`random_state=42` fixé partout).

## 6. Lancer les tests

```bash
pytest tests/ -v
```

11 tests (pipeline + API) doivent passer.

## 7. Lancer l'API

```bash
uvicorn api.main:app --reload --port 8000
```

### Exemples curl

**Health check**
```bash
curl -s http://localhost:8000/health
# {"status":"ok","version":"1.0.0","model_loaded":true}
```

**Prédiction**
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
# {"churn_prediction":1,"churn_label":"Yes","churn_probability":0.6127,"threshold_used":0.1}
```

**Métadonnées du modèle**
```bash
curl -s http://localhost:8000/model-info
```

La documentation interactive (Swagger) est disponible sur `http://localhost:8000/docs` une fois le serveur lancé.

## 8. Monitoring en production (plan, Mission 5)

Trois types de dérive à surveiller :
- **Data drift** : distribution des features en entrée s'écarte de celle du train (ex. changement de mix de contrats). Outil : [Evidently](https://www.evidentlyai.com/) (rapports de drift automatisés, tests statistiques par feature).
- **Concept drift** : la relation features → churn change dans le temps (ex. nouvelle offre concurrente qui change les raisons de résiliation). Se détecte en comparant la performance du modèle sur des labels réels collectés a posteriori (recall/F1 glissants).
- **Performance drift** : dégradation directe des métriques (F1, recall, calibration) sur les prédictions confrontées aux churns réels constatés un mois plus tard.

Recommandation : rapport Evidently hebdomadaire + ré-entraînement trimestriel ou dès qu'une dérive significative est détectée.

## 9. Intégrité académique

Toutes les analyses, figures et résultats de ce dépôt sont générés par exécution réelle du code sur le dataset fourni (aucune valeur inventée). Sources externes : voir `reports/rapport_final.pdf`.
