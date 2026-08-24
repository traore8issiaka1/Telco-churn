import sys; sys.path.insert(0, 'src')
from data_prep import *
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import optuna, numpy as np, joblib, time

optuna.logging.set_verbosity(optuna.logging.WARNING)

df = load_raw()
df = add_engineered_features(df)
X, y = get_feature_target(df)
X = X[ALL_NUM_COLS + ALL_CAT_COLS]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pre = build_preprocessor(ALL_NUM_COLS, ALL_CAT_COLS)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def objective(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 400, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 25),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 15),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]),
        class_weight=trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample", None]),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
        random_state=42,
        n_jobs=2,
    )
    clf = RandomForestClassifier(**params)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
    return scores.mean()

t0=time.time()
study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
study.optimize(objective, n_trials=50, show_progress_bar=False, timeout=600)
print("Temps:", time.time()-t0, "s")
print("N trials done:", len(study.trials))
print("Best F1 (CV):", study.best_value)
print("Best params:", study.best_params)

joblib.dump(study, "model/optuna_study_rf.joblib")

importances = optuna.importance.get_param_importances(study)
print("\nImportance des hyperparametres:")
for k,v in importances.items():
    print(f"  {k}: {v:.3f}")
