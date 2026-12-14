"""Hyperparameter tuning (Optuna) and final training of the Random Forest."""
import json

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    CLEAN_PATH, RANDOM_STATE, ROOT, TARGET, build_preprocessor, clean_data,
    load_raw, prepare_xy, split_data,
)

MODEL_PATH = ROOT / "models" / "regression_model.pkl"
PARAMS_PATH = ROOT / "models" / "best_params.json"
TRIALS_PATH = ROOT / "reports" / "optuna_trials.csv"


def make_pipeline(X_train, **rf_params) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("rf", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **rf_params)),
        ]
    )


def objective(trial, X_train, y_train, cv_folds: int = 3) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": trial.suggest_int("max_depth", 8, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "max_samples": trial.suggest_float("max_samples", 0.5, 1.0),
    }
    pipe = make_pipeline(X_train, **params)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    # Optuna minimises RMSE (sklearn returns it negated, so flip the sign).
    scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                             scoring="neg_root_mean_squared_error")
    return -scores.mean()


def run_training(n_trials: int = 30, cv_folds: int = 3):
    """Full training flow. Returns (pipeline, X_train, X_test, y_train, y_test, study)."""
    raw = load_raw()
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_data(raw).to_csv(CLEAN_PATH, index=False)

    X, y = prepare_xy(raw)
    X_train, X_test, y_train, y_test = split_data(X, y)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(lambda t: objective(t, X_train, y_train, cv_folds), n_trials=n_trials,
                   show_progress_bar=False)
    print(f"Best CV RMSE: {study.best_value:,.0f}  params: {study.best_params}")

    # Refit the best configuration on the whole training set.
    pipe = make_pipeline(X_train, **study.best_params).fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    PARAMS_PATH.write_text(json.dumps(study.best_params, indent=2))
    study.trials_dataframe().to_csv(TRIALS_PATH, index=False)
    return pipe, X_train, X_test, y_train, y_test, study


if __name__ == "__main__":
    run_training()
