"""Hyperparameter search with Optuna (random sampler) and final training. The only place the model is saved.

Search: Optuna RandomSampler (seed 42), 40 trials. Each trial is scored by 3-fold cross-validated RMSE on the
TRAINING set only. The forest always uses bootstrap sampling (bootstrap=True); the share of rows drawn for each
tree (max_samples) is one of the searched settings. No other tuner is used.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from preprocessing import (FIGURES_DIR, MODEL_PATH, RANDOM_STATE, build_preprocessor, load_clean, split_data)

N_TRIALS = 40
CV_FOLDS = 3
TUNED_KEYS = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "max_samples"]


def build_model(params=None, oob=False, engineered=None):
    """Pipeline: preprocessing + random forest (bootstrap sampling on). params: tuned settings or None for defaults."""
    rf = RandomForestRegressor(bootstrap=True, oob_score=oob, random_state=RANDOM_STATE, n_jobs=-1, **(params or {}))
    return Pipeline([("prep", build_preprocessor(engineered)), ("rf", rf)])


def suggest_params(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 8, 40),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        "max_samples": trial.suggest_float("max_samples", 0.5, 1.0),  # share of rows in each tree's bootstrap sample
    }


def run_study(X_train, y_train, n_trials=N_TRIALS):
    cv = KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        scores = cross_val_score(build_model(suggest_params(trial)), X_train, y_train, cv=cv,
                                 scoring="neg_root_mean_squared_error")
        return -scores.mean()  # RMSE in units of $100,000, minimised

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.RandomSampler(seed=RANDOM_STATE),
                                study_name="random_forest")
    study.optimize(objective, n_trials=n_trials)
    return study


def plot_history(study, path=None):
    t = study.trials_dataframe()
    t = t[t.state == "COMPLETE"]
    rmse = t.value * 1e5
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(t.number, rmse, s=22, color="#4C78A8")
    ax[0].plot(t.number, rmse.cummin(), color="#E45756", label="best so far")
    ax[0].set_xlabel("Trial"); ax[0].set_ylabel("3-fold CV RMSE ($)"); ax[0].set_title("Optuna random search"); ax[0].legend(frameon=False)
    ax[1].scatter(t.params_max_features, rmse, s=22, color="#4C78A8")
    ax[1].set_xlabel("max_features"); ax[1].set_ylabel("3-fold CV RMSE ($)"); ax[1].set_title("max_features vs error")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = path or FIGURES_DIR / "optuna_history.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140); plt.close(fig)


def save_model(model, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def train_and_save(n_trials=N_TRIALS, verbose=True):
    """Tune with Optuna on the training set, refit the best settings on all training rows, save the model."""
    X_train, _, y_train, _ = split_data(load_clean())  # the test set is not used here
    study = run_study(X_train, y_train, n_trials)
    model = build_model(study.best_params, oob=True).fit(X_train, y_train)
    model.tuning_info = {"sampler": "Optuna RandomSampler", "n_trials": n_trials, "cv_folds": CV_FOLDS,
                         "best_trial": study.best_trial.number, "best_cv_rmse": study.best_value}
    save_model(model)
    plot_history(study)
    if verbose:
        print(f"Best trial {study.best_trial.number}: CV RMSE ${study.best_value * 1e5:,.0f}")
        print(study.best_params)
        print(f"Saved model to {MODEL_PATH}")
    return study, model


if __name__ == "__main__":
    train_and_save()
