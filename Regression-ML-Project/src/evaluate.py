"""Evaluate the saved model. The test set is scored here, once, for reporting.

Writes reports/model_results.csv and the figures in reports/figures/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

from preprocessing import FEATURES, FIGURES_DIR, MODEL_PATH, RANDOM_STATE, RESULTS_PATH, load_clean, split_data
from train import TUNED_KEYS, build_model

S = 1e5  # model units -> dollars
BLUE, RED = "#4C78A8", "#E45756"


def metrics(y, p):
    mse = mean_squared_error(y, p)
    return {"R2": r2_score(y, p), "RMSE": np.sqrt(mse) * S, "MAE": mean_absolute_error(y, p) * S, "MSE": mse}


def bootstrap_ci(y, p, n_boot=2000):
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    vals = pd.DataFrame([metrics(y[i], p[i]) for i in idx])
    return {c: tuple(np.percentile(vals[c], [2.5, 97.5])) for c in vals}, vals


def cv_table(params, X, y, folds=5):
    res = cross_validate(build_model(params), X, y, cv=KFold(folds, shuffle=True, random_state=RANDOM_STATE),
                         scoring={"R2": "r2", "RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error"})
    out = {"R2": res["test_R2"], "RMSE": -res["test_RMSE"] * S, "MAE": -res["test_MAE"] * S}
    h = {k: stats.t.ppf(0.975, folds - 1) * v.std(ddof=1) / np.sqrt(folds) for k, v in out.items()}
    return {k: (v.mean(), v.mean() - h[k], v.mean() + h[k]) for k, v in out.items()}


def figures(y, p, bs, model, X_test, y_test):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    r = y - p
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(y * S, p * S, s=4, alpha=0.3, color=BLUE); ax[0].plot([0, 5e5], [0, 5e5], color=RED, ls="--")
    ax[0].set_xlabel("Actual price ($)"); ax[0].set_ylabel("Predicted price ($)"); ax[0].set_title("Actual vs predicted (test set)")
    ax[1].scatter(p * S, r * S, s=4, alpha=0.3, color=BLUE); ax[1].axhline(0, color=RED, ls="--")
    ax[1].set_xlabel("Predicted price ($)"); ax[1].set_ylabel("Residual ($)"); ax[1].set_title("Residuals vs predicted")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=140); plt.close(fig)

    bands = pd.cut(y, [0, 1, 2, 3, 4, 5.1], labels=["<100k", "100-200k", "200-300k", "300-400k", "400k+"])
    g = pd.DataFrame({"abs": np.abs(r) * S, "res": r * S}).groupby(bands, observed=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].hist(r * S, bins=60, color=BLUE); ax[0].axvline(0, color=RED, ls="--"); ax[0].set_title("Residual distribution"); ax[0].set_xlabel("Residual ($)")
    x = np.arange(len(g)); ax[1].bar(x - 0.2, g["abs"].mean(), 0.4, color=BLUE, label="MAE"); ax[1].bar(x + 0.2, g["res"].mean(), 0.4, color=RED, label="Mean error (bias)")
    ax[1].set_xticks(x); ax[1].set_xticklabels(g["abs"].mean().index); ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_title("Error by actual price band"); ax[1].legend(frameon=False)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "error_by_price_band.png", dpi=140); plt.close(fig)

    pi = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, xerr=pd.Series(pi.importances_std, index=FEATURES)[imp.index], color=BLUE)
    ax.set_xlabel("Drop in R2 when the column is shuffled"); ax.set_title("Permutation importance (original columns, test set)")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (c, k, lab) in zip(ax, [("R2", 1, "R2"), ("RMSE", 1, "RMSE ($)"), ("MAE", 1, "MAE ($)")]):
        lo, hi = np.percentile(bs[c], [2.5, 97.5]); a.hist(bs[c], bins=40, color=BLUE)
        a.axvline(lo, color=RED, ls="--"); a.axvline(hi, color=RED, ls="--"); a.set_title(f"{lab}: 95% CI [{lo:,.3f}, {hi:,.3f}]")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "bootstrap_ci.png", dpi=140); plt.close(fig)
    return pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)


def main():
    model = joblib.load(MODEL_PATH)
    X_train, X_test, y_train, y_test = split_data(load_clean())
    rf = model.named_steps["rf"]
    tuned = {k: rf.get_params()[k] for k in TUNED_KEYS}
    rows = []

    def add(section, metric, value, lo=None, hi=None, unit=""):
        rows.append({"section": section, "metric": metric, "value": value, "ci_low": lo, "ci_high": hi, "unit": unit})

    for k, v in {"n_rows": len(X_train) + len(X_test), "n_train": len(X_train), "n_test": len(X_test), "n_features": len(FEATURES)}.items():
        add("data", k, v)
    for k, v in {**tuned, "bootstrap": rf.bootstrap, "criterion": rf.criterion, "random_state": rf.random_state}.items():
        add("hyperparameter", k, v)
    info = getattr(model, "tuning_info", {})
    add("tuning", "sampler", info.get("sampler", "")); add("tuning", "n_trials", info.get("n_trials", ""))
    add("tuning", "best_trial", info.get("best_trial", ""))
    add("tuning", "best_3fold_cv_rmse", info.get("best_cv_rmse", 0) * S, unit="USD")

    unit = {"R2": "", "RMSE": "USD", "MAE": "USD", "MSE": "(100k USD)^2"}
    for name, params in [("cv_5fold_default_settings", None), ("cv_5fold_tuned_settings", tuned)]:
        for m, (v, lo, hi) in cv_table(params, X_train, y_train).items():
            add(name, m, v, lo, hi, unit[m])
    for m, v in metrics(y_train.to_numpy(), model.predict(X_train)).items():
        add("train", m, v, unit=unit[m])
    for m, v in metrics(y_train.to_numpy(), rf.oob_prediction_).items():
        add("out_of_bag", m, v, unit=unit[m])

    y = y_test.to_numpy(); p = model.predict(X_test)  # the one evaluation on the test set
    est = metrics(y, p); ci, bs = bootstrap_ci(y, p)
    for m in est:
        add("test", m, est[m], *ci[m], unit[m])
    imp = figures(y, p, bs, model, X_test, y_test)
    for k, v in imp.items():
        add("permutation_importance_test", k, v, unit="drop in R2")
    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
