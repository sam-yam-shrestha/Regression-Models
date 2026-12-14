"""Model evaluation: metrics + diagnostic figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing import ROOT

FIG_DIR = ROOT / "reports" / "figures"
RESULTS_PATH = ROOT / "reports" / "model_results.csv"


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def evaluate_model(pipe, X_train, X_test, y_train, y_test, study=None) -> pd.DataFrame:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pred_tr, pred_te = pipe.predict(X_train), pipe.predict(X_test)

    results = pd.DataFrame(
        [regression_metrics(y_train, pred_tr), regression_metrics(y_test, pred_te)],
        index=["train", "test"],
    ).round(4)
    results.index.name = "split"
    if study is not None:
        results["best_cv_rmse"] = [np.nan, round(study.best_value, 2)]
    results.to_csv(RESULTS_PATH)

    # 1. Actual vs predicted
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred_te, alpha=0.3, s=8)
    lim = [y_test.min(), y_test.max()]
    ax.plot(lim, lim, "r--", label="perfect prediction")
    ax.set(xlabel="Actual median house value", ylabel="Predicted", title="Actual vs predicted (test)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=130); plt.close(fig)

    # 2. Residuals
    resid = y_test - pred_te
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(resid, bins=60, color="steelblue")
    ax.axvline(0, color="r", ls="--")
    ax.set(title="Residual distribution (test)", xlabel="Actual - predicted")
    fig.tight_layout(); fig.savefig(FIG_DIR / "residuals.png", dpi=130); plt.close(fig)

    # 3. Feature importance
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["rf"].feature_importances_, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="seagreen")
    ax.set(title="Random Forest feature importance"); fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=130); plt.close(fig)

    # 4. Optuna history
    if study is not None:
        vals = [t.value for t in study.trials if t.value is not None]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(vals, "o-", alpha=0.6, label="trial RMSE")
        ax.plot(np.minimum.accumulate(vals), "r-", label="best so far")
        ax.set(xlabel="Trial", ylabel="CV RMSE", title="Optuna optimisation history"); ax.legend()
        fig.tight_layout(); fig.savefig(FIG_DIR / "optuna_history.png", dpi=130); plt.close(fig)

    print(results)
    return results
