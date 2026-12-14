# California Housing – Random Forest Regression (Optuna-tuned)

Predicts **median house value** for California census blocks using a Random Forest whose
hyperparameters are tuned with **Optuna**.

## Quick start
```bash
pip install -r requirements.txt
python main.py --trials 30        # clean -> tune -> train -> evaluate -> save
python -m src.predict --demo      # try the saved model
python -m src.predict --input new_data.csv --output predictions.csv
```

## Results (test set, 20 % hold-out, 14 Optuna trials)
| Metric | Train | Test |
|---|---|---|
| RMSE | 26,464 | 48,973 |
| MAE | 17,629 | 32,198 |
| R² | 0.948 | 0.817 |

Full table: `reports/model_results.csv`. More trials (`--trials 50+`) usually narrows the
train/test gap a little. Note the target is capped at 500,001 in the source data, which limits accuracy on the most expensive blocks.

---

## What each part does (one-page guide)

| Path | Purpose |
|---|---|
| **`data/raw/dataset.csv`** | Original, untouched housing data (20,640 rows). Never edited – the single source of truth. |
| **`data/processed/cleaned_data.csv`** | Output of cleaning: duplicates removed, text normalised. Written by notebook 02 / `train.py`. |
| **`notebooks/01_data_understanding.ipynb`** | First look: shape, dtypes, summary stats, missing values, categories. |
| **`notebooks/02_data_cleaning.ipynb`** | Applies `clean_data()` and saves the cleaned CSV. |
| **`notebooks/03_eda.ipynb`** | Distributions, correlations, price map, price by ocean proximity; saves plots to `reports/figures/`. |
| **`notebooks/04_feature_engineering.ipynb`** | Builds and checks ratio features (rooms/household etc.), shows the train/test split and encoded shape. |
| **`notebooks/05_model_training.ipynb`** | Runs Optuna tuning + training + evaluation interactively (few trials, for demonstration). |
| **`src/preprocessing.py`** | Shared data logic: load, clean, add features, impute + one-hot encode (`ColumnTransformer`), train/test split. Used by training *and* prediction so both are identical. |
| **`src/train.py`** | Optuna study (TPE sampler, 3-fold CV, minimises RMSE) over `n_estimators`, `max_depth`, `min_samples_split/leaf`, `max_features`, `max_samples`; refits the best model on the training set; saves the pipeline. |
| **`src/evaluate.py`** | Computes RMSE / MAE / R² / MAPE and saves plots: actual-vs-predicted, residuals, feature importance, Optuna history. Writes `model_results.csv`. |
| **`src/predict.py`** | Loads the saved pipeline and predicts for a CSV or a demo house (CLI). |
| **`models/regression_model.pkl`** | Saved sklearn `Pipeline` (preprocessing + Random Forest) – ready to predict on raw-format rows. `best_params.json` holds the tuned parameters. |
| **`reports/model_results.csv`** | Train/test metrics and best CV score. |
| **`reports/figures/`** | All generated charts (EDA + model diagnostics). `optuna_trials.csv` logs every trial. |
| **`main.py`** | One-command entry point that runs the whole pipeline. |
| **`requirements.txt`** | Python dependencies. |
| **`.gitignore`** | Keeps caches, virtual envs and notebook checkpoints out of Git. |

## Design decisions
- **No data leakage:** missing `total_bedrooms` values are imputed *inside* the pipeline, so medians are learned from training data only; Optuna's CV only sees the training split, and the test set is used once for the final score.
- **Pipeline object:** saving preprocessing + model together means prediction can't drift from training.
- **Engineered features:** `rooms_per_household`, `bedrooms_per_room`, `population_per_household`.
- **Notebook 05 caveat:** it retrains with 3 trials and overwrites `models/` – rerun `python main.py` afterwards for the fully tuned model.
