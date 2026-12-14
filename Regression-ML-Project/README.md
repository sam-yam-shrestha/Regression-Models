# California Housing Price Prediction (Random Forest Regression)

Predicts a California district's median house value (`price`, in units of $100,000) from 8 numeric features
(1990 census, 20,640 districts). One hyperparameter tuner is used: **Optuna** with its random sampler.
The forest uses **bootstrap sampling** (`bootstrap=True`).

## Project structure
```
Regression-ML-Project/
├── data/raw/dataset.csv              raw data (MedHouseVal target)
├── data/processed/cleaned_data.csv   cleaned data (target renamed to `price`)
├── notebooks/                        01 understanding, 02 cleaning, 03 EDA, 04 feature engineering, 05 model training
├── src/preprocessing.py              paths, cleaning, feature engineering, split, preprocessing pipeline
├── src/train.py                      Optuna search + final training; the only place the model is saved
├── src/evaluate.py                   scores the model (test set once), writes reports/
├── src/predict.py                    predictions from the saved model
├── models/regression_model.pkl       trained pipeline (about 120 MB; created by main.py, git-ignored)
├── reports/figures/                  charts
├── reports/model_results.csv         all results (metrics, confidence intervals, hyperparameters)
├── main.py                           runs clean -> train -> evaluate
├── requirements.txt
└── .gitignore
```

## How to run
    pip install -r requirements.txt
    python main.py                 # clean, tune + train (about 5 min), evaluate
    python main.py --skip-train    # evaluate the saved model only
    python src/predict.py          # predict one example, or: python src/predict.py file.csv

## Tools used
| Tool | Version | Used for |
|---|---|---|
| Python | 3.13 | Language |
| pandas | 3.0.5 | Loading, cleaning, tables |
| NumPy | 2.5.3 | Numerics, bootstrap resampling |
| scikit-learn | 1.9.1 | `RandomForestRegressor`, `Pipeline`, `SimpleImputer`, `FunctionTransformer`, `train_test_split`, `KFold`, `cross_val_score`, `cross_validate`, `permutation_importance`, metrics |
| Optuna | 5.1.0 | Hyperparameter search (`RandomSampler`, the only tuner) |
| SciPy | 1.18.1 | t-based confidence intervals for cross-validation |
| joblib | 1.6.0 | Saving and loading the model (.pkl) |
| Matplotlib | 3.11.2 | All charts |
| Jupyter (nbformat, nbconvert) | - | Notebooks, run end to end |

## Method
- **Split:** 80% train (16,512), 20% test (4,128), seed 42. The test set is used once, in `evaluate.py`.
- **Cleaning:** rename target, drop duplicates (0) and rows without a target (0). Capped prices (4.8% at $500,000) and outliers are kept.
- **Preprocessing:** median imputation inside the pipeline (fitted on training rows only; nothing is missing in this data).
- **Feature engineering:** three row-wise features (`bedroom_ratio`, `rooms_per_person`, `dist_nearest_city_km`). Adopted by a rule fixed in advance (best 5-fold CV on training rows, better in at least 4 of 5 folds). Almost all of the gain comes from the distance feature; the five city centres were chosen by hand.
- **Tuning:** Optuna `RandomSampler` (seed 42), 40 trials, each scored by 3-fold CV RMSE on the training set only. Search space: n_estimators 100-300, max_depth 8-40, min_samples_split 2-12, min_samples_leaf 1-8, max_features 0.2-1.0, max_samples 0.5-1.0 (share of rows in each bootstrap sample). Best trial: 32 (CV RMSE $49,371).

## Final hyperparameters
| Hyperparameter | Value | How set |
|---|---|---|
| n_estimators | 300 | Optuna |
| max_depth | 28 | Optuna |
| min_samples_split | 5 | Optuna |
| min_samples_leaf | 3 | Optuna |
| max_features | 0.781 | Optuna |
| max_samples | 0.949 | Optuna |
| bootstrap | True | Fixed |
| criterion | squared_error | Default |
| random_state | 42 | Fixed |

## Results
| Measure | Test set (n = 4,128) | 95% bootstrap CI (test) | Out-of-bag | 5-fold CV, tuned | 5-fold CV, default | Train |
|---|---|---|---|---|---|---|
| R² | **0.825** | 0.809 to 0.840 | 0.828 | 0.822 | 0.819 | 0.944 |
| RMSE | **$47,938** | $45,692 to $50,093 | $47,983 | $48,769 | $49,213 | $27,333 |
| MAE | **$30,697** | $29,510 to $31,812 | $30,967 | $31,659 | $31,832 | $16,721 |
| MSE (units of $100k, squared) | 0.2298 | 0.2088 to 0.2509 | 0.2302 | n/a | n/a | 0.0747 |

Permutation importance (drop in test R², original columns): MedInc 0.519, Latitude 0.373, Longitude 0.343, AveOccup 0.195, AveRooms 0.059, HouseAge 0.040, AveBedrms 0.010, Population 0.004. These show predictive contribution, not causal effects.

Notes
- Train R² is optimistic for a forest; out-of-bag and test results agree closely.
- "CV, tuned" uses settings chosen on the same training rows, so it is slightly optimistic. Both CV columns include the engineered features.
- The CV intervals use only 5 folds and are approximate.

## Limitations
- 1990 prices, capped at $500,000, averaged by district: expensive districts are under-predicted; not current market values.
- Not tested: nested cross-validation of the tuning, prediction intervals, or other model types.
