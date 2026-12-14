"""Paths, data loading, cleaning, feature engineering, train/test split and the preprocessing pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "dataset.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"
MODEL_PATH = ROOT / "models" / "regression_model.pkl"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_PATH = ROOT / "reports" / "model_results.csv"

RAW_TARGET = "MedHouseVal"
TARGET = "price"  # in units of $100,000
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
            "AveOccup", "Latitude", "Longitude"]
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Engineered features (row-wise formulas only: nothing is learned from the data, so nothing can leak).
CITY_CENTRES = {"Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42),
                "San Diego": (32.72, -117.16), "San Jose": (37.34, -121.89), "Sacramento": (38.58, -121.49)}
ENGINEERED_ALL = ["bedroom_ratio", "rooms_per_person", "dist_nearest_city_km"]
ENGINEERED_USED = ["bedroom_ratio", "rooms_per_person", "dist_nearest_city_km"]  # adopted by the rule in notebooks/04_feature_engineering.ipynb


def load_raw():
    return pd.read_csv(RAW_PATH)


def clean_data(df=None, save=True):
    """Rename the target, drop duplicate rows and rows without a target, check the columns.

    Missing FEATURE values are NOT filled here: imputation happens inside the model pipeline so that its
    statistics come from the training rows only.
    """
    df = load_raw() if df is None else df.copy()
    df = df.rename(columns={RAW_TARGET: TARGET})
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[FEATURES + [TARGET]].drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
    if save:
        CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_PATH, index=False)
    return df


def load_clean():
    return pd.read_csv(CLEAN_PATH) if CLEAN_PATH.exists() else clean_data()


def add_features(X, which=()):
    X = X.copy()
    if "bedroom_ratio" in which:
        X["bedroom_ratio"] = X["AveBedrms"] / X["AveRooms"]
    if "rooms_per_person" in which:
        X["rooms_per_person"] = X["AveRooms"] / X["AveOccup"]
    if "dist_nearest_city_km" in which:
        d = []
        for lat0, lon0 in CITY_CENTRES.values():
            dy = (X["Latitude"] - lat0) * 110.57
            dx = (X["Longitude"] - lon0) * 111.32 * np.cos(np.radians(lat0))
            d.append(np.sqrt(dx ** 2 + dy ** 2))
        X["dist_nearest_city_km"] = np.min(d, axis=0)
    return X


def build_preprocessor(engineered=None):
    """Optional engineered features, then median imputation (fitted on training rows only)."""
    which = tuple(ENGINEERED_USED if engineered is None else engineered)
    steps = []
    if which:
        steps.append(("features", FunctionTransformer(add_features, kw_args={"which": which})))
    steps.append(("impute", SimpleImputer(strategy="median")))
    return Pipeline(steps)


def split_data(df):
    """80/20 split with a fixed seed. The test set is used once, for the final evaluation."""
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=TEST_SIZE,
                                                        random_state=RANDOM_STATE)
    assert not set(X_train.index) & set(X_test.index), "train/test overlap"
    return X_train, X_test, y_train, y_test
