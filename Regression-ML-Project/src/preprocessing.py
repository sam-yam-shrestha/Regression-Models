"""Data loading, cleaning, feature engineering and the sklearn preprocessing pipeline.

Everything that touches the raw data lives here so that training and
prediction use *exactly* the same transformations.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "dataset.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"

TARGET = "median_house_value"
CATEGORICAL = ["ocean_proximity"]
RANDOM_STATE = 42


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning that is safe to do before the train/test split.

    Missing values are NOT imputed here: imputing with statistics computed on
    the full dataset would leak test information. Imputation happens inside
    the model pipeline instead (fit on training data only).
    """
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    df = df.drop_duplicates().reset_index(drop=True)
    df["ocean_proximity"] = df["ocean_proximity"].str.strip().str.upper()
    df = df.dropna(subset=[TARGET])  # a row without a label is useless
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain features: block-level totals are far more useful as per-household ratios."""
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df.replace([np.inf, -np.inf], np.nan)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Median-impute numeric columns, one-hot encode categorical columns."""
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )


def prepare_xy(df: pd.DataFrame):
    """Clean -> engineer features -> split into X, y."""
    df = add_features(clean_data(df))
    return df.drop(columns=[TARGET]), df[TARGET]


def split_data(X, y, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)
