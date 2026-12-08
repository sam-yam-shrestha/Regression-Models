"""Data loading, splitting and preprocessing."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_PATH = ROOT / "models" / "random_forest.pkl"
TARGET = "price"
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
            "AveOccup", "Latitude", "Longitude"]


def load_data(path=DATA_PATH):
    """Load the CSV and rename the target column to `price`."""
    return pd.read_csv(path).rename(columns={"MedHouseVal": TARGET})


def split_data(df):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_preprocessor():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), FEATURES),
    ])
