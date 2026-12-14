"""Load the saved model and predict house values for new data.

Usage:
    python -m src.predict --input new_houses.csv --output predictions.csv
    python -m src.predict --demo
"""
import argparse

import joblib
import pandas as pd

from src.preprocessing import TARGET, add_features, clean_data
from src.train import MODEL_PATH


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict_df(df: pd.DataFrame, model=None) -> pd.Series:
    """`df` needs the original 9 feature columns (target column optional)."""
    model = model or load_model()
    df = df.copy()
    if TARGET not in df:          # clean_data expects a target column; add a dummy
        df[TARGET] = 0.0
    X = add_features(clean_data(df)).drop(columns=[TARGET])
    return pd.Series(model.predict(X), index=X.index, name="predicted_median_house_value")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="CSV with the raw feature columns")
    p.add_argument("--output", default="predictions.csv")
    p.add_argument("--demo", action="store_true", help="predict one example house")
    a = p.parse_args()

    if a.demo:
        df = pd.DataFrame([{
            "longitude": -122.23, "latitude": 37.88, "housing_median_age": 41,
            "total_rooms": 880, "total_bedrooms": 129, "population": 322,
            "households": 126, "median_income": 8.3252, "ocean_proximity": "NEAR BAY"}])
        print(f"Predicted median house value: ${predict_df(df).iloc[0]:,.0f}")
    elif a.input:
        preds = predict_df(pd.read_csv(a.input))
        preds.to_csv(a.output, index=False)
        print(f"Saved {len(preds)} predictions to {a.output}")
    else:
        p.error("provide --input FILE or --demo")


if __name__ == "__main__":
    main()
