"""Predict house prices with the saved model. Usage: python src/predict.py [input.csv]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from preprocessing import FEATURES, MODEL_PATH  # the module must be importable: the model's pipeline refers to it

EXAMPLE = {"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02,
           "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}


def predict(df):
    """Prices in dollars. df needs the 8 raw feature columns."""
    model = joblib.load(MODEL_PATH)
    return model.predict(df[FEATURES]) * 100_000


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else pd.DataFrame([EXAMPLE])
    for price in predict(data):
        print(f"Predicted price: ${price:,.0f}")
