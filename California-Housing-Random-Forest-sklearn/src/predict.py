"""Predict house prices. Usage: python src/predict.py [input.csv]"""
import pickle
import sys

import pandas as pd

from preprocessing import FEATURES, MODEL_PATH

EXAMPLE = {"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02,
           "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}


def predict(df):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model.predict(df[FEATURES])


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else pd.DataFrame([EXAMPLE])
    for price in predict(data):
        print(f"Predicted price: ${price * 100_000:,.0f}")
