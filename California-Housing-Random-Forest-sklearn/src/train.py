"""Train the random forest and save it to models/random_forest.pkl."""
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from preprocessing import MODEL_PATH, build_preprocessor, load_data, split_data

# Update these from notebooks/06_hyperparameter_tuning.ipynb
PARAMS = {"n_estimators": 150, "min_samples_leaf": 2, "max_features": 0.5, "max_depth": 20}


def build_model(**params):
    return Pipeline([
        ("prep", build_preprocessor()),
        ("rf", RandomForestRegressor(random_state=42, n_jobs=-1, **{**PARAMS, **params})),
    ])


def evaluate(model, X, y):
    pred = model.predict(X)
    return {"R2": r2_score(y, pred), "MAE": mean_absolute_error(y, pred),
            "RMSE": root_mean_squared_error(y, pred)}


def save_model(model, path=MODEL_PATH):
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def main():
    X_train, X_test, y_train, y_test = split_data(load_data())
    model = build_model().fit(X_train, y_train)
    print({k: round(v, 3) for k, v in evaluate(model, X_test, y_test).items()})
    save_model(model)
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
