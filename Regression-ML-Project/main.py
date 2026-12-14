"""Run the whole pipeline: clean -> tune (Optuna) -> train -> evaluate -> save.

    python main.py                # 30 Optuna trials
    python main.py --trials 100   # more thorough search
"""
import argparse

from src.evaluate import evaluate_model
from src.train import run_training


def main():
    p = argparse.ArgumentParser(description="California housing price regression")
    p.add_argument("--trials", type=int, default=30, help="number of Optuna trials")
    p.add_argument("--cv", type=int, default=3, help="CV folds inside each trial")
    a = p.parse_args()

    pipe, X_tr, X_te, y_tr, y_te, study = run_training(a.trials, a.cv)
    evaluate_model(pipe, X_tr, X_te, y_tr, y_te, study)
    print("Done. Model saved to models/regression_model.pkl")


if __name__ == "__main__":
    main()
