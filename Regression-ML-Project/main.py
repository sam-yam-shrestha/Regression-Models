"""Run the whole project: clean the data, tune and train with Optuna, evaluate.

Usage: python main.py [--trials N] [--skip-train]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import evaluate
import preprocessing
import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=train.N_TRIALS, help="number of Optuna trials")
    ap.add_argument("--skip-train", action="store_true", help="reuse the saved model and only evaluate")
    args = ap.parse_args()

    df = preprocessing.clean_data()
    print(f"1/3 Cleaned data: {len(df):,} rows -> {preprocessing.CLEAN_PATH}")
    if not args.skip_train:
        print("2/3 Tuning with Optuna and training ...")
        train.train_and_save(args.trials)
    print("3/3 Evaluating ...")
    evaluate.main()


if __name__ == "__main__":
    main()
