# California Housing - Random Forest Regression (scikit-learn version)

Predicts `price` (the `MedHouseVal` column, renamed on load), in units of $100,000.
Data: 20,640 districts, 8 numeric features, 1990 California census.

## Setup
    pip install -r requirements.txt

## Usage
    python src/train.py              # train and save models/random_forest.pkl
    python src/predict.py            # predict one example row
    python src/predict.py file.csv   # predict every row of a CSV

Run the notebooks in order, 01 to 06, from the `notebooks/` folder.

## Results (20% test set, saved tuned model)
R2 0.811, MAE 0.322, RMSE 0.498 (initial model: R2 0.806, MAE 0.327, RMSE 0.505)

## Limitations
- Prices reflect 1990 and are capped at about 5.0 ($500,000).
- Only load pickle files you trust, with the scikit-learn version in `requirements.txt`.
