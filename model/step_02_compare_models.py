"""Step 2. Evaluate the housing models on held-out records."""

import argparse

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold

from housing_data import (
    DATA_PATH,
    INPUT_COLUMNS,
    TARGET_COLUMN,
    read_historical_split,
    read_housing,
)
from step_03_train_model import train_bundle
from step_04_predict_price import predict_rows


def print_scores(name, actual, predicted):
    """Print percentage error, dollar errors, and the goodness of fit."""
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    mae = mean_absolute_error(actual, predicted)
    rmse = root_mean_squared_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    # RMSE gives larger misses more weight. An R² closer to 1 indicates a better fit.
    print(f"{name:<27} {mape:>7.2f}%  USD {mae:>9,.2f}  USD {rmse:>9,.2f}  {r2:>7.4f}")


def print_results(actual, predictions):
    print(f"\n{'Model':<27} {'MAPE':>8}  {'MAE':>13}  {'RMSE':>13}  {'R²':>7}")
    for name, predicted in predictions.items():
        print_scores(name, actual, predicted)


def predict_holdout(train, test, *, feature_set):
    bundle = train_bundle(train, feature_set=feature_set)
    return predict_rows(test.loc[:, list(INPUT_COLUMNS)], bundle)


def compare_historical_split(data):
    train, test = read_historical_split(data)
    print(f"Step 2 - Historical split: {len(train):,} train rows, {len(test):,} test rows.", flush=True)
    predictions = {
        "Training median baseline": np.full(len(test), train[TARGET_COLUMN].median()),
        "Previous five-model blend": predict_holdout(train, test, feature_set="legacy"),
        "Final two-model blend": predict_holdout(train, test, feature_set="local"),
    }
    print_results(test[TARGET_COLUMN].to_numpy(), predictions)


def cross_validate(data):
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    baseline = np.empty(len(data))
    predicted = np.empty(len(data))
    print("Step 2 - Five-fold cross-validation (shuffled, seed 42).", flush=True)
    for fold, (train_indices, test_indices) in enumerate(folds.split(data), start=1):
        train = data.iloc[train_indices]
        test = data.iloc[test_indices]
        print(f"Fold {fold}: {len(train):,} train rows, {len(test):,} test rows.", flush=True)
        baseline[test_indices] = train[TARGET_COLUMN].median()
        predicted[test_indices] = predict_holdout(train, test, feature_set="local")

    # Score a single prediction per original row after every fold has run.
    print_results(
        data[TARGET_COLUMN].to_numpy(),
        {"Training median baseline": baseline, "Final two-model blend": predicted},
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate the California housing regressors.")
    parser.add_argument(
        "--cross-validation",
        action="store_true",
        help="Run five-fold cross-validation on the final design instead of the historical comparison.",
    )
    args = parser.parse_args()
    data = read_housing(DATA_PATH)
    if args.cross_validation:
        cross_validate(data)
    else:
        compare_historical_split(data)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"Evaluation failed. {error}") from error
