"""Step 3. Train the final model on the full dataset and save it for prediction."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from housing_data import DATA_PATH, INPUT_COLUMNS, MODEL_PATH, TARGET_COLUMN, read_housing
from housing_features import add_price_features, create_features, fit_feature_indexes


def legacy_models():
    """Build the five-model baseline used in the historical comparison."""

    def lightgbm(leaves):
        return LGBMRegressor(
            objective="regression_l1",
            n_estimators=1200,
            learning_rate=0.035,
            num_leaves=leaves,
            min_child_samples=15,
            reg_lambda=0.5,
            random_state=42,
            n_jobs=2,
            verbosity=-1,
        )

    def histogram(leaves):
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=800,
            learning_rate=0.05,
            max_leaf_nodes=leaves,
            min_samples_leaf=15,
            l2_regularization=0.2,
            early_stopping=False,
            random_state=42,
        )

    # The two model families let the baseline combine different approaches to tree boosting.

    return {
        "LightGBM 127": (lightgbm(127), "weighted", 0.436315125),
        "Hist Nearby 63 log": (histogram(63), "log", 0.296065125),
        "Hist Nearby 127 weighted": (histogram(127), "weighted", 0.06579225),
        "LightGBM 63": (lightgbm(63), "weighted", 0.0731025),
        "Hist Nearby 127 log": (histogram(127), "log", 0.128725),
    }

    # Each entry contains a model, its training mode, and its share of the final price.


def local_models():
    """Build the two LightGBM regressors used in the final model."""
    settings = {
        "n_estimators": 1200,
        "learning_rate": 0.035,
        "num_leaves": 127,
        "min_child_samples": 15,
        "reg_lambda": 0.5,
        "random_state": 42,
        "n_jobs": 2,
        "verbosity": -1,
    }

    blend = {
        "LightGBM local weighted": (
            LGBMRegressor(objective="regression_l1", **settings),
            "weighted",
            0.5,
        ),
        "LightGBM local log": (
            LGBMRegressor(objective="regression_l2", **settings),
            "log",
            0.5,
        ),
    }

    # Each regressor contributes half of the final prediction.
    return blend


def make_preprocessor(features):
    """Create the steps that convert the feature table to numeric model inputs."""
    numeric_columns = [column for column in features.columns if column != "ocean_proximity"]
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    ocean_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # Fill missing numbers with the training median and scale numeric columns.
    # Encode the ocean category as one column of zeros and ones per category.

    return ColumnTransformer(
        [
            ("num", numeric_steps, numeric_columns),
            ("cat", ocean_encoder, ["ocean_proximity"]),
        ]
    )


def fit_models(models, prepared, prices):
    fitted = {}
    sample_weights = 1 / prices
    sample_weights /= sample_weights.mean()

    # Give lower-priced areas more weight in the weighted model.

    for name, (regressor, mode, weight) in models.items():
        print(f"Training: {name}", flush=True)
        if mode == "weighted":
            regressor.fit(prepared, prices, sample_weight=sample_weights)
        else:
            regressor.fit(prepared, np.log1p(prices))
        fitted[name] = {"model": regressor, "mode": mode, "weight": weight}

    # The log model learns on a compressed price scale. Prediction converts it back to dollars.
    return fitted


def train_bundle(data, *, feature_set):
    """Fit preprocessing and models using only the rows passed into this function."""
    prices = data[TARGET_COLUMN].to_numpy(dtype=float)
    specifications = local_models() if feature_set == "local" else legacy_models()
    with threadpool_limits(limits=2):
        reference = create_features(data.loc[:, list(INPUT_COLUMNS)])
        indexes = fit_feature_indexes(reference, feature_set)
        training_features = add_price_features(reference, prices, indexes, training=True)
        preprocessor = make_preprocessor(training_features)
        prepared = preprocessor.fit_transform(training_features)
        models = fit_models(specifications, prepared, prices)

    # Build training features and exclude each row's own price from its nearby-price features.

    return {
        "feature_set": feature_set,
        "cap_prices": feature_set != "legacy",
        "models": models,
        "pipeline": preprocessor,
        "reference_data": reference,
        "reference_prices": prices,
        "input_columns": list(INPUT_COLUMNS),
    }

    # Package everything prediction needs, including the fitted pipeline and nearby price references.


def save_bundle(bundle, path):
    path = Path(path)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as temp:
        temporary_path = Path(temp.name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)

    # Replace the destination only after joblib finishes writing the temporary file.


def main():
    parser = argparse.ArgumentParser(description="Train and save the California housing model.")
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="Destination for the saved model.")
    args = parser.parse_args()

    # Use --output to keep an experimental model in a separate file.

    data = read_housing(DATA_PATH)
    print(f"Step 3 - Training with {len(data):,} rows", flush=True)
    bundle = train_bundle(data, feature_set="local")
    save_bundle(bundle, args.output)
    print(f"Model saved: {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Training failed. {error}") from error
