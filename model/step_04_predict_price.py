"""Step 4. Load a saved model and estimate housing values from new inputs."""

from pathlib import Path
from pickle import UnpicklingError

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from housing_data import (
    INPUT_COLUMNS,
    MIN_RECORDED_PRICE,
    MODEL_PATH,
    PRICE_CAP,
    PRICE_FLOOR,
    parse_prediction_input,
)
from housing_features import add_price_features, create_features, fit_feature_indexes


def load_model(path=MODEL_PATH):
    """Open a trusted, locally generated model bundle."""
    source = Path(path)
    try:
        bundle = joblib.load(source)
    except FileNotFoundError as error:
        if source == MODEL_PATH:
            raise ValueError("Model is missing. Run python model/step_03_train_model.py first.") from error
        raise ValueError(f"Model file not found at {source}.") from error
    except (ImportError, OSError, EOFError, UnpicklingError, ValueError) as error:
        raise ValueError(f"Could not load the model at {source}. {error}") from error

    # The file stores the trained models alongside the pipeline and reference data.

    required = {"models", "pipeline", "reference_data", "reference_prices", "input_columns"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(f"{source.name} is missing parts of the model bundle.")
    if tuple(bundle["input_columns"]) != INPUT_COLUMNS or not bundle["models"]:
        raise ValueError(f"{source.name} has incompatible input columns or contains no models.")
    if len(bundle["reference_data"]) != len(bundle["reference_prices"]):
        raise ValueError(f"{source.name} has different counts of reference rows and prices.")
    if bundle.get("feature_set", "legacy") not in {"legacy", "local"}:
        raise ValueError(f"{source.name} uses an unsupported feature set.")

    # Check compatibility before passing any data to the models.
    return bundle


def predict_model(model, mode, prepared):
    if hasattr(model, "booster_"):
        predicted = model.booster_.predict(prepared, num_threads=2)
    else:
        predicted = model.predict(prepared)
    if mode == "log":
        predicted = np.expm1(predicted)

    # Invert the log transform when needed so all predictions use the same dollar scale.
    return np.maximum(predicted, PRICE_FLOOR)


def predict_rows(rows, bundle):
    """Return one estimated median price per row in a table of neighborhood inputs."""
    with threadpool_limits(limits=2):
        frame = create_features(rows.loc[:, bundle["input_columns"]])
        feature_set = bundle.get("feature_set", "legacy")
        indexes = fit_feature_indexes(bundle["reference_data"], feature_set)
        features = add_price_features(frame, bundle["reference_prices"], indexes)
        prepared = bundle["pipeline"].transform(features)

        # Build the same features used during training, then apply the saved preprocessing.

        prices = np.zeros(len(rows))
        for entry in bundle["models"].values():
            component = predict_model(entry["model"], entry["mode"], prepared)
            prices += entry["weight"] * component
        if bundle.get("cap_prices", False):
            prices = np.clip(prices, MIN_RECORDED_PRICE, PRICE_CAP)
        if not np.isfinite(prices).all():
            raise ValueError("The model could not produce a valid price for these inputs.")

        # Combine the component predictions and enforce the recorded price range when configured.
        return prices


def predict_price(values, bundle):
    """Validate one neighborhood and return its estimated median price in dollars."""
    row = parse_prediction_input(values)
    return float(predict_rows(row, bundle)[0])
