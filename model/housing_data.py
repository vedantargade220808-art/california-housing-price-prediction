"""Define the housing data schema, file locations, and input validation."""

import math
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd


MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR.parent / "data"
DATA_PATH = DATA_DIR / "housing.csv"
TEST_ROWS_PATH = DATA_DIR / "historical_test_rows.txt"
DATA_SHA256 = "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e"
MODEL_PATH = MODEL_DIR / "model_final.pkl"

# Resolve these files relative to this module so the current working directory can vary.

INPUT_COLUMNS = (
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
)
TARGET_COLUMN = "median_house_value"
OCEAN_OPTIONS = ("<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN", "ISLAND")
PRICE_FLOOR = 1.0
MIN_RECORDED_PRICE = 14_999.0
PRICE_CAP = 500_001.0

# The nine input columns describe a neighborhood. The target is the median house value.
# The historical dataset records values above the ceiling as $500,001.


def read_housing(path):
    """Read a CSV and check the columns and values required by the model."""
    path = Path(path)
    if path == DATA_PATH:
        try:
            content = path.read_bytes()
        except FileNotFoundError as error:
            raise ValueError("Dataset is missing. Run python model/fetch_data.py first.") from error
        if sha256(content).hexdigest() != DATA_SHA256:
            raise ValueError("data/housing.csv does not match the pinned dataset checksum.")
        frame = pd.read_csv(BytesIO(content))
    else:
        frame = pd.read_csv(path)
    expected = [*INPUT_COLUMNS, TARGET_COLUMN]
    missing = set(expected).difference(frame.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"{path.name} is missing required columns ({names}).")
    if frame.empty:
        raise ValueError(f"{path.name} contains no rows.")

    # Check the shape of the file before reading its values for training.

    frame = frame[expected].copy()
    for column in [*INPUT_COLUMNS[:-1], TARGET_COLUMN]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].dropna() if column == "total_bedrooms" else frame[column]
        if not values.map(math.isfinite).all():
            raise ValueError(f"{path.name} contains missing or invalid values in {column}.")
    if not frame["ocean_proximity"].isin(OCEAN_OPTIONS).all():
        raise ValueError(f"{path.name} contains an unknown ocean_proximity category.")
    if not frame[TARGET_COLUMN].between(PRICE_FLOOR, PRICE_CAP).all():
        raise ValueError(f"{path.name} contains a median_house_value outside the expected range.")

    # Require finite numbers, with missing bedroom totals allowed for later imputation.
    return frame


def read_historical_split(full):
    """Recreate the original split in the pinned dataset's row order."""
    test_rows = pd.Index([int(row) for row in TEST_ROWS_PATH.read_text(encoding="utf-8").split()])
    if (
        len(full) != 20_640
        or len(test_rows) != 4_145
        or not test_rows.is_unique
        or not test_rows.is_monotonic_increasing
        or test_rows.min() < 0
        or test_rows.max() >= len(full)
    ):
        raise ValueError("Historical split indices do not match the expected dataset partition.")
    test_mask = pd.RangeIndex(len(full)).isin(test_rows)
    return full.iloc[~test_mask].reset_index(drop=True), full.iloc[test_mask].reset_index(drop=True)


def parse_prediction_input(values):
    """Validate one neighborhood and return it as a one-row table."""
    missing = [column for column in INPUT_COLUMNS if column not in values]
    if missing:
        fields = ", ".join(missing)
        raise ValueError(f"Provide all required fields. Missing fields are {fields}.")

    # Require the full set of field names so the model receives a consistent input.

    parsed = {}
    for column in INPUT_COLUMNS[:-1]:
        value = values[column]
        if column == "total_bedrooms" and (
            value is None or (isinstance(value, str) and not value.strip())
        ):
            parsed[column] = float("nan")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{column} must be a number.") from error
        if math.isnan(number) and column == "total_bedrooms" and not isinstance(value, str):
            parsed[column] = number
            continue
        if not math.isfinite(number):
            raise ValueError(f"{column} must be a finite number.")
        parsed[column] = number

    # Convert numeric text to numbers. Represent an unknown bedroom total as missing data.

    if not -125 <= parsed["longitude"] <= -113 or not 32 <= parsed["latitude"] <= 43:
        raise ValueError("Enter longitude from -125 to -113 and latitude from 32 to 43.")
    if parsed["housing_median_age"] < 0:
        raise ValueError("housing_median_age must be zero or greater.")
    if parsed["median_income"] <= 0:
        raise ValueError("median_income must be greater than zero.")
    for column in ("total_rooms", "population", "households"):
        if parsed[column] < 1 or not parsed[column].is_integer():
            raise ValueError(f"{column} must be a positive whole number.")
    bedrooms = parsed["total_bedrooms"]
    if not math.isnan(bedrooms) and (
        not bedrooms.is_integer() or not 0 <= bedrooms <= parsed["total_rooms"]
    ):
        raise ValueError("total_bedrooms must be a whole number between zero and total_rooms.")

    # Check coordinates near California and keep count fields within their valid ranges.

    ocean = " ".join(str(values["ocean_proximity"]).upper().split())
    if ocean not in OCEAN_OPTIONS:
        choices = ", ".join(OCEAN_OPTIONS)
        raise ValueError(f"ocean_proximity must be one of {choices}.")
    parsed["ocean_proximity"] = ocean

    # Normalize capitalization and spaces, then return the columns in model order.
    return pd.DataFrame([parsed], columns=list(INPUT_COLUMNS))
