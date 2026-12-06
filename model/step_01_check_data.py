"""Step 1. Verify the dataset and the historical train/test split."""

from collections import Counter

import pandas as pd

from housing_data import DATA_PATH, TARGET_COLUMN, read_historical_split, read_housing


def row_counts(frame):
    """Count identical rows independently of their positions in the CSV."""
    return Counter(pd.util.hash_pandas_object(frame, index=False))


def check_partition(full, train, test):
    """Check that the two splits cover the full dataset exactly once."""
    train_rows = row_counts(train)
    test_rows = row_counts(test)
    if train_rows.keys() & test_rows.keys():
        raise ValueError("The training and test files contain overlapping rows.")
    if train_rows + test_rows != row_counts(full):
        raise ValueError("The training and test rows do not match the complete housing.csv.")

    # Comparing row counts catches missing rows and extra copies.


def main():
    full = read_housing(DATA_PATH)
    train, test = read_historical_split(full)
    check_partition(full, train, test)

    # Validate all three input files before reporting dataset statistics.

    print("Step 1 - Dataset check")
    for name, frame in (("Full dataset", full), ("Historical train", train), ("Historical test", test)):
        print(f"{name}: {len(frame):,} rows")
    print(f"Missing total_bedrooms: {full['total_bedrooms'].isna().sum():,}")
    house_values = full[TARGET_COLUMN]
    print(f"Recorded house values: USD {house_values.min():,.0f} to {house_values.max():,.0f}")
    coordinates = ["longitude", "latitude"]
    train_locations = pd.MultiIndex.from_frame(train[coordinates])
    test_locations = pd.MultiIndex.from_frame(test[coordinates])
    shared = test_locations.isin(train_locations).sum()
    print(f"Historical test rows sharing coordinates with training: {shared:,}")
    print("Data check passed. Train and test are separate and cover the full dataset.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"Data check failed. {error}") from error
