"""Estimate local price patterns using nearby areas and household incomes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from housing_features import neighbor_coordinates


INCOME_WEIGHTS = (0.0, 0.1, 0.4)
NEIGHBOR_COUNTS = (12, 35, 60)

# Each income weight changes how strongly similar incomes affect the search.
# Each count sets the size of a group of nearby areas.


@dataclass(frozen=True)
class LocalIndexes:
    """Keep reference log incomes together with the fitted searches."""

    log_incomes: np.ndarray
    neighbors: tuple[NearestNeighbors, ...]


def fit_local_indexes(reference):
    """Fit nearby-area searches using rows from the training set."""
    count = NEIGHBOR_COUNTS[-1]
    if len(reference) < count:
        raise ValueError(f"At least {count} reference rows are needed to find local prices.")
    neighbors = tuple(
        NearestNeighbors(n_neighbors=count, n_jobs=2).fit(
            neighbor_coordinates(reference, weight)
        )
        for weight in INCOME_WEIGHTS
    )
    log_incomes = np.log(reference["median_income"].to_numpy().clip(min=1e-6))

    # The first search uses only location. The next two also consider income.
    # A small positive floor keeps the logarithm defined.
    return LocalIndexes(log_incomes, neighbors)


def _local_columns(income_differences, log_prices, distances):
    """Measure local prices, their spread, and how they vary with income."""
    weights = 1 / (distances + 0.02)
    weights /= weights.sum(axis=1, keepdims=True)

    # Closer areas get more weight, and the weights for each search sum to 1.

    average_income_difference = (weights * income_differences).sum(axis=1)
    average_price = (weights * log_prices).sum(axis=1)
    income_deviations = income_differences - average_income_difference[:, None]
    price_deviations = log_prices - average_price[:, None]
    covariance = (weights * income_deviations * price_deviations).sum(axis=1)
    income_variance = (weights * income_deviations**2).sum(axis=1)

    # Covariance measures how income and price move together. Income variance
    # measures how much incomes differ within this group.

    prior_weight = 0.008
    slope = ((covariance + 0.8 * prior_weight) / (income_variance + prior_weight)).clip(0, 2)
    local_expected = average_price - slope * average_income_difference
    residual = log_prices - slope[:, None] * income_differences - local_expected[:, None]
    spread = np.sqrt((weights * residual**2).sum(axis=1))

    # When incomes are very similar, the default slope helps keep the
    # estimated relationship stable. The spread measures the price variation
    # that remains after adjusting for income.

    # Exponentiating the expected log price returns an estimate in dollars.
    # The radius records the distance to the farthest area in this group.
    return {
        "center": np.exp(local_expected),
        "spread": spread,
        "slope": slope,
        "radius": distances[:, -1],
    }


def add_local_features(frame, prices, indexes, *, training=False):
    """Add 36 local price features and keep the existing columns."""
    minimum_training_rows = NEIGHBOR_COUNTS[-1] + 1
    if training and len(indexes.log_incomes) < minimum_training_rows:
        raise ValueError(
            f"At least {minimum_training_rows} training rows are needed "
            "to exclude the current row from each search."
        )

    # Each training row needs 60 other areas to keep its own price out of
    # the features used to train the model.

    log_prices = np.log(prices)
    query_incomes = np.log(frame["median_income"].to_numpy().clip(min=1e-6))
    columns = {}

    for income_weight, neighbors in zip(INCOME_WEIGHTS, indexes.neighbors, strict=True):
        if training:
            distances, indices = neighbors.kneighbors()
        else:
            distances, indices = neighbors.kneighbors(neighbor_coordinates(frame, income_weight))

        # Prediction searches the training reference for areas similar to the new input.

        income_differences = indexes.log_incomes[indices] - query_incomes[:, None]
        nearby_prices = log_prices[indices]

        for count in NEIGHBOR_COUNTS:
            prefix = f"local_income_{income_weight}_{count}"
            local = _local_columns(
                income_differences[:, :count], nearby_prices[:, :count], distances[:, :count]
            )
            for name, values in local.items():
                columns[f"{prefix}_{name}"] = values

    # Three income weights, three group sizes, and four measurements make
    # 36 features. Align the new columns with the original row order.
    local_frame = pd.DataFrame(columns, index=frame.index)
    return pd.concat((frame, local_frame), axis=1)
