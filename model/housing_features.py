"""Build neighborhood, location, and nearby-price features for the models."""

import numpy as np
from sklearn.neighbors import NearestNeighbors


CITIES = {
    "LA": (34.05, -118.24),
    "SF": (37.77, -122.42),
    "SD": (32.72, -117.16),
    "Sacramento": (38.58, -121.49),
    "SanJose": (37.34, -121.89),
    "Fresno": (36.74, -119.79),
    "Oakland": (37.80, -122.27),
}
NEIGHBOR_SCALES = (0.0, 0.15, 0.4)
NEIGHBOR_COUNTS = (5, 15, 40)

# Store city coordinates as latitude and longitude. The scales set how much
# income affects the search, and the counts set how many nearby areas to use.


def create_features(data):
    """Add ratios, transformed values, and approximate distances to cities."""
    frame = data.copy()
    frame["rooms_per_household"] = frame["total_rooms"] / frame["households"]
    frame["bedrooms_ratio"] = frame["total_bedrooms"] / frame["total_rooms"]
    frame["population_per_household"] = frame["population"] / frame["households"]
    frame["bedrooms_per_household"] = frame["total_bedrooms"] / frame["households"]
    frame["rooms_per_person"] = frame["total_rooms"] / frame["population"]
    frame["income_per_room"] = frame["median_income"] / frame["rooms_per_household"]
    frame["income_age"] = frame["median_income"] * frame["housing_median_age"]
    frame["location_interaction"] = frame["latitude"] * frame["longitude"]

    # Ratios help compare areas of different sizes. For example, 20 rooms
    # across 4 households gives an average of 5 rooms per household.

    for column in (
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income",
    ):
        frame[f"log_{column}"] = np.log1p(frame[column])

    # log1p takes the logarithm after adding 1. This compresses large values
    # and also works when a count is zero.

    for city, (latitude, longitude) in CITIES.items():
        frame[f"distance_{city}"] = np.sqrt(
            (frame["latitude"] - latitude) ** 2 + (frame["longitude"] - longitude) ** 2
        )

    # These distances are straight-line approximations in coordinate degrees.

    frame["income_rooms"] = frame["median_income"] * frame["rooms_per_household"]
    frame["income_population"] = frame["median_income"] / frame["population_per_household"]
    frame["age_squared"] = frame["housing_median_age"] ** 2
    frame["income_squared"] = frame["median_income"] ** 2

    # Treat infinite ratios as missing values so preprocessing can handle them.
    return frame.replace([np.inf, -np.inf], np.nan)


def neighbor_coordinates(frame, scale):
    """Represent each area by its location and scaled income.

    A scale of zero makes the search depend on location alone.
    """
    return np.column_stack(
        [
            frame["latitude"],
            frame["longitude"] * 0.82,
            scale * np.log1p(frame["median_income"]),
        ]
    )


def fit_neighbor_indexes(reference):
    """Prepare a nearby-area lookup for each income scale."""
    return {
        scale: NearestNeighbors(n_jobs=2).fit(neighbor_coordinates(reference, scale))
        for scale in NEIGHBOR_SCALES
    }


def add_nearby_features(frame, prices, indexes, *, training=False):
    """Add distance-weighted average prices and median prices."""
    result = frame.copy()
    neighbor_count = NEIGHBOR_COUNTS[-1]
    if len(prices) < neighbor_count + int(training):
        raise ValueError("There are too few reference areas to calculate nearby prices.")

    # A training row needs at least 40 other areas because it skips itself.

    for scale, index in indexes.items():
        query = None if training else neighbor_coordinates(frame, scale)
        distances, neighbors = index.kneighbors(query, n_neighbors=neighbor_count)

        # Passing None asks the index to search its training rows while
        # excluding the current row from its results.

        for count in NEIGHBOR_COUNTS:
            key = f"nearby_{scale}_{count}"
            values = prices[neighbors[:, :count]]
            weights = 1 / (distances[:, :count] + 0.01)
            result[f"{key}_mean"] = np.sum(values * weights, axis=1) / weights.sum(axis=1)
            result[f"{key}_median"] = np.median(values, axis=1)

        # The average gives closer areas more weight. The median is the
        # middle value when the neighboring prices are sorted.

    return result


def fit_feature_indexes(reference, feature_set):
    """Prepare the nearby-area lookups required by the selected model."""
    indexes = {"nearby": fit_neighbor_indexes(reference)}
    if feature_set == "local":
        from housing_local_features import fit_local_indexes

        indexes["local"] = fit_local_indexes(reference)

    # The local model also uses lookups for income-adjusted price features.
    return indexes


def add_price_features(frame, prices, indexes, *, training=False):
    """Add the price features that match the fitted lookups."""
    features = add_nearby_features(frame, prices, indexes["nearby"], training=training)
    if "local" in indexes:
        from housing_local_features import add_local_features

        features = add_local_features(features, prices, indexes["local"], training=training)
    return features
