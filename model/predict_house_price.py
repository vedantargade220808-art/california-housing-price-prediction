"""Prompt for California housing data and display the estimated median home value."""

import argparse
import sys
from math import isfinite
from pathlib import Path

from housing_data import OCEAN_OPTIONS
from step_04_predict_price import load_model, predict_price

FIELD_GUIDE = {
    "longitude": ("Longitude", "East-west position in degrees, e.g. -122.42"),
    "latitude": ("Latitude", "North-south position in degrees, e.g. 37.77"),
    "housing_median_age": ("Housing Median Age", "Median home age in years, e.g. 25"),
    "total_rooms": ("Total Rooms", "Total rooms in the area, e.g. 2000"),
    "total_bedrooms": ("Total Bedrooms", "Total bedrooms, e.g. 400. Press Enter if unknown."),
    "population": ("Population", "Number of residents in the area, e.g. 1000"),
    "households": ("Households", "Number of households in the area, e.g. 350"),
    "median_income": ("Median Income", "In units of $10,000. Enter 5.0 for about $50,000."),
    "ocean_proximity": ("Ocean Proximity", "Location category, e.g. NEAR BAY"),
}
# Each input has a label and an example. Counts describe the entire area.

OCEAN_HINTS = {
    "<1H OCEAN": "Within one hour of the ocean",
    "INLAND": "Away from the coast",
    "NEAR BAY": "Near a bay",
    "NEAR OCEAN": "Near the ocean",
    "ISLAND": "On an island",
}

DEMO_VALUES = {
    "longitude": -122.42,
    "latitude": 37.77,
    "housing_median_age": 25,
    "total_rooms": 2000,
    "total_bedrooms": 400,
    "population": 1000,
    "households": 350,
    "median_income": 5.0,
    "ocean_proximity": "NEAR BAY",
}
# The demo uses these sample values automatically.


def show_question_list():
    print("California Housing Price Predictor")
    print("Estimate an area's median home value using 1990 California housing data.")
    print("\nEnter one value at a time for the following fields.")
    for position, (label, hint) in enumerate(FIELD_GUIDE.values(), start=1):
        print(f"  {position}. {label} ({hint})")

    print("\nOcean proximity options")
    for position, choice in enumerate(OCEAN_OPTIONS, start=1):
        print(f"  {position}. {choice} ({OCEAN_HINTS[choice]})")
    print()

    # The guide shows all nine fields and the valid ocean proximity options upfront.


def read_number(
    key, *, minimum=0, maximum=None, whole=False, blank_ok=False, above_minimum=False
):
    label, _ = FIELD_GUIDE[key]
    while True:
        raw = input(f"Enter value for {label}: ").strip()
        if not raw and blank_ok:
            return None

        # A blank answer becomes None only for a field that accepts missing values.

        try:
            number = float(raw)
        except ValueError:
            print("Enter a number, such as 25 or 37.77.")
            continue

        if not isfinite(number):
            print("Enter a finite number.")
            continue
        if whole and not number.is_integer():
            print("Enter a whole number, such as 350.")
            continue
        if number < minimum or (above_minimum and number == minimum):
            if above_minimum:
                print(f"Enter a number greater than {minimum:g}.")
            else:
                print(f"Enter a number of at least {minimum:g}.")
            continue
        if maximum is not None and number > maximum:
            print(f"Enter a number no greater than {maximum:g}.")
            continue

        # The loop repeats this question until the value meets the field's rules.
        return int(number) if whole else number


def read_ocean_proximity():
    while True:
        raw = input("Enter value for Ocean Proximity (number or name): ")
        answer = " ".join(raw.upper().split())

        # Normalize capitalization and spaces so that "near   bay" becomes "NEAR BAY".

        for position, choice in enumerate(OCEAN_OPTIONS, start=1):
            if answer == str(position) or answer == choice:
                return choice

        print(f"Enter an option from 1 to {len(OCEAN_OPTIONS)} or its name.")

        # A number and its matching name both map to the category used by the model.


def read_housing_values():
    values = {
        "longitude": read_number("longitude", minimum=-125, maximum=-113),
        "latitude": read_number("latitude", minimum=32, maximum=43),
        "housing_median_age": read_number("housing_median_age"),
        "total_rooms": read_number("total_rooms", minimum=1, whole=True),
    }

    values["total_bedrooms"] = read_number(
        "total_bedrooms", maximum=values["total_rooms"], whole=True, blank_ok=True
    )
    values["population"] = read_number("population", minimum=1, whole=True)
    values["households"] = read_number("households", minimum=1, whole=True)
    values["median_income"] = read_number("median_income", above_minimum=True)
    values["ocean_proximity"] = read_ocean_proximity()

    # Read the room count before the bedroom count so it can set the bedroom limit.
    return values


def main():
    parser = argparse.ArgumentParser(description="Estimate median home values in California.")
    parser.add_argument("--demo", action="store_true", help="Use sample inputs.")
    parser.add_argument("--model", type=Path, help="Load the model from this file.")
    args = parser.parse_args()

    # The default mode prompts for input. The demo displays its sample values instead.

    try:
        if args.demo:
            print("California Housing Price Predictor (demo)")
            for key, value in DEMO_VALUES.items():
                label, _ = FIELD_GUIDE[key]
                print(f"  {label} = {value}")
        else:
            show_question_list()

        bundle = load_model(args.model) if args.model is not None else load_model()
        values = DEMO_VALUES if args.demo else read_housing_values()
        price = predict_price(values, bundle)

        # Load the saved model and pass it the nine values for one prediction.
    except (EOFError, KeyboardInterrupt):
        print("\nPrediction cancelled.")
        return 130
    except (OSError, ValueError) as error:
        print(f"\nPrediction failed. {error}", file=sys.stderr)
        return 1

    print(f"\nPredicted Price: ${price:,.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
