"""Run the standard example through the Python prediction API."""

from predict_house_price import DEMO_VALUES
from step_04_predict_price import load_model, predict_price


def main():
    bundle = load_model()
    price = predict_price(DEMO_VALUES, bundle)
    print(f"Predicted Price: ${price:,.2f}")


if __name__ == "__main__":
    main()
