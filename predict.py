import json
import os
import sys


def estimate_price(mileage, theta0, theta1):
    """Assumption: estimatePrice(mileage) = theta0 + (theta1 * mileage)"""
    return theta0 + (theta1 * mileage)


def load_theta():
    """
    Load theta0 and theta1 from a JSON file if it exists, otherwise return 0.0 for both.
    """
    if not os.path.exists("theta.json"):
        return 0.0, 0.0

    with open("theta.json", "r") as f:
        data = json.load(f)

    return data.get("theta0", 0.0), data.get("theta1", 0.0)


def ask_mileage():
    """Ask the user for a mileage"""
    while True:
        raw = input("Enter the mileage of the car : ").strip()
        try:
            mileage = float(raw)
        except ValueError:
            print("Please enter a valid number.")
            continue

        if mileage < 0:
            print("The mileage cannot be negative.")
            continue

        return mileage


def main():
    theta0, theta1 = load_theta()

    if theta0 == 0.0 and theta1 == 0.0:
        print("No training detected (theta0 = theta1 = 0).")
        print("Run train.py first to get a meaningful estimate.\n")

    mileage = ask_mileage()
    price = estimate_price(mileage, theta0, theta1)

    # The estimated price should not be negative in reality
    price = max(price, 0)

    print(f"Price estimated for {mileage:.0f} km : {price:.2f}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nProgram interrupted.")
        sys.exit(0)
