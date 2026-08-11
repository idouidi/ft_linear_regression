import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

LEARNING_RATE = 0.1
NB_ITERATIONS = 1000


def estimate_price(mileage, theta0, theta1):
    """Assumption: estimatePrice(mileage) = theta0 + (theta1 * mileage)"""
    return theta0 + (theta1 * mileage)


def gradient_descent(mileage_norm, price_norm, learning_rate, nb_iterations):
    """
    Gradiant descent algorithm to find optimal theta0 and theta1 for linear 
    regression with normalized mileage and price data.
    """
    theta0 = 0.0
    theta1 = 0.0
    m = len(mileage_norm)
    cost_history = []

    for _ in range(nb_iterations):
        predictions = estimate_price(mileage_norm, theta0, theta1)
 
        # gap between what the model predicted and the reality
        errors = predictions - price_norm

        tmp_theta0 = learning_rate * (1 / m) * np.sum(errors)
        tmp_theta1 = learning_rate * (1 / m) * np.sum(errors * mileage_norm)

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

        # Cost function (Mean Squared Error)
        cost = (1 / (2 * m)) * np.sum(errors ** 2)
        cost_history.append(cost)

    return theta0, theta1, cost_history


def denormalize_theta(theta0_n, theta1_n, km_min, km_max, price_min, price_max):
    """
    Denormalize theta0 and theta1 from normalized data back to original scale.
    """
    # price_norm = theta0_n + theta1_n * km_norm
    # (price - price_min)/(price_max - price_min) = theta0_n + theta1_n * (mileage - km_min)/(km_max - km_min)
    #
    # Multiply both sides by (price_max - price_min), distribute to both terms:
    # price - price_min = theta0_n*(price_max-price_min) + theta1_n*(price_max-price_min)/(km_max-km_min) * (mileage-km_min)
    #
    # Add price_min back:
    # price = [theta0_n*(price_max-price_min)] + [theta1_n*(price_max-price_min)/(km_max-km_min) * (mileage-km_min)] + price_min
    #
    # Only the 2nd term has mileage. Reorder its factors and isolate (mileage - km_min):
    # term2 = [theta1_n * (price_max-price_min) / (km_max-km_min)] * (mileage - km_min)
    #          -> this fixed coefficient IS theta1 (the mileage multiplier)
    #
    # theta1 = theta1_n * (price_max - price_min) / (km_max - km_min)
    #
    # Expand: theta1 * (mileage - km_min) = theta1*mileage - theta1*km_min
    #
    # price = [theta0_n*(price_max-price_min) - theta1*km_min + price_min] + theta1 * mileage
    #          -> everything without mileage = theta0
    #
    # theta0 = theta0_n*(price_max-price_min) - theta1*km_min + price_min
    #
    # => price = theta0 + theta1 * mileage
    theta1 = theta1_n * (price_max - price_min) / (km_max - km_min)
    theta0 = theta0_n * (price_max - price_min) - theta1 * km_min + price_min
    return theta0, theta1


def show_metric(mileage, price, theta0, theta1):
    """Bonus Part
       - MAE  : average of the absolute errors between predicted and actual 
       prices
       - RMSE : square root of the mean squared error
       - R²   : proportion of the variance in the dependent variable that is
       predictable from the independent variable(s) (between 0 and 1)
    """
    predictions = estimate_price(mileage, theta0, theta1)
    errors = predictions - price

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((price - price.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print("\n--- Model Accuracy ---")
    print(f"MAE  (Mean Absolute Error)       : {mae:.2f}")
    print(f"RMSE (Root Mean Square Error) : {rmse:.2f}")
    print(f"R²   (Variance Explained)           : {r2:.4f}")


def plot_results(mileage, price, theta0, theta1, cost_history):
    """ Display two graphs side by side: the scatter plot with the linear
        regression line, and the cost convergence graph.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # scatter plot + linear regression line
    ax1.scatter(mileage, price, color="blue", label="Real data")
    x_line = np.linspace(mileage.min(), mileage.max(), 100)
    y_line = estimate_price(x_line, theta0, theta1)
    ax1.plot(x_line, y_line, color="red", label="Linear regression")
    ax1.set_xlabel("Mileage")
    ax1.set_ylabel("Price")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # cost convergence graph
    ax2.plot(cost_history, color="darkgreen")
    ax2.set_xlabel("Iterations")
    ax2.set_ylabel("Mean Squared Error")
    ax2.set_title("Gradient Descent")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error while displaying graph: {e}")


def main():
    try:
        df = pd.read_csv("data.csv")
        df.columns = df.columns.str.strip()
    except FileNotFoundError:
        print("Error: File data.csv not found.")
        sys.exit(1)

    if "km" not in df.columns or "price" not in df.columns:
        print("Error: The csv must contain the columns 'km' and 'price'.")
        sys.exit(1)

    if df.empty:
        print("Error: The dataset is empty.")
        sys.exit(1)

    mileage = df["km"].to_numpy(dtype=float)
    price = df["price"].to_numpy(dtype=float)

    mileage_scaler = MinMaxScaler()
    price_scaler = MinMaxScaler()

    mileage_norm = mileage_scaler.fit_transform(mileage.reshape(-1, 1)).flatten()
    price_norm = price_scaler.fit_transform(price.reshape(-1, 1)).flatten()

    theta0_norm, theta1_norm, cost_history = gradient_descent(
        mileage_norm, price_norm, LEARNING_RATE, NB_ITERATIONS
    )

    theta0, theta1 = denormalize_theta(
        theta0_norm,
        theta1_norm,
        mileage_scaler.data_min_[0],
        mileage_scaler.data_max_[0],
        price_scaler.data_min_[0],
        price_scaler.data_max_[0],
    )

    with open("theta.json", "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f, indent=2)

    print("Training completed.")
    print(f"theta0 = {theta0:.6f}")
    print(f"theta1 = {theta1:.6f}")
    print("These values have been saved in theta.json.")

    show_metric(mileage, price, theta0, theta1)
    plot_results(mileage, price, theta0, theta1, cost_history)


if __name__ == "__main__":
    main()