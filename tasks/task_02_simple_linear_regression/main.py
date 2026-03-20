from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mps.statistics import coefficient_of_determination, correlation

OUTPUT_PATH = Path(__file__).with_name("linear_regression.png")
X_VALUES = np.array([15, 20, 25, 30, 35, 40, 50, 57], dtype=float)
Y_VALUES = np.array([9.5, 8.5, 8.0, 7.5, 6.5, 6.0, 5.0, 5.0], dtype=float)
PREDICTION_POINT = 45


def fit_linear_regression(x_values: np.ndarray, y_values: np.ndarray) -> tuple[np.poly1d, np.ndarray]:
    coefficients = np.polyfit(x_values, y_values, 1)
    return np.poly1d(coefficients), coefficients


def save_plot(model: np.poly1d, output_path: Path = OUTPUT_PATH) -> None:
    fig, ax = plt.subplots()
    ax.scatter(X_VALUES, Y_VALUES, c="tab:red", label="observations")
    ax.plot(X_VALUES, model(X_VALUES), label="linear fit")
    ax.set_xlabel("Months of operation")
    ax.set_ylabel("Failure-free time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    model, coefficients = fit_linear_regression(X_VALUES, Y_VALUES)
    corr = correlation(X_VALUES, Y_VALUES)
    r_squared = coefficient_of_determination(Y_VALUES, model(X_VALUES))
    prediction = float(model(PREDICTION_POINT))

    save_plot(model)

    print(f"Correlation coefficient: {corr:.4f}")
    print(f"Regression equation: y = {coefficients[0]:.4f}x + {coefficients[1]:.4f}")
    print(f"Predicted failure-free time at {PREDICTION_POINT} months: {prediction:.4f}")
    print(f"Coefficient of determination (R^2): {r_squared:.4f}")
    print(f"Plot saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
