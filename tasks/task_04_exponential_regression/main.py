from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mps.statistics import coefficient_of_determination

OUTPUT_PATH = Path(__file__).with_name("exponential_regression.png")
TIME_VALUES = np.array([0, 0.5, 1, 5, 10, 20], dtype=float)
PRESSURE_VALUES = np.array([760, 625, 528, 85, 14, 0.16], dtype=float)


def exponential_model(coefficients: np.ndarray, x_values: np.ndarray) -> np.ndarray:
    slope, intercept = coefficients
    return np.exp(intercept) * np.exp(slope * x_values)


def save_plot(coefficients: np.ndarray, output_path: Path = OUTPUT_PATH) -> None:
    x_grid = np.linspace(-2, 22, 200)
    fig, ax = plt.subplots()
    ax.scatter(TIME_VALUES, PRESSURE_VALUES, c="tab:red", label="observations")
    ax.plot(x_grid, exponential_model(coefficients, x_grid), label="exponential fit")
    ax.set_xlabel("Time")
    ax.set_ylabel("Pressure")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    coefficients = np.polyfit(TIME_VALUES, np.log(PRESSURE_VALUES), 1, w=np.sqrt(PRESSURE_VALUES))
    predicted = exponential_model(coefficients, TIME_VALUES)
    r_squared = coefficient_of_determination(PRESSURE_VALUES, predicted)

    save_plot(coefficients)

    print(f"Regression equation: y = {np.exp(coefficients[1]):.4f} * e^({coefficients[0]:.4f}x)")
    print(f"Coefficient of determination (R^2): {r_squared:.4f}")
    print(f"Plot saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
