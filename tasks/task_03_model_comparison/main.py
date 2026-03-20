from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mps.statistics import coefficient_of_determination, correlation

OUTPUT_PATH = Path(__file__).with_name("model_comparison.png")
X_VALUES = np.array([0, 1, 2, 1.5, 2.5, 3], dtype=float)
Y_VALUES = np.array([1, 2, 4, 3, 7, 9], dtype=float)


def save_plot(linear_model: np.poly1d, quadratic_model: np.poly1d, output_path: Path = OUTPUT_PATH) -> None:
    x_grid = np.linspace(X_VALUES.min(), X_VALUES.max(), 200)
    fig, ax = plt.subplots()
    ax.scatter(X_VALUES, Y_VALUES, c="tab:red", label="observations")
    ax.plot(x_grid, linear_model(x_grid), label="linear model")
    ax.plot(x_grid, quadratic_model(x_grid), label="quadratic model")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    corr = correlation(X_VALUES, Y_VALUES)
    linear_coefficients = np.polyfit(X_VALUES, Y_VALUES, 1)
    quadratic_coefficients = np.polyfit(X_VALUES, Y_VALUES, 2)
    linear_model = np.poly1d(linear_coefficients)
    quadratic_model = np.poly1d(quadratic_coefficients)

    linear_r_squared = coefficient_of_determination(Y_VALUES, linear_model(X_VALUES))
    quadratic_r_squared = coefficient_of_determination(Y_VALUES, quadratic_model(X_VALUES))

    save_plot(linear_model, quadratic_model)

    print(f"Correlation coefficient: {corr:.4f}")
    print(f"Linear regression equation: y = {linear_coefficients[0]:.4f}x + {linear_coefficients[1]:.4f}")
    print(
        "Quadratic regression equation: "
        f"y = {quadratic_coefficients[0]:.4f}x^2 + {quadratic_coefficients[1]:.4f}x + {quadratic_coefficients[2]:.4f}"
    )
    print(f"Linear model R^2: {linear_r_squared:.4f}")
    print(f"Quadratic model R^2: {quadratic_r_squared:.4f}")
    print(f"Plot saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
