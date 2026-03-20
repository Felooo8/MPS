from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mps.statistics import coefficient_of_determination, correlation, multiple_linear_regression_coefficients

OUTPUT_DIR = Path(__file__).parent
X1_VALUES = np.array([990, 1150, 1080, 1100, 1280, 990, 1000, 1200, 1000, 1150], dtype=float)
X2_VALUES = np.array([75, 87, 88, 79, 92, 80, 84, 91, 74, 75], dtype=float)
Y_VALUES = np.array([2.2, 3.2, 2.6, 3.3, 3.8, 2.0, 2.2, 3.6, 2.1, 2.8], dtype=float)


def save_univariate_plot(x_values: np.ndarray, y_values: np.ndarray, model: np.poly1d, output_path: Path, x_label: str) -> None:
    x_grid = np.linspace(x_values.min(), x_values.max(), 200)
    fig, ax = plt.subplots()
    ax.scatter(x_values, y_values, c="tab:red")
    ax.plot(x_grid, model(x_grid), label="linear fit")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_surface_plot(coefficients: np.ndarray, output_path: Path) -> None:
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    x1_grid = np.linspace(X1_VALUES.min(), X1_VALUES.max(), 20)
    x2_grid = np.linspace(X2_VALUES.min(), X2_VALUES.max(), 20)
    x1_mesh, x2_mesh = np.meshgrid(x1_grid, x2_grid)
    z_mesh = coefficients[0] + coefficients[1] * x1_mesh + coefficients[2] * x2_mesh

    ax.plot_surface(x1_mesh, x2_mesh, z_mesh, alpha=0.35, cmap="Blues")
    ax.scatter(X1_VALUES, X2_VALUES, Y_VALUES, c=Y_VALUES, cmap="Greens")
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_zlabel("Y")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    correlation_x1 = correlation(X1_VALUES, Y_VALUES)
    correlation_x2 = correlation(X2_VALUES, Y_VALUES)

    x1_model = np.poly1d(np.polyfit(X1_VALUES, Y_VALUES, 1))
    x2_model = np.poly1d(np.polyfit(X2_VALUES, Y_VALUES, 1))

    coefficients = multiple_linear_regression_coefficients(X1_VALUES, X2_VALUES, response=Y_VALUES)
    predicted = coefficients[0] + coefficients[1] * X1_VALUES + coefficients[2] * X2_VALUES
    joint_correlation = correlation(Y_VALUES, predicted)
    r_squared = coefficient_of_determination(Y_VALUES, predicted)

    save_univariate_plot(X1_VALUES, Y_VALUES, x1_model, OUTPUT_DIR / "x1_regression.png", "X1")
    save_univariate_plot(X2_VALUES, Y_VALUES, x2_model, OUTPUT_DIR / "x2_regression.png", "X2")
    save_surface_plot(coefficients, OUTPUT_DIR / "multiple_regression_surface.png")

    print(f"X1 regression equation: y = {x1_model.c[0]:.4f}x + {x1_model.c[1]:.4f}")
    print(f"X1 correlation coefficient: {correlation_x1:.4f}")
    print(f"X2 regression equation: y = {x2_model.c[0]:.4f}x + {x2_model.c[1]:.4f}")
    print(f"X2 correlation coefficient: {correlation_x2:.4f}")
    print(
        "Multiple regression equation: "
        f"y = {coefficients[1]:.4f}x1 + {coefficients[2]:.4f}x2 + {coefficients[0]:.4f}"
    )
    print(f"Multiple regression correlation coefficient: {joint_correlation:.4f}")
    print(f"Multiple regression R^2: {r_squared:.4f}")
    print(f"Plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
