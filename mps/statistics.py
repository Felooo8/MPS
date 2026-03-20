"""Shared statistical helpers used across coursework tasks."""

from __future__ import annotations

import numpy as np


ArrayLike = np.ndarray | list[float]


def sample_variance(values: ArrayLike) -> float:
    """Return the unbiased sample variance (ddof=1)."""
    return float(np.var(values, ddof=1))


def sample_standard_deviation(values: ArrayLike) -> float:
    """Return the unbiased sample standard deviation (ddof=1)."""
    return float(np.std(values, ddof=1))


def correlation(x_values: ArrayLike, y_values: ArrayLike) -> float:
    """Return Pearson's correlation coefficient."""
    return float(np.corrcoef(x_values, y_values)[0, 1])


def coefficient_of_determination(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return R^2 computed from squared Pearson correlation."""
    return correlation(y_true, y_pred) ** 2


def multiple_linear_regression_coefficients(*predictors: ArrayLike, response: ArrayLike) -> np.ndarray:
    """Solve the normal equations for a multiple linear regression model."""
    design_matrix = np.column_stack([np.ones(len(response)), *predictors])
    return np.linalg.solve(design_matrix.T @ design_matrix, design_matrix.T @ np.asarray(response))
