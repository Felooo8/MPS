from __future__ import annotations

import numpy as np

from mps.statistics import (
    coefficient_of_determination,
    correlation,
    multiple_linear_regression_coefficients,
    sample_variance,
)


def test_sample_variance_matches_numpy_reference() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert sample_variance(values) == np.var(values, ddof=1)


def test_correlation_is_one_for_linear_relationship() -> None:
    x_values = np.array([1.0, 2.0, 3.0])
    y_values = np.array([2.0, 4.0, 6.0])
    assert np.isclose(correlation(x_values, y_values), 1.0)


def test_r_squared_is_one_for_exact_prediction() -> None:
    values = np.array([1.0, 3.0, 5.0])
    assert np.isclose(coefficient_of_determination(values, values), 1.0)


def test_multiple_regression_coefficients_recover_known_plane() -> None:
    x1_values = np.array([1.0, 2.0, 3.0, 4.0])
    x2_values = np.array([0.0, 1.0, 0.0, 1.0])
    response = 5.0 + 2.0 * x1_values - 3.0 * x2_values

    coefficients = multiple_linear_regression_coefficients(x1_values, x2_values, response=response)

    assert np.allclose(coefficients, np.array([5.0, 2.0, -3.0]))
