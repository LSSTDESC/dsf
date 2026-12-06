"""Tests for ``dsf.utils.integrators.py``."""

import numpy as np
import pytest

from dsf.utils.integrators import (
    normalize_distribution,
    restrict_integration_interval,
    trapezoid_integral,
    weighted_trapezoid_average,
)


def test_trapezoid_integral_returns_scalar_for_1d_input():
    """Tests that one-dimensional integration returns a scalar."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])

    assert trapezoid_integral(y, x) == pytest.approx(2.0)


def test_trapezoid_integral_integrates_along_requested_axis():
    """Tests that batched integration removes the requested axis."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]])

    actual = trapezoid_integral(y, x, axis=1)

    np.testing.assert_allclose(actual, np.array([2.0, 4.0]))


def test_trapezoid_integral_rejects_mismatched_axis_length():
    """Tests that mismatched integration coordinates are rejected."""
    x = np.array([0.0, 1.0])
    y = np.array([[0.0, 1.0, 2.0]])

    with pytest.raises(ValueError):
        trapezoid_integral(y, x, axis=1)


def test_normalize_distribution_returns_unit_integral():
    """Tests that distributions are normalized to unit integral."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 1.0, 1.0])

    actual = normalize_distribution(x, y)

    assert np.trapezoid(actual, x) == pytest.approx(1.0)


def test_normalize_distribution_preserves_relative_shape():
    """Tests that normalization preserves relative distribution values."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 1.0])

    actual = normalize_distribution(x, y)

    np.testing.assert_allclose(actual / actual[1], y / y[1])


def test_normalize_distribution_rejects_non_positive_integral():
    """Tests that distributions with non-positive integrals are rejected."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="Distribution integral must be positive"):
        normalize_distribution(x, y)


def test_weighted_trapezoid_average_returns_scalar_for_1d_values():
    """Tests that weighted averaging returns a scalar for 1D values."""
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([2.0, 4.0, 6.0])
    weights = np.array([1.0, 1.0, 1.0])

    actual = weighted_trapezoid_average(x, values, weights)

    assert actual == pytest.approx(4.0)


def test_weighted_trapezoid_average_integrates_along_requested_axis():
    """Tests that weighted averaging works along the requested axis."""
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]])
    weights = np.array([1.0, 1.0, 1.0])

    actual = weighted_trapezoid_average(x, values, weights, axis=0)

    np.testing.assert_allclose(actual, np.array([4.0, 8.0]))


def test_weighted_trapezoid_average_can_return_weighted_integral():
    """Tests that disabling weight normalization returns weighted integral."""
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([2.0, 4.0, 6.0])
    weights = np.array([1.0, 1.0, 1.0])

    actual = weighted_trapezoid_average(
        x,
        values,
        weights,
        normalize_weights=False,
    )

    assert actual == pytest.approx(8.0)


def test_weighted_trapezoid_average_rejects_mismatched_weights():
    """Tests that weights must match the integration grid."""
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([2.0, 4.0, 6.0])
    weights = np.array([1.0, 1.0])

    with pytest.raises(ValueError):
        weighted_trapezoid_average(x, values, weights)


def test_weighted_trapezoid_average_rejects_zero_weights():
    """Tests that weighted averaging rejects zero-integral distributions."""
    x = np.array([0.0, 0.3, 1.0])
    values = np.array([2.0, 4.0, 6.0])
    weights = np.zeros_like(x)

    with pytest.raises(ValueError, match="Distribution integral must be positive"):
        weighted_trapezoid_average(x, values, weights)


@pytest.mark.parametrize(
    ("lower", "upper", "expected_x"),
    [
        (None, None, [-2.0, -0.5, 1.0, 3.0]),
        (-2.0, 3.0, [-2.0, -0.5, 1.0, 3.0]),
        (-1.0, 2.0, [-1.0, -0.5, 1.0, 2.0]),
        (-0.5, 1.0, [-0.5, 1.0]),
        (0.1, 0.2, [0.1, 0.2]),
        (None, 0.2, [-2.0, -0.5, 0.2]),
        (0.2, None, [0.2, 1.0, 3.0]),
    ],
)
def test_restrict_integration_interval_preserves_exact_boundaries(
    lower,
    upper,
    expected_x,
):
    """Tests that integration intervals include exact interpolated boundaries."""
    x = np.array([-2.0, -0.5, 1.0, 3.0])
    y = 2.0 * x + 5.0

    x_use, y_use = restrict_integration_interval(
        x,
        y,
        x_min=lower,
        x_max=upper,
    )

    np.testing.assert_array_equal(x_use, expected_x)
    np.testing.assert_allclose(y_use, 2.0 * np.asarray(expected_x) + 5.0)


def test_restrict_integration_interval_preserves_linear_integral():
    """Tests that restricting a linear integrand preserves its exact integral."""
    x = np.array([-2.0, -0.5, 1.0, 3.0])
    y = 2.0 * x + 5.0

    lower = -1.3
    upper = 2.4

    x_use, y_use = restrict_integration_interval(
        x,
        y,
        x_min=lower,
        x_max=upper,
    )

    expected = upper**2 + 5.0 * upper - lower**2 - 5.0 * lower

    assert trapezoid_integral(y_use, x_use) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (-3.0, 1.0),
        (0.0, 4.0),
        (np.nan, 1.0),
        (0.0, np.nan),
        (-np.inf, 1.0),
        (0.0, np.inf),
        (4.0, 5.0),
    ],
)
def test_restrict_integration_interval_rejects_invalid_bounds(lower, upper):
    """Tests that invalid intervals and extrapolation are rejected."""
    x = np.array([-2.0, -0.5, 1.0, 3.0])

    with pytest.raises(ValueError):
        restrict_integration_interval(
            x,
            np.ones_like(x),
            x_min=lower,
            x_max=upper,
        )


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([0.0], [1.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0, 2.0]),
        ([0.0, 0.0], [1.0, 2.0]),
        ([0.0, np.nan], [1.0, 2.0]),
        ([0.0, 1.0], [1.0, np.inf]),
        ([[0.0, 1.0]], [1.0, 2.0]),
        ([0.0, 1.0], [[1.0, 2.0]]),
    ],
)
def test_restrict_integration_interval_rejects_invalid_grids(x, y):
    """Tests that invalid coordinate and value arrays are rejected."""
    with pytest.raises(ValueError):
        restrict_integration_interval(x, y)
