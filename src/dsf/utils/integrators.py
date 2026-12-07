"""Numerical integration and distribution normalization."""

from __future__ import annotations

import numpy as np

from .types import FloatArray, FloatLike
from .validators import (
    validate_1d_pair,
    validate_finite_scalar,
    validate_integration_axis,
    validate_strictly_increasing,
)

__all__ = [
    "restrict_integration_interval",
    "normalize_distribution",
    "trapezoid_integral",
    "weighted_trapezoid_average",
]


def trapezoid_integral(
    y: FloatArray,
    x: FloatArray,
    *,
    axis: int = -1,
) -> FloatLike:
    """Integrate tabulated values using the trapezoid rule.

    Args:
        y: Values to integrate.
        x: Finite, strictly increasing integration coordinates.
        axis: Integration axis of ``y``.

    Returns:
        Integral with the selected axis removed.

    Raises:
        ValueError: If the coordinates or integration axis are invalid.
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)

    validate_integration_axis(y_arr, x_arr, axis=axis)

    result = np.trapezoid(y_arr, x_arr, axis=axis)

    if np.ndim(result) == 0:
        return float(result)

    return np.asarray(result, dtype=float)


def normalize_distribution(
    x: FloatArray,
    y: FloatArray,
) -> FloatArray:
    """Normalize a distribution to unit trapezoid integral.

    Args:
        x: Finite, strictly increasing coordinates.
        y: Finite distribution values evaluated on ``x``.

    Raises:
        ValueError: If the arrays are invalid or the integral is
            not finite and positive.

    Notes:
        Individual distribution values are not required to be
        nonnegative.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    validate_1d_pair(x_arr, y_arr, x_name="x", y_name="y")

    norm = np.trapezoid(y_arr, x_arr)

    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Distribution integral must be positive and finite.")

    return np.asarray(y_arr / norm, dtype=float)


def weighted_trapezoid_average(
    x: FloatArray,
    values: FloatArray,
    weights: FloatArray,
    *,
    axis: int = 0,
    normalize_weights: bool = True,
) -> FloatLike:
    """Compute a weighted integral or average using the trapezoid rule.

    Args:
        x: Finite, strictly increasing integration coordinates.
        values: Values to integrate.
        weights: One-dimensional weights evaluated on ``x``.
        axis: Integration axis of ``values``.
        normalize_weights: Normalize the weights to unit integral
            before integration.

    Returns:
        Weighted integral with the selected axis removed.

    Raises:
        ValueError: If the arrays or integration axis are invalid,
            or weight normalization fails.
    """
    x_arr = np.asarray(x, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)

    validate_integration_axis(values_arr, x_arr, axis=axis)
    validate_1d_pair(x_arr, weights_arr, x_name="x", y_name="weights")

    if normalize_weights:
        weights_arr = normalize_distribution(x_arr, weights_arr)

    weight_shape = [1] * values_arr.ndim
    weight_shape[axis] = weights_arr.size

    weighted_values = values_arr * weights_arr.reshape(weight_shape)

    return trapezoid_integral(weighted_values, x_arr, axis=axis)


def restrict_integration_interval(
    x: FloatArray,
    y: FloatArray,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Restrict tabulated values to an exact integration interval.

    Boundary values are linearly interpolated. Interior grid
    points are retained unchanged.

    Args:
        x: Finite, strictly increasing coordinates.
        y: Values evaluated on ``x``.
        x_min: Lower boundary. If None, use the first coordinate.
        x_max: Upper boundary. If None, use the last coordinate.

    Returns:
        Coordinate and value arrays including both boundaries.

    Raises:
        ValueError: If the arrays or interval are invalid, or
            the interval extends outside the grid.
    """
    x_arr = validate_strictly_increasing(x, "x", min_size=2)
    y_arr = np.asarray(y, dtype=float)

    validate_1d_pair(x_arr, y_arr)

    lower = float(x_arr[0]) if x_min is None else float(x_min)
    upper = float(x_arr[-1]) if x_max is None else float(x_max)

    validate_finite_scalar(lower, "x_min")
    validate_finite_scalar(upper, "x_max")

    if upper <= lower:
        raise ValueError("x_max must be greater than x_min.")

    if lower < x_arr[0] or upper > x_arr[-1]:
        raise ValueError("Integration boundaries lie outside the data grid.")

    if lower == x_arr[0] and upper == x_arr[-1]:
        return x_arr, y_arr

    interior = (x_arr > lower) & (x_arr < upper)

    x_use = np.concatenate(([lower], x_arr[interior], [upper]))

    y_use = np.concatenate(
        (
            [np.interp(lower, x_arr, y_arr)],
            y_arr[interior],
            [np.interp(upper, x_arr, y_arr)],
        )
    )

    return x_use, y_use
