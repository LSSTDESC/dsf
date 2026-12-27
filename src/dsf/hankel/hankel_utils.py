"""Numerical utilities for Hankel transforms and radial averaging.

Provides Bessel roots, analytical annular kernels, spectrum tapering,
radial integration weights, and covariance matrix utilities.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from derivkit.derivatives.local_polynomial_derivative.fit import (
    centered_polyfit_least_squares,
)
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros, jv

from dsf.utils.types import ArrayLike, FloatArray
from dsf.utils.validators import (
    as_1d_float_array,
    is_non_negative_integer,
    is_positive_integer,
    validate_interpolation_within_bounds,
    validate_nonnegative_scalar,
    validate_positive_strictly_increasing_1d_array,
    validate_strictly_increasing,
)

_ANNULAR_BESSEL_ORDERS = (0, 2)

__all__ = [
    "bessel_zeros",
    "bin_averaged_bessel",
    "apply_taper_spectrum",
    "compute_bin_radial_matrix",
    "compute_correlation_matrix",
    "compute_diagonal_error",
    "radial_bin_centers",
    "radial_weights",
]


def bessel_zeros(order: float | int, n_zeros: int) -> FloatArray:
    r"""Return positive roots of a cylindrical Bessel function.

    Args:
        order: Nonnegative Bessel order.
        n_zeros: Number of positive roots to return.

    Returns:
        Positive roots of :math:`J_\\nu(x)` for the requested order.
    """
    if not is_positive_integer(n_zeros):
        raise ValueError("n_zeros must be a positive integer.")
    if is_non_negative_integer(order):
        return np.asarray(jn_zeros(int(order), n_zeros), dtype=float)

    order_float = float(order)
    validate_nonnegative_scalar(order_float, "order")
    roots = np.empty(n_zeros, dtype=float)

    def bessel_order_value(x: float) -> float:
        """Evaluate the Bessel function at a scalar argument.

        Args:
            x: Bessel function argument.

        Returns:
            Bessel function value as a float.
        """
        value = np.real_if_close(jv(order_float, x))
        return float(np.asarray(value).item())

    for i in range(n_zeros):
        zero_number = i + 1
        center = (zero_number + 0.5 * order_float - 0.25) * np.pi
        width = 0.55 * np.pi
        lower = max(1.0e-10, center - width)
        upper = center + width

        f_lower = bessel_order_value(lower)
        f_upper = bessel_order_value(upper)

        for _ in range(25):
            if f_lower * f_upper <= 0.0:
                break

            width *= 1.5
            lower = max(1.0e-10, center - width)
            upper = center + width
            f_lower = bessel_order_value(lower)
            f_upper = bessel_order_value(upper)
        else:
            raise RuntimeError(
                f"Could not bracket Bessel zero {zero_number} for order={order_float}."
            )

        roots[i] = brentq(bessel_order_value, lower, upper)

    return roots


def bin_averaged_bessel(
    k: FloatArray,
    r_bins: FloatArray,
    order: float | int = 2,
) -> FloatArray:
    r"""Return analytical annular averages of Bessel kernels.

    The average uses the radial measure :math:`r\,\mathrm{d}r`.
    Specialized order-zero and order-one Bessel functions are evaluated
    once per bin edge. Series expansions are used for small arguments
    to avoid numerical cancellation.

    Args:
        k: Non-negative wavenumbers.
        r_bins: Positive, strictly increasing radial bin edges.
        order: Bessel order, either 0 or 2.

    Returns:
        Annular kernels of shape (n_bins, n_k).
    """
    if order not in _ANNULAR_BESSEL_ORDERS:
        raise ValueError("Bin-averaged Bessel kernels support orders 0 and 2.")

    k = as_1d_float_array(k, "k")
    r_bins = validate_positive_strictly_increasing_1d_array(r_bins, "r_bins")

    if np.any(~np.isfinite(k)) or np.any(k < 0.0):
        raise ValueError("k must contain finite, non-negative values.")
    if r_bins.size < 2:
        raise ValueError("r_bins must contain at least two edges.")

    x_edges = r_bins[:, None] * k[None, :]
    xa = x_edges[:-1]
    xb = x_edges[1:]

    small = xb < (0.1 if order == 0 else 0.5)
    regular = ~small

    # Neighboring annuli share edges, so reuse their antiderivative values.
    primitive = j1(x_edges)
    primitive *= x_edges
    if order == 2:
        primitive *= -1.0
        primitive -= 2.0 * j0(x_edges)

    result = np.diff(primitive, axis=0)
    result *= 2.0
    delta = (xb - xa) * (xb + xa)
    np.divide(result, delta, out=result, where=regular)

    u = xa[small] ** 2
    v = xb[small] ** 2

    s1 = u + v
    s2 = u**2 + u * v + v**2
    s3 = u**3 + u**2 * v + u * v**2 + v**3
    s4 = u**4 + u**3 * v + u**2 * v**2 + u * v**3 + v**4

    if order == 0:
        result[small] = 1.0 - s1 / 8.0 + s2 / 192.0 - s3 / 9216.0 + s4 / 737280.0
    else:
        s5 = u * s4 + v**5
        s6 = u * s5 + v**6
        result[small] = (
            s1 / 16.0
            - s2 / 288.0
            + s3 / 12288.0
            - s4 / 921600.0
            + s5 / 106168320.0
            - s6 / 17340825600.0
        )

    return result


def compute_correlation_matrix(covariance: FloatArray) -> FloatArray:
    """Return the correlation matrix associated with a covariance matrix.

    Args:
        covariance: Covariance matrix.

    Returns:
        Dimensionless correlation matrix. Entries with undefined
        normalization are set to zero.
    """
    diag = np.diagonal(covariance)
    if np.any(diag < 0.0):
        raise ValueError("Covariance diagonal must be non-negative.")
    denom = np.sqrt(np.outer(diag, diag))

    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = covariance / denom

    return np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)


def compute_diagonal_error(covariance: FloatArray) -> FloatArray:
    """Return one-sigma errors from a covariance matrix.

    Args:
        covariance: Covariance matrix.

    Returns:
        Square root of the covariance diagonal.
    """
    diag = np.diagonal(covariance)
    if np.any(diag < 0.0):
        raise ValueError("Covariance diagonal must be non-negative.")
    return np.sqrt(diag)


def radial_bin_centers(r_bins: FloatArray) -> FloatArray:
    """Return geometric centers of radial bins.

    Args:
        r_bins: Radial bin edges.

    Returns:
        Geometric mean of each pair of neighboring radial bin edges.
    """
    r_bins = validate_positive_strictly_increasing_1d_array(r_bins, "r_bins")
    return np.sqrt(r_bins[1:] * r_bins[:-1])


RadialWeightMethod = Literal["gradient", "voronoi", "polynomial"]


def _validate_radial_weight_method(method: str) -> None:
    """Validate the radial integration weight method."""
    if method not in ("gradient", "voronoi", "polynomial"):
        raise ValueError("radial_weight_method must be 'gradient', 'voronoi', or 'polynomial'.")


def _polynomial_gradient(values: FloatArray) -> FloatArray:
    """Estimate grid spacing using DerivKit local polynomial regression.

    Args:
        values: Grid coordinates indexed by sample position.

    Returns:
        Derivative of the coordinates with respect to sample index.
    """

    sample_indices = np.arange(values.size, dtype=float)
    stencil_size = min(9, values.size)
    stencil_start = np.clip(
        np.arange(values.size) - stencil_size // 2,
        0,
        values.size - stencil_size,
    )
    polynomial_degree = min(3, stencil_size - 1)
    gradient = np.empty_like(values)
    for position, start in enumerate(stencil_start):
        local_indices = np.arange(start, start + stencil_size)
        coefficients, _, _ = centered_polyfit_least_squares(
            sample_indices[position],
            sample_indices[local_indices],
            values[local_indices, None],
            polynomial_degree,
        )
        gradient[position] = coefficients[1, 0]
    return gradient


def radial_weights(
    r: FloatArray,
    r_bins: FloatArray | None = None,
    *,
    radial_weight_method: RadialWeightMethod = "voronoi",
) -> FloatArray:
    r"""Return radial averaging weights.

    The weights represent the radial measure used when averaging projected
    radial quantities over annular bins.

    Args:
        r: Radial grid.
        r_bins: Radial bin edges, required for Voronoi weights.
        radial_weight_method: ``gradient`` uses NumPy spacing on the union
            grid; ``polynomial`` uses DerivKit local cubic regression on
            up to nine samples on the combined grid; ``voronoi`` integrates clipped
            midpoint cells exactly with respect to the annular measure.

    Returns:
        Radial weights proportional to :math:`r\\,dr`. If ``r_bins`` is
        provided and the method is ``voronoi``, the result has shape
        ``(n_bins, n_r)`` and contains the
        measure of each radial point's Voronoi cell intersected with each
        bin.
    """
    _validate_radial_weight_method(radial_weight_method)
    if r_bins is None:
        if radial_weight_method == "voronoi":
            raise ValueError("r_bins is required for Voronoi radial weights.")
        if radial_weight_method == "polynomial":
            return r * _polynomial_gradient(r)
        return r * np.gradient(r)

    if radial_weight_method != "voronoi":
        r_union = np.union1d(r, r_bins)
        dr_union = (
            np.gradient(r_union)
            if radial_weight_method == "gradient"
            else _polynomial_gradient(r_union)
        )
        return r * dr_union[np.searchsorted(r_union, r)]

    cell_midpoints = 0.5 * (r[:-1] + r[1:])
    cell_lower = np.concatenate(([-np.inf], cell_midpoints))
    cell_upper = np.concatenate((cell_midpoints, [np.inf]))
    weights = np.empty((r_bins.size - 1, r.size), dtype=float)

    for bin_axis, (bin_lower, bin_upper) in enumerate(zip(r_bins[:-1], r_bins[1:], strict=False)):
        clipped_lower = np.maximum(cell_lower, bin_lower)
        clipped_upper = np.minimum(cell_upper, bin_upper)
        np.subtract(
            clipped_upper**2,
            clipped_lower**2,
            out=weights[bin_axis],
        )
        np.maximum(weights[bin_axis], 0.0, out=weights[bin_axis])
        weights[bin_axis] *= 0.5

    return weights


def _outer_product(values: FloatArray, ndim: int) -> FloatArray:
    """Return radial weights for a matrix or higher-order tensor.

    Args:
        values: One-dimensional radial weights.
        ndim: Number of radial axes.

    Returns:
        Repeated outer product of ``values`` with one factor per radial axis.
    """
    is_positive_integer(ndim)

    result = values

    for _ in range(ndim - 1):
        result = np.multiply.outer(result, values)

    return result


def _bin_radial_matrix(
    r: ArrayLike,
    matrix: FloatArray,
    r_bins: ArrayLike,
    *,
    radial_weight_method: RadialWeightMethod,
) -> tuple[FloatArray, FloatArray]:
    """Validate sampled radial data and average it in annular bins."""
    r_arr = as_1d_float_array(r, "r")
    r_bins_arr = as_1d_float_array(r_bins, "r_bins")
    matrix_arr = np.asarray(matrix, dtype=float)

    validate_strictly_increasing(r_arr, "r")
    validate_strictly_increasing(r_bins_arr, "r_bins")
    validate_interpolation_within_bounds(r_bins_arr, r_arr, "r_bins")

    if np.any(r_bins_arr <= 0.0):
        raise ValueError("r_bins must contain only positive values.")
    if matrix_arr.ndim == 0:
        raise ValueError("matrix must have at least one dimension.")
    if np.any(~np.isfinite(matrix_arr)):
        raise ValueError("matrix must contain only finite values.")

    expected_shape = tuple([r_arr.size] * matrix_arr.ndim)
    if matrix_arr.shape != expected_shape:
        raise ValueError(f"matrix shape must be {expected_shape}. Got {matrix_arr.shape}.")

    return compute_bin_radial_matrix(
        r_arr,
        matrix_arr,
        r_bins_arr,
        radial_weight_method=radial_weight_method,
    )


def compute_bin_radial_matrix(
    r: FloatArray,
    matrix: FloatArray,
    r_bins: FloatArray,
    *,
    radial_weight_method: RadialWeightMethod = "voronoi",
) -> tuple[FloatArray, FloatArray]:
    """Average a radial matrix or tensor into radial bins.

    Each axis of ``matrix`` is interpreted as a radial coordinate sampled on
    the same grid ``r``. The returned quantity is the annular average of
    the input matrix or tensor.

    Gradient and polynomial methods assign each sample to a single left-inclusive,
    right-exclusive bin. Voronoi cells crossing a bin edge contribute to
    both neighboring bins, assuming piecewise-constant sample values.

    Args:
        r: Radial grid associated with each axis of ``matrix``.
        matrix: Radial matrix or tensor to bin.
        r_bins: Radial bin edges.
        radial_weight_method: ``gradient``, ``voronoi``, or ``polynomial``.

    Returns:
        Radial bin centers and the binned matrix or tensor.
    """
    ndim = matrix.ndim
    centers = radial_bin_centers(r_bins)

    weights = radial_weights(r, r_bins=r_bins, radial_weight_method=radial_weight_method)
    if radial_weight_method == "voronoi":
        weighted_membership = weights
    else:
        bin_index = np.digitize(r, r_bins) - 1
        weighted_membership = (np.arange(centers.size)[:, None] == bin_index[None, :]) * weights[
            None, :
        ]
    bin_weight_sums = np.sum(weighted_membership, axis=1)

    if np.any(bin_weight_sums == 0.0):
        raise ValueError("At least one radial bin has zero radial support.")

    radial_axes = list(range(ndim))
    bin_axes = list(range(ndim, 2 * ndim))
    einsum_args: list[object] = [matrix, radial_axes]
    for radial_axis, bin_axis in zip(radial_axes, bin_axes, strict=False):
        einsum_args.extend([weighted_membership, [bin_axis, radial_axis]])
    einsum_args.append(bin_axes)

    binned_sum = np.einsum(*einsum_args)
    norm = _outer_product(bin_weight_sums, ndim)

    if np.any(norm == 0.0):
        raise ValueError("At least one radial bin has zero radial support.")

    binned = binned_sum / norm
    return centers, binned


def apply_taper_spectrum(
    k: FloatArray,
    pk: FloatArray,
    large_k_lower: float | None = None,
    large_k_upper: float | None = None,
    low_k_lower: float | None = None,
    low_k_upper: float | None = None,
) -> FloatArray:
    """Return a smoothly tapered power spectrum.

    Applies cosine windows at the low and high wavenumber boundaries.
    Automatically inferred taper intervals span at most a factor of two
    in wavenumber at each boundary.

    Args:
        k: Wavenumber grid.
        pk: Power spectrum values evaluated on ``k``.
        large_k_lower: Wavenumber where high-k suppression begins.
        large_k_upper: Wavenumber above which the spectrum is set to zero.
        low_k_lower: Wavenumber below which the spectrum is set to zero.
        low_k_upper: Wavenumber where low-k suppression ends.

    Returns:
        Power spectrum with smooth low-k and high-k suppression applied.

    Raises:
        ValueError: If taper limits are invalid or the two intervals overlap.
    """
    k = as_1d_float_array(k, "k")
    pk_out = np.copy(as_1d_float_array(pk, "pk"))

    if any(limit is None for limit in (large_k_lower, large_k_upper, low_k_lower, low_k_upper)):
        validate_positive_strictly_increasing_1d_array(k, "k")

        k_min, k_max = float(k[0]), float(k[-1])
        factor = min(2.0, (k_max / k_min) ** 0.25)

        if low_k_lower is None:
            low_k_lower = k_min
        if low_k_upper is None:
            low_k_upper = k_min * factor
        if large_k_lower is None:
            large_k_lower = k_max / factor
        if large_k_upper is None:
            large_k_upper = k_max

    validate_nonnegative_scalar(large_k_lower, "large_k_lower")
    validate_nonnegative_scalar(large_k_upper, "large_k_upper")
    validate_nonnegative_scalar(low_k_lower, "low_k_lower")
    validate_nonnegative_scalar(low_k_upper, "low_k_upper")

    if large_k_upper <= large_k_lower:
        raise ValueError("large_k_upper must be larger than large_k_lower.")
    if low_k_upper <= low_k_lower:
        raise ValueError("low_k_upper must be larger than low_k_lower.")
    if low_k_upper > large_k_lower:
        raise ValueError("low_k_upper must be smaller than large_k_lower.")

    high = k > large_k_lower

    phase = (k[high] - large_k_lower) / (large_k_upper - large_k_lower) * np.pi / 2.0
    pk_out[high] *= np.cos(phase)
    pk_out[k > large_k_upper] = 0.0

    low = k < low_k_upper
    pk_out[low] *= np.cos((k[low] - low_k_upper) / (low_k_upper - low_k_lower) * np.pi / 2.0)
    pk_out[k < low_k_lower] = 0.0

    return pk_out
