"""Validation of numerical arrays, physical parameters, and forecast inputs."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike

from dsf.utils.types import BinPairs, FloatArray

__all__ = [
    "as_1d_float_array",
    "as_2d_float_array",
    "is_non_negative_integer",
    "is_positive_integer",
    "normalize_axis",
    "occupied_redshift_range_from_nz",
    "validate_1d_pair",
    "validate_bin_pair",
    "validate_covariance_matrix",
    "validate_finite_scalar",
    "validate_forecast_vector_and_covariance",
    "validate_hankel_1d_grid_spacing",
    "validate_integration_axis",
    "validate_interpolation_within_bounds",
    "validate_joint_covariance_blocks",
    "validate_nonnegative_1d_array",
    "validate_nonnegative_scalar",
    "validate_parameter_names",
    "validate_positive_1d_array",
    "validate_positive_scalar",
    "validate_positive_strictly_increasing_1d_array",
    "validate_power_spectrum_inputs",
    "validate_redshift_distribution",
    "validate_redshift_edges",
    "validate_redshift_pair",
    "validate_pk2d_grids",
    "validate_scale_factor",
    "validate_strictly_increasing",
]


def validate_finite_scalar(value: float, name: str) -> None:
    """Require a finite scalar.

    Args:
        value: Scalar to validate.
        name: Parameter name for error messages.

    Raises:
        ValueError: If the value is not finite.
    """
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def validate_positive_scalar(value: float, name: str) -> None:
    """Require a finite, strictly positive scalar.

    Args:
        value: Scalar to validate.
        name: Parameter name for error messages.

    Raises:
        ValueError: If the value is not finite or strictly positive.
    """
    validate_finite_scalar(value, name)

    if value <= 0.0:
        raise ValueError(f"{name} must be positive.")


def validate_nonnegative_scalar(value: float, name: str) -> None:
    """Require a finite, nonnegative scalar.

    Args:
        value: Scalar to validate.
        name: Parameter name for error messages.

    Raises:
        ValueError: If the value is not finite or is negative.
    """
    validate_finite_scalar(value, name)

    if value < 0.0:
        raise ValueError(f"{name} must be non-negative.")


def validate_scale_factor(a: float) -> None:
    """Validate a cosmological scale factor.

    Args:
        a: Scale factor.

    Raises:
        ValueError: If the scale factor is not finite or does not
            satisfy ``0 < a <= 1``.
    """
    validate_finite_scalar(a, "a")

    if a <= 0.0 or a > 1.0:
        raise ValueError("a must satisfy 0 < a <= 1.")


def validate_redshift_pair(z_lens: float, z_source: float) -> None:
    """Require the source to lie behind the lens.

    Args:
        z_lens: Lens redshift.
        z_source: Source redshift.

    Raises:
        ValueError: If either redshift is not finite, the lens
            redshift is negative, or the source redshift does not
            exceed the lens redshift.
    """
    validate_nonnegative_scalar(z_lens, "z_lens")
    validate_finite_scalar(z_source, "z_source")

    if z_source <= z_lens:
        raise ValueError("z_source must be greater than z_lens.")


def as_1d_float_array(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 1,
) -> FloatArray:
    """Convert values to a finite one-dimensional float array.

    Args:
        values: Input values.
        name: Array name for error messages.
        min_size: Minimum number of elements.

    Raises:
        ValueError: If the array has an invalid dimension, contains
            too few elements, or contains nonfinite values.
    """
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional. Got shape {array.shape}.")
    if array.size < min_size:
        raise ValueError(f"{name} must contain at least {min_size} values.")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def as_2d_float_array(
    values: ArrayLike,
    name: str,
) -> FloatArray:
    """Convert values to a finite two-dimensional float array.

    Args:
        values: Input values.
        name: Array name for error messages.

    Raises:
        ValueError: If the array is not two-dimensional or contains
            nonfinite values.
    """
    array = np.asarray(values, dtype=float)

    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional. Got shape {array.shape}.")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def validate_positive_1d_array(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 1,
) -> FloatArray:
    """Convert values to a finite, strictly positive one-dimensional array.

    Args:
        values: Input values.
        name: Array name for error messages.
        min_size: Minimum number of elements.

    Raises:
        ValueError: If the array is invalid or contains nonpositive values.
    """
    array = as_1d_float_array(values, name, min_size=min_size)

    if np.any(array <= 0.0):
        raise ValueError(f"{name} must contain only positive values.")

    return array


def validate_nonnegative_1d_array(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 1,
) -> FloatArray:
    """Convert values to a finite, nonnegative one-dimensional array.

    Args:
        values: Input values.
        name: Array name for error messages.
        min_size: Minimum number of elements.

    Raises:
        ValueError: If the array is invalid or contains negative values.
    """
    array = as_1d_float_array(values, name, min_size=min_size)

    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative.")

    return array


def validate_strictly_increasing(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 2,
) -> FloatArray:
    """Convert values to a finite, strictly increasing one-dimensional array.

    Args:
        values: Input values.
        name: Array name for error messages.
        min_size: Minimum number of elements.

    Raises:
        ValueError: If the array is invalid or not strictly increasing.
    """
    array = as_1d_float_array(values, name, min_size=min_size)

    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")

    return array


def validate_positive_strictly_increasing_1d_array(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 2,
) -> FloatArray:
    """Convert values to a positive, strictly increasing one-dimensional array.

    Args:
        values: Input coordinates.
        name: Array name for error messages.
        min_size: Minimum number of elements.

    Raises:
        ValueError: If the array is invalid, contains nonpositive values,
            or is not strictly increasing.
    """
    array = validate_positive_1d_array(values, name, min_size=min_size)

    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")

    return array


def validate_1d_pair(
    x: ArrayLike,
    y: ArrayLike,
    *,
    x_name: str = "x",
    y_name: str = "y",
) -> None:
    """Validate two finite one-dimensional arrays with matching shapes.

    Args:
        x: Strictly increasing coordinates.
        y: Values evaluated on ``x``.
        x_name: Coordinate array name for error messages.
        y_name: Value array name for error messages.

    Raises:
        ValueError: If either array is invalid, their shapes differ,
            or the coordinates are not strictly increasing.
    """
    x_arr = validate_strictly_increasing(x, x_name, min_size=1)
    y_arr = as_1d_float_array(y, y_name, min_size=1)

    if x_arr.shape != y_arr.shape:
        raise ValueError(
            f"{x_name} and {y_name} must have matching shapes. Got {x_arr.shape} and {y_arr.shape}."
        )


def validate_joint_covariance_blocks(
    cov_gm_gm: ArrayLike,
    cov_gg_gg: ArrayLike,
    cov_gm_gg: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate the dimensions of joint covariance blocks.

    Args:
        cov_gm_gm: Galaxy-matter auto-covariance block.
        cov_gg_gg: Galaxy-galaxy auto-covariance block.
        cov_gm_gg: Cross-covariance block between the two signals.

    Returns:
        The three covariance blocks in the supplied order.

    Raises:
        ValueError: If any block is not finite or two-dimensional,
            either auto-covariance block is not square, or the
            cross-covariance dimensions are incompatible.

    Notes:
        Symmetry and positive definiteness are not checked.
    """
    cov_gm_gm_arr = as_2d_float_array(cov_gm_gm, "cov_gm_gm")
    cov_gg_gg_arr = as_2d_float_array(cov_gg_gg, "cov_gg_gg")
    cov_gm_gg_arr = as_2d_float_array(cov_gm_gg, "cov_gm_gg")

    if cov_gm_gm_arr.shape[0] != cov_gm_gm_arr.shape[1]:
        raise ValueError("cov_gm_gm must be square.")
    if cov_gg_gg_arr.shape[0] != cov_gg_gg_arr.shape[1]:
        raise ValueError("cov_gg_gg must be square.")

    expected_cross_shape = (
        cov_gm_gm_arr.shape[0],
        cov_gg_gg_arr.shape[0],
    )

    if cov_gm_gg_arr.shape != expected_cross_shape:
        raise ValueError(
            "cov_gm_gg has incompatible shape. "
            f"Expected {expected_cross_shape}, got {cov_gm_gg_arr.shape}."
        )

    return cov_gm_gm_arr, cov_gg_gg_arr, cov_gm_gg_arr


def normalize_axis(axis: int, ndim: int) -> int:
    """Convert an axis index to its nonnegative equivalent.

    Args:
        axis: Axis index, allowing negative indexing.
        ndim: Number of array dimensions.

    Raises:
        ValueError: If ``ndim`` is not positive or the axis is out of bounds.
    """
    if ndim <= 0:
        raise ValueError("ndim must be positive.")
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of bounds for an array with {ndim} dimensions.")

    return axis % ndim


def validate_integration_axis(
    values: ArrayLike,
    x: ArrayLike,
    *,
    axis: int = -1,
) -> None:
    """Validate coordinates against an array integration axis.

    Args:
        values: Values to integrate.
        x: Finite, strictly increasing integration coordinates.
        axis: Integration axis of ``values``.

    Raises:
        ValueError: If the coordinates or axis are invalid, or their
            dimensions are incompatible.

    Notes:
        The finiteness of ``values`` is not checked.
    """
    values_arr = np.asarray(values, dtype=float)
    x_arr = validate_strictly_increasing(x, "x", min_size=2)

    if values_arr.ndim == 0:
        raise ValueError("values must have at least one dimension.")

    axis = normalize_axis(axis, values_arr.ndim)

    if values_arr.shape[axis] != x_arr.size:
        raise ValueError(
            "x length must match the integration axis of values. "
            f"Got x.size={x_arr.size} and values.shape[{axis}]="
            f"{values_arr.shape[axis]}."
        )


def validate_power_spectrum_inputs(
    k: ArrayLike,
    pk: ArrayLike,
    *,
    k_name: str = "k",
    pk_name: str = "pk",
) -> None:
    """Validate a tabulated one-dimensional power spectrum.

    Args:
        k: Positive, strictly increasing wavenumbers.
        pk: Power spectrum values evaluated on ``k``.
        k_name: Wavenumber array name for error messages.
        pk_name: Spectrum array name for error messages.

    Raises:
        ValueError: If either array is invalid or their shapes differ.

    Notes:
        Signed power spectra are supported.
    """
    k_arr = validate_positive_strictly_increasing_1d_array(
        k,
        k_name,
        min_size=2,
    )
    pk_arr = as_1d_float_array(pk, pk_name, min_size=2)

    if pk_arr.shape != k_arr.shape:
        raise ValueError(
            f"{k_name} and {pk_name} must have matching shapes. "
            f"Got {k_arr.shape} and {pk_arr.shape}."
        )


def validate_redshift_edges(
    z_min: float,
    z_max: float,
    *,
    z_min_name: str = "z_min",
    z_max_name: str = "z_max",
) -> None:
    """Validate the boundaries of a redshift interval.

    Args:
        z_min: Lower redshift edge.
        z_max: Upper redshift edge.
        z_min_name: Lower edge name for error messages.
        z_max_name: Upper edge name for error messages.

    Raises:
        ValueError: If the edges are not finite or do not satisfy
            ``0 <= z_min < z_max``.
    """
    validate_nonnegative_scalar(z_min, z_min_name)
    validate_finite_scalar(z_max, z_max_name)

    if z_max <= z_min:
        raise ValueError(f"{z_max_name} must be greater than {z_min_name}.")


def validate_redshift_distribution(
    z: ArrayLike,
    nz: ArrayLike,
    *,
    name: str = "nz",
) -> tuple[FloatArray, FloatArray]:
    """Validate a tabulated redshift distribution.

    Args:
        z: Nonnegative, strictly increasing redshift grid.
        nz: Nonnegative distribution values evaluated on ``z``.
        name: Distribution name for error messages.

    Returns:
        Redshift grid and corresponding distribution values.

    Raises:
        ValueError: If either array is invalid or their shapes differ.

    Notes:
        Normalization and positive integrated support are not checked.
    """
    z_arr = validate_strictly_increasing(z, "z", min_size=2)
    nz_arr = validate_nonnegative_1d_array(nz, name, min_size=2)

    if z_arr.shape != nz_arr.shape:
        raise ValueError(
            f"z and {name} must have matching shapes. Got {z_arr.shape} and {nz_arr.shape}."
        )
    if np.any(z_arr < 0.0):
        raise ValueError("z must be non-negative.")

    return z_arr, nz_arr


def is_non_negative_integer(value: float | int) -> bool:
    """Return whether a value represents a nonnegative integer."""
    value_float = float(value)
    return value_float >= 0.0 and value_float.is_integer()


def is_positive_integer(value: float | int) -> bool:
    """Return whether a value represents a strictly positive integer."""
    value_float = float(value)
    return value_float > 0.0 and value_float.is_integer()


def occupied_redshift_range_from_nz(
    z: ArrayLike,
    nz: ArrayLike,
    *,
    threshold: float = 0.0,
    name: str = "nz",
) -> tuple[float, float]:
    """Determine the occupied redshift range of a distribution.

    Args:
        z: Redshift grid.
        nz: Distribution values evaluated on ``z``.
        threshold: Distribution values must exceed this threshold
            to be considered occupied.
        name: Distribution name for error messages.

    Returns:
        First and last occupied redshift grid points.

    Raises:
        ValueError: If the distribution or threshold is invalid,
            or fewer than two grid points exceed the threshold.

    Notes:
        The boundaries are grid points, not interpolated threshold
        crossings or explicit tomographic bin edges.
    """
    validate_nonnegative_scalar(threshold, "threshold")

    z_arr, nz_arr = validate_redshift_distribution(
        z,
        nz,
        name=name,
    )

    occupied = nz_arr > threshold

    if np.count_nonzero(occupied) < 2:
        raise ValueError(f"{name} must be non-zero in at least two redshift cells.")

    z_used = z_arr[occupied]

    return float(z_used[0]), float(z_used[-1])


def validate_forecast_vector_and_covariance(
    data_vector: ArrayLike,
    covariance: ArrayLike,
    *,
    data_vector_name: str = "data_vector",
    covariance_name: str = "covariance",
) -> tuple[FloatArray, FloatArray]:
    """Validate a forecast data vector and its covariance dimensions.

    Args:
        data_vector: Forecast data vector.
        covariance: Forecast covariance matrix.
        data_vector_name: Data vector name for error messages.
        covariance_name: Covariance name for error messages.

    Returns:
        Validated data vector and covariance matrix.

    Raises:
        ValueError: If either array is invalid or the covariance
            shape does not match the data vector length.

    Notes:
        Covariance symmetry and positive definiteness are not checked.
    """
    data_vector_arr = as_1d_float_array(data_vector, data_vector_name, min_size=1)
    covariance_arr = as_2d_float_array(covariance, covariance_name)

    expected_shape = (data_vector_arr.size, data_vector_arr.size)

    if covariance_arr.shape != expected_shape:
        raise ValueError(
            f"{covariance_name} shape does not match {data_vector_name}. "
            f"Expected {expected_shape}, got {covariance_arr.shape}."
        )

    return data_vector_arr, covariance_arr


def validate_parameter_names(
    parameter_names: Iterable[str] | None,
    theta0: ArrayLike,
    *,
    parameter_names_name: str = "parameter_names",
    theta0_name: str = "theta0",
) -> tuple[str, ...]:
    """Validate parameter names against a fiducial parameter vector.

    Args:
        parameter_names: Ordered forecast parameter names.
        theta0: Fiducial parameter values.
        parameter_names_name: Parameter names label for error messages.
        theta0_name: Fiducial vector name for error messages.

    Raises:
        ValueError: If the fiducial vector is invalid, names are missing,
            empty, duplicated, contain surrounding whitespace, or
            do not match the vector length.
        TypeError: If parameter names are not an iterable of strings
            or are supplied as a single string or bytes object.
    """
    theta0_arr = as_1d_float_array(theta0, theta0_name, min_size=1)

    if not np.all(np.isfinite(theta0_arr)):
        raise ValueError(f"{theta0_name} must contain finite values.")

    if parameter_names is None:
        raise ValueError(f"{parameter_names_name} must be supplied.")

    if isinstance(parameter_names, (str, bytes)):
        raise TypeError(f"{parameter_names_name} must be a sequence of strings.")

    names = tuple(parameter_names)

    if any(not isinstance(name, str) for name in names):
        raise TypeError(f"{parameter_names_name} must contain only strings.")

    if any(not name or name != name.strip() for name in names):
        raise ValueError(
            f"{parameter_names_name} must contain nonempty names without "
            "leading or trailing whitespace."
        )

    if len(names) != theta0_arr.size:
        raise ValueError(
            f"{parameter_names_name} must have the same length as {theta0_name}. "
            f"Got {len(names)} names for {theta0_arr.size} parameters."
        )

    if len(set(names)) != len(names):
        raise ValueError(f"{parameter_names_name} must contain unique names.")

    return names


def validate_hankel_1d_grid_spacing(
    input_values: ArrayLike,
    name: str = "k",
) -> FloatArray:
    """Validate a uniformly logarithmic Hankel transform grid.

    Args:
        input_values: Positive, strictly increasing k or ell grid.
        name: Grid name for error messages.

    Raises:
        ValueError: If the grid is invalid or its logarithmic
            spacing is not uniform within NumPy's allclose tolerance.
    """
    x_arr = validate_positive_strictly_increasing_1d_array(input_values, name, min_size=2)

    lnx = np.log(x_arr)
    dlnx = np.diff(lnx)
    if not np.allclose(dlnx, dlnx[0]):
        raise ValueError(f"{name} must have uniform logarithmic spacing for Hankel transforms.")

    return x_arr


def validate_interpolation_within_bounds(
    x_eval: ArrayLike,
    x_data: ArrayLike,
    name: str,
) -> FloatArray:
    """Require interpolation coordinates to lie within the data grid.

    Args:
        x_eval: Evaluation coordinates.
        x_data: Tabulated coordinates, assumed to be increasing.
        name: Coordinate name for error messages.

    Returns:
        Validated evaluation coordinates.

    Raises:
        ValueError: If either array is invalid or evaluation
            coordinates lie outside the first and last data points.

    Notes:
        The ordering of the data grid is not independently validated.
    """
    x_eval_arr = as_1d_float_array(x_eval, f"{name}_eval", min_size=1)
    x_data_arr = as_1d_float_array(x_data, f"{name}_data", min_size=2)

    if not np.all((x_eval_arr >= x_data_arr[0]) & (x_eval_arr <= x_data_arr[-1])):
        raise ValueError(f"Requested interpolation values for {name} lie outside the data grid.")

    return x_eval_arr


def validate_bin_pair(
    lens_bin_index: int,
    source_bin_index: int,
    bin_pairs: BinPairs,
) -> None:
    """Require a lens-source bin pair to belong to the selected tomography.

    Args:
        lens_bin_index: Original lens bin index.
        source_bin_index: Original source bin index.
        bin_pairs: Selected lens-source bin pairs.

    Raises:
        ValueError: If the requested pair is not selected.
    """
    pair = (int(lens_bin_index), int(source_bin_index))

    if pair not in bin_pairs:
        raise ValueError(
            f"Bin pair {pair} is not among the selected bin pairs: "
            f"{bin_pairs}. Indices refer to the original tomographic bins."
        )


def validate_pk2d_grids(
    k_array: ArrayLike,
    a_array: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Validate wavenumber and scale factor grids for CCL spectra.

    Args:
        k_array: Positive, strictly increasing wavenumbers.
        a_array: Strictly increasing scale factors satisfying
            ``0 < a <= 1``.

    Returns:
        Validated wavenumber and scale factor grids.

    Raises:
        ValueError: If either grid is invalid or contains fewer
            than two points.
    """
    k_arr = validate_positive_strictly_increasing_1d_array(k_array, "k_array", min_size=2)
    a_arr = validate_positive_strictly_increasing_1d_array(a_array, "a_array", min_size=2)

    for a in a_arr:
        validate_scale_factor(float(a))

    return k_arr, a_arr


def validate_covariance_matrix(covariance: FloatArray) -> FloatArray:
    """Return a finite, square float matrix with a strictly positive diagonal."""
    covariance_arr = np.asarray(covariance, dtype=float)

    if covariance_arr.ndim != 2:
        raise ValueError("covariance must be two-dimensional.")
    if covariance_arr.shape[0] != covariance_arr.shape[1]:
        raise ValueError("covariance must be square.")
    if np.any(~np.isfinite(covariance_arr)):
        raise ValueError("covariance must contain only finite values.")
    if np.any(np.diag(covariance_arr) <= 0.0):
        raise ValueError("covariance diagonal must contain only positive values.")

    return covariance_arr
