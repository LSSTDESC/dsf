"""Interpolation scripts for Delta Sigma calculations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from binny.utils.broadcasting import as_per_bin

from .types import FloatArray, RedshiftDependent, TomographicParameter
from .validators import (
    as_1d_float_array,
    validate_finite_scalar,
    validate_interpolation_within_bounds,
    validate_nonnegative_1d_array,
    validate_positive_1d_array,
    validate_positive_strictly_increasing_1d_array,
    validate_strictly_increasing,
)

__all__ = [
    "evaluate_redshift_dependent",
    "evaluate_tomographic_parameter",
    "interpolate_linear",
    "interpolate_loglog",
]


def interpolate_linear(
    x: FloatArray,
    xp: FloatArray,
    fp: FloatArray,
    *,
    x_name: str = "x",
    xp_name: str = "xp",
    fp_name: str = "fp",
) -> FloatArray:
    """Interpolate a 1D function linearly between tabulated points.

    Args:
        x: requested interpolation points of the independent variable.
        xp: tabulated points of the independent variable.
        fp: tabulated points of the dependent variable.
        x_name: Name of the independent variable for error messages.
        xp_name: Name of the independent variable grid for error messages.
        fp_name: Name of the dependent variable grid for error messages.

    Returns:
        Interpolated values of the dependent variable at the requested points.
    """
    xp_arr = validate_strictly_increasing(xp, xp_name)
    x_arr = validate_interpolation_within_bounds(x, xp, x_name)
    fp_arr = as_1d_float_array(fp, fp_name)

    return np.interp(x_arr, xp_arr, fp_arr)


def interpolate_loglog(
    x: FloatArray,
    xp: FloatArray,
    fp: FloatArray,
    *,
    x_name: str = "x",
    xp_name: str = "xp",
    fp_name: str = "fp",
) -> FloatArray:
    """Interpolate a 1D function on a log-log scale between tabulated points.

    Args:
        x: requested interpolation points of the independent variable.
        xp: tabulated points of the independent variable.
        fp: tabulated points of the dependent variable.
        x_name: Name of the independent variable for error messages.
        xp_name: Name of the independent variable grid for error messages.
        fp_name: Name of the dependent variable grid for error messages.

    Returns:
        Interpolated values of the dependent variable at the requested points.
    """
    xp_arr = validate_positive_strictly_increasing_1d_array(xp, xp_name)
    x_arr = validate_interpolation_within_bounds(x, xp, x_name)
    fp_arr = validate_positive_1d_array(fp, fp_name)

    log_x = np.log(x_arr)
    log_xp = np.log(xp_arr)
    log_fp = np.log(fp_arr)

    log_interp = np.interp(log_x, log_xp, log_fp)

    return np.exp(log_interp)


def evaluate_redshift_dependent(
    z: FloatArray,
    parameter: RedshiftDependent,
    *,
    name: str,
) -> FloatArray:
    """Evaluate a constant or redshift-dependent physical parameter.

    Tabulated parameters are linearly interpolated in redshift, with
    constant continuation beyond the supplied redshift grid.

    Args:
        z: One-dimensional evaluation redshifts.
        parameter: Scalar parameter or tuple of redshifts and parameter
            values. Tabulated redshifts must be strictly increasing.
        name: Parameter name used in error messages.

    Returns:
        Parameter values evaluated at each requested redshift, with
        the same shape as ``z`` and units as the input parameter.

    Raises:
        ValueError: If redshifts or parameter values are invalid.
    """
    z_arr = validate_nonnegative_1d_array(z, "z")

    if not isinstance(parameter, tuple):
        if np.ndim(parameter) != 0:
            raise ValueError(f"{name} must be a scalar or a tuple (z, values).")

        validate_finite_scalar(parameter, name)
        return np.full(z_arr.shape, float(parameter))

    if len(parameter) != 2:
        raise ValueError(f"{name} must be a scalar or a tuple (z, values).")

    z_grid = validate_nonnegative_1d_array(
        parameter[0],
        f"{name} redshifts",
        min_size=2,
    )

    z_grid = validate_strictly_increasing(
        z_grid,
        f"{name} redshifts",
    )

    values = as_1d_float_array(
        parameter[1],
        f"{name} values",
    )

    if values.shape != z_grid.shape:
        raise ValueError(f"{name} values must match the redshift grid.")

    return np.interp(z_arr, z_grid, values)


def evaluate_tomographic_parameter(
    z: FloatArray,
    parameter: TomographicParameter,
    *,
    bin_index: int,
    bin_indices: Sequence[int],
    name: str,
) -> FloatArray:
    """Evaluate a physical parameter for a tomographic population.

    Args:
        z: One-dimensional evaluation redshifts.
        parameter: Shared scalar, shared redshift-dependent tuple,
            per-bin constants, or mapping of bin indices to scalar
            or redshift-dependent values.
        bin_index: Index of the requested tomographic bin.
        bin_indices: Ordered indices of all tomographic bins.
            Per-bin sequences follow this ordering.
        name: Parameter name used in error messages.

    Returns:
        Parameter values evaluated at each redshift for the requested
        bin, with the same shape as ``z`` and units as the input parameter.

    Raises:
        ValueError: If the bin indices or parameter configuration are invalid.
    """
    indices = list(bin_indices)

    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Bin indices must be nonempty and unique.")

    if bin_index not in indices:
        raise ValueError(f"Unknown bin index: {bin_index}.")

    if isinstance(parameter, Mapping):
        missing = set(indices) - set(parameter)
        unknown = set(parameter) - set(indices)

        if missing or unknown:
            raise ValueError(
                f"{name} has inconsistent bin indices: "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )

        value = parameter[bin_index]

    elif isinstance(parameter, (list, np.ndarray)):
        values = as_per_bin(parameter, len(indices), name)

        if np.any(~np.isfinite(np.asarray(values, dtype=float))):
            raise ValueError(f"{name} must contain only finite values.")

        value = values[indices.index(bin_index)]

    else:
        value = parameter

    return evaluate_redshift_dependent(z, value, name=name)
