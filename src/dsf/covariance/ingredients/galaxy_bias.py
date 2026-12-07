"""Galaxy bias models for covariance calculations."""

from __future__ import annotations

import numpy as np
import pyccl as ccl

from dsf.utils.converters import redshift_to_scale_factor
from dsf.utils.types import ArrayLike, FloatArray
from dsf.utils.validators import (
    validate_nonnegative_1d_array,
    validate_positive_scalar,
)

__all__ = [
    "linear_galaxy_bias",
]


def linear_galaxy_bias(
    cosmo: ccl.Cosmology,
    z_bin_centers: ArrayLike,
    *,
    bias_prefactor: float = 1.0,
) -> FloatArray:
    """Evaluate an inverse-growth galaxy bias model at lens bin centers.

    Uses the CCL linear growth factor normalized at the present epoch.

    Args:
        cosmo: CCL cosmology.
        z_bin_centers: Lens bin center redshifts.
        bias_prefactor: Dimensionless bias normalization.

    Returns:
        Galaxy bias at each lens bin center.
    """
    validate_positive_scalar(bias_prefactor, "bias_prefactor")

    z = validate_nonnegative_1d_array(z_bin_centers, "z_bin_centers")
    scale_factor = redshift_to_scale_factor(z)

    growth_factor = np.asarray(ccl.growth_factor(cosmo, scale_factor), dtype=float)

    if not np.all(np.isfinite(growth_factor)) or np.any(growth_factor <= 0.0):
        raise ValueError("growth_factor must contain only positive finite values.")

    galaxy_bias = bias_prefactor / growth_factor

    return np.asarray(galaxy_bias, dtype=float)
