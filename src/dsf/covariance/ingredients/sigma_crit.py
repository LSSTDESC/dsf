"""Critical-surface-density ingredients for Delta Sigma covariance calculations.

This module computes inverse comoving critical surface densities and effective
source-noise conversion factors for lens-source tomographic bin pairs.
"""

from __future__ import annotations

import numpy as np
import pyccl as ccl

from dsf.utils.converters import resolve_h
from dsf.utils.integrators import weighted_trapezoid_average
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    validate_finite_scalar,
    validate_nonnegative_1d_array,
    validate_redshift_distribution,
)

__all__ = [
    "effective_sigma_crit_squared",
    "sigma_crit_inverse_comoving",
    "sigma_crit_inverse_source_average",
    "sigma_crit_squared_inverse_source_average",
    "sigma_crit_squared_average",
    "effective_squared_sigma_crit",
]


def sigma_crit_inverse_comoving(
    cosmo: ccl.Cosmology,
    z_lens: float,
    z_source: FloatArray,
    *,
    h_ref: float | None = None,
) -> FloatArray:
    """Return the inverse comoving critical surface density for one lens redshift.

    Sources behind the lens receive non-zero lensing efficiency. Sources at or
    in front of the lens are assigned zero contribution.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift.
        z_source: Source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Inverse comoving critical surface density in
        ``pc^2 / (h Msun)`` evaluated on ``z_source``.
    """
    validate_finite_scalar(z_lens, "z_lens")

    if z_lens < 0.0:
        raise ValueError("z_lens must be non-negative.")

    z_source_arr = validate_nonnegative_1d_array(
        z_source,
        "z_source",
        min_size=1,
    )

    return _sigma_crit_inverse_grid(
        cosmo,
        np.array([z_lens], dtype=float),
        z_source_arr,
        h_ref=h_ref,
    )[0]


def sigma_crit_inverse_source_average(
    cosmo: ccl.Cosmology,
    *,
    z_lens: float,
    z_source: FloatArray,
    nz_source: FloatArray,
    h_ref: float | None = None,
) -> float:
    """Return the source-averaged inverse comoving critical surface density.

    This averages the lensing efficiency for a fixed lens redshift over the
    source redshift distribution.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift.
        z_source: Source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.
        nz_source: Source redshift distribution.

    Returns:
        Source-averaged inverse comoving critical surface density.
    """
    z_source_arr, nz_source_arr = validate_redshift_distribution(
        z_source,
        nz_source,
        name="nz_source",
    )

    sigma_inv = sigma_crit_inverse_comoving(cosmo, z_lens, z_source_arr, h_ref=h_ref)

    return float(weighted_trapezoid_average(z_source_arr, sigma_inv, nz_source_arr))


def sigma_crit_squared_inverse_source_average(
    cosmo: ccl.Cosmology,
    *,
    z_lens: float,
    z_source: FloatArray,
    nz_source: FloatArray,
    h_ref: float | None = None,
) -> float:
    """Return the source-averaged squared inverse comoving critical surface density.

    This averages the lensing efficiency squared for a fixed lens redshift over the
    source redshift distribution.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift.
        z_source: Source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.
        nz_source: Source redshift distribution.

    Returns:
        Source-averaged squared inverse comoving critical surface density.
    """
    z_source_arr, nz_source_arr = validate_redshift_distribution(
        z_source,
        nz_source,
        name="nz_source",
    )

    sigma_inv = sigma_crit_inverse_comoving(cosmo, z_lens, z_source_arr, h_ref=h_ref)

    return float(weighted_trapezoid_average(z_source_arr, sigma_inv**2, nz_source_arr))


def _sigma_crit_inverse_grid(
    cosmo: ccl.Cosmology,
    z_lens: FloatArray,
    z_source: FloatArray,
    *,
    h_ref: float | None = None,
) -> FloatArray:
    """Compute inverse critical surface densities on a lens-source grid.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift grid.
        z_source: Source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Inverse critical surface densities with shape
        ``(n_lens, n_source)``.
    """
    h = resolve_h(cosmo, h_ref)
    a_lens = 1.0 / (1.0 + z_lens)
    a_source = 1.0 / (1.0 + z_source)

    # Distinct redshifts can map to identical floating-point scale factors.
    valid = (a_source[None, :] < a_lens[:, None]) & (a_lens[:, None] < 1.0)

    sigma_inv = np.zeros(valid.shape, dtype=float)

    if not np.any(valid):
        return sigma_inv

    lens_indices, source_indices = np.nonzero(valid)

    dl = ccl.angular_diameter_distance(cosmo, a_lens)
    ds = ccl.angular_diameter_distance(cosmo, a_source)
    dls = ccl.angular_diameter_distance(
        cosmo,
        a_lens[lens_indices],
        a_source[source_indices],
    )

    constants = ccl.physical_constants
    prefactor = (
        4.0
        * np.pi
        * constants.GNEWT
        * constants.SOLAR_MASS
        / (constants.CLIGHT**2 * constants.MPC_TO_METER)
    )

    sigma_inv[valid] = (
        1.0e12
        * h
        * prefactor
        * dl[lens_indices]
        * dls
        / (a_lens[lens_indices] ** 2 * ds[source_indices])
    )

    return sigma_inv


def effective_sigma_crit_squared(
    cosmo: ccl.Cosmology,
    *,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    h_ref: float | None = None,
) -> float:
    r"""Return the inverse squared mean inverse critical surface density.

    This quantity converts source shape noise into Delta Sigma covariance units
    for a lens-source tomographic bin pair.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.
        nz_source: Source redshift distribution.

    Returns:
        Effective :math:`\Sigma_c^2` factor for the lens-source bin pair.
    """
    z_lens_arr, nz_lens_arr = validate_redshift_distribution(
        z_lens,
        nz_lens,
        name="nz_lens",
    )

    z_source_arr, nz_source_arr = validate_redshift_distribution(
        z_source,
        nz_source,
        name="nz_source",
    )

    sigma_inv = _sigma_crit_inverse_grid(
        cosmo,
        z_lens_arr,
        z_source_arr,
        h_ref=h_ref,
    )

    source_average = weighted_trapezoid_average(
        z_source_arr,
        sigma_inv,
        nz_source_arr,
        axis=1,
    )

    sigma_inv_avg = float(
        weighted_trapezoid_average(
            z_lens_arr,
            source_average,
            nz_lens_arr,
        )
    )

    if not np.isfinite(sigma_inv_avg) or sigma_inv_avg <= 0.0:
        raise ValueError("Average SigmaCrit inverse must be finite and positive.")

    return 1.0 / sigma_inv_avg**2


def effective_squared_sigma_crit(
    cosmo: ccl.Cosmology,
    *,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    h_ref: float | None = None,
) -> float:
    r"""Return the inverse of the averaged squared inverse critical surface density.

    This computes the inverse of the lens- and source-averaged
    :math:`\Sigma_{\mathrm{crit}}^{-2}`.

    This quantity converts source shape noise into Delta Sigma covariance units
    for a lens-source tomographic bin pair.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.
        nz_source: Source redshift distribution.

    Returns:
        Effective :math:`\Sigma_c^2` factor for the lens-source bin pair.
    """
    z_lens_arr, nz_lens_arr = validate_redshift_distribution(
        z_lens,
        nz_lens,
        name="nz_lens",
    )

    z_source_arr, nz_source_arr = validate_redshift_distribution(
        z_source,
        nz_source,
        name="nz_source",
    )

    sigma_inv = _sigma_crit_inverse_grid(
        cosmo,
        z_lens_arr,
        z_source_arr,
        h_ref=h_ref,
    )

    source_average = weighted_trapezoid_average(
        z_source_arr,
        sigma_inv**2,
        nz_source_arr,
        axis=1,
    )

    sigma_sq_inv_avg = float(
        weighted_trapezoid_average(
            z_lens_arr,
            source_average,
            nz_lens_arr,
        )
    )

    if not np.isfinite(sigma_sq_inv_avg) or sigma_sq_inv_avg <= 0.0:
        raise ValueError("Average SigmaCrit inverse must be finite and positive.")

    return 1.0 / sigma_sq_inv_avg


def sigma_crit_squared_average(
    cosmo: ccl.Cosmology,
    *,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    h_ref: float | None = None,
) -> float:
    """Return the effective critical-surface-density squared factor.

    This alias preserves the previous public function name.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        nz_source: Source redshift distribution.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Effective critical surface density squared.
    """
    return effective_sigma_crit_squared(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
        h_ref=h_ref,
    )
