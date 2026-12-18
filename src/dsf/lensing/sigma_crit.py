"""Comoving critical surface densities and shape noise conversion factors."""

from __future__ import annotations

import warnings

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
    "sigma_crit_inverse_comoving",
    "sigma_crit_inverse_source_average",
    "sigma_crit_squared_inverse_source_average",
    "effective_squared_sigma_crit",
]


def sigma_crit_inverse_comoving(
    cosmo: ccl.Cosmology,
    z_lens: float,
    z_source: FloatArray,
    *,
    h_ref: float | None = None,
) -> FloatArray:
    r"""Compute inverse comoving critical surface density for one lens.

    Sources at or in front of the lens have zero lensing efficiency.
    A lens at zero redshift also has zero efficiency.

    Args:
        cosmo: Cosmology.
        z_lens: Nonnegative lens redshift.
        z_source: Nonnegative source redshift grid.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the cosmology's h.

    Returns:
        Inverse comoving critical surface density evaluated on
        ``z_source``, in
        :math:`\mathrm{pc}^2/(h_{\rm ref}M_\odot)`.

    Raises:
        ValueError: If the redshifts or reference Hubble
            parameter are invalid.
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
    r"""Average inverse comoving critical surface density over sources.

    The source distribution is normalized before integration,
    including sources with zero lensing efficiency.

    Args:
        cosmo: Cosmology.
        z_lens: Lens redshift.
        z_source: Strictly increasing source redshift grid.
        nz_source: Nonnegative source redshift distribution.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the cosmology's h.

    Returns:
        Mean inverse critical surface density in
        :math:`\mathrm{pc}^2/(h_{\rm ref}M_\odot)`.

    Raises:
        ValueError: If the redshifts, distribution, normalization,
            or reference Hubble parameter are invalid.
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
    r"""Average squared inverse comoving critical surface density over sources.

    The source distribution is normalized before integration.
    This is the second moment, not the square of the first moment.

    Args:
        cosmo: Cosmology.
        z_lens: Lens redshift.
        z_source: Strictly increasing source redshift grid.
        nz_source: Nonnegative source redshift distribution.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the cosmology's h.

    Returns:
        Mean squared inverse critical surface density in
        :math:`\mathrm{pc}^4/(h_{\rm ref}^2M_\odot^2)`.

    Raises:
        ValueError: If the redshifts, distribution, normalization,
            or reference Hubble parameter are invalid.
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
    r"""Compute inverse comoving critical surface densities on a pair grid.

    Uses CCL angular diameter distances and physical constants:

    .. math::

        \Sigma_{\rm crit,com}^{-1}
        = \frac{4\pi G}{c^2}
          \frac{D_lD_{ls}}{a_l^2D_s}.

    Foreground sources, coincident lens and source redshifts,
    and lenses at zero redshift receive zero efficiency.

    Args:
        cosmo: Cosmology.
        z_lens: Lens redshifts.
        z_source: Source redshifts.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the cosmology's h.

    Returns:
        Inverse comoving critical surface densities with shape
        ``(n_lens, n_source)`` in
        :math:`\mathrm{pc}^2/(h_{\rm ref}M_\odot)`.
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

    curvature_density = cosmo.omega_x(1, "curvature")
    if curvature_density == 0:
        dls = ds[source_indices] - (
            a_source[source_indices] / a_lens[lens_indices] * dl[lens_indices]
        )
    else:
        if np.isclose(curvature_density, 0.0):
            warnings.warn(
                """Curvature density is very close to zero, but does not qualify as a  
                flat cosmology. Check for floating-point precision in Omega_k.""",
                UserWarning,
                stacklevel=2,
            )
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


def effective_squared_sigma_crit(
    cosmo: ccl.Cosmology,
    *,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    h_ref: float | None = None,
) -> float:
    r"""Compute the effective squared comoving critical surface density.

    Converts source shape noise into excess surface density
    covariance units through

    .. math::

        \Sigma_{\rm eff}^2 =
        \left\langle\Sigma_{\rm crit}^{-2}\right\rangle_{l,s}^{-1}.

    Lens and source distributions are normalized independently.

    Args:
        cosmo: Cosmology.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        nz_source: Source redshift distribution.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the cosmology's h.

    Returns:
        Effective squared critical surface density in
        :math:`(h_{\rm ref}M_\odot/\mathrm{pc}^2)^2`.

    Raises:
        ValueError: If the redshift distributions, normalizations,
            or reference Hubble parameter are invalid, or the
            averaged squared inverse density is not finite and positive.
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
