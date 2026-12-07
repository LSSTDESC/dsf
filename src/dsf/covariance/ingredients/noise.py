"""Noise terms for projected Delta Sigma covariance calculations.

This module defines the discreteness and shape noise terms that enter simple
Delta Sigma covariance models. The functions distinguish between lens shot noise,
which comes from the finite number of lens galaxies, and source shape noise,
which comes from the intrinsic ellipticity scatter of source galaxies.

The returned quantities are intended to be combined with survey geometry,
redshift-window factors, and matter power spectra when building covariance blocks
for galaxy-matter lensing and related projected observables.
"""

from __future__ import annotations

import numpy as np

from dsf.utils.converters import arcmin2_per_steradian
from dsf.utils.integrators import weighted_trapezoid_average
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    validate_finite_scalar,
    validate_redshift_distribution,
)

__all__ = [
    "angular_shape_noise",
    "pair_weighted_shape_noise",
    "projected_shape_noise",
    "shot_noise",
]


def shot_noise(n_gal: float) -> float:
    """Return lens-galaxy shot noise from a three-dimensional number density.

    Shot noise describes the discreteness noise from representing the lens
    galaxy field with a finite number of galaxies. A denser lens sample has a
    smaller shot noise contribution, while a sparse lens sample has a larger
    one.

    Args:
        n_gal: Comoving three-dimensional lens galaxy number density in
            ``(h / Mpc)^3``.

    Returns:
        Poisson shot noise amplitude in ``(Mpc / h)^3``.
    """
    if n_gal <= 0.0:
        raise ValueError("n_gal must be positive.")

    return 1.0 / n_gal


def angular_shape_noise(
    sigma_e: float,
    n_eff_arcmin2: float,
) -> float:
    """Return source shape noise for an angular shear field.

    Shape noise describes the variance from the intrinsic ellipticity scatter of
    source galaxies. This is the angular form used when the source density is
    treated as a number per solid angle.

    Args:
        sigma_e: Per-component intrinsic ellipticity dispersion.
        n_eff_arcmin2: Effective angular source galaxy density in ``arcmin^-2``.

    Returns:
        Angular shape noise amplitude in steradian units.
    """
    if sigma_e <= 0.0:
        raise ValueError("sigma_e must be positive.")
    if n_eff_arcmin2 <= 0.0:
        raise ValueError("n_eff_arcmin2 must be positive.")

    n_eff_sr = n_eff_arcmin2 * arcmin2_per_steradian()

    return sigma_e**2 / n_eff_sr


def projected_shape_noise(
    sigma_e: float,
    n_eff_arcmin2: float,
    dm_eff: float,
) -> float:
    """Return source shape noise in projected comoving coordinates.

    This is the shape noise contribution expressed on the transverse comoving
    plane at an effective lens distance. It is useful for Delta Sigma covariance
    calculations written in projected physical or comoving coordinates rather
    than purely angular coordinates.

    Args:
        sigma_e: Per-component intrinsic ellipticity dispersion.
        n_eff_arcmin2: Effective angular source galaxy density in ``arcmin^-2``.
        dm_eff: Effective transverse comoving lens distance in ``Mpc / h``.

    Returns:
        Projected shape noise amplitude in ``(Mpc / h)^2``.
    """
    if sigma_e <= 0.0:
        raise ValueError("sigma_e must be positive.")
    if n_eff_arcmin2 <= 0.0:
        raise ValueError("n_eff_arcmin2 must be positive.")
    if dm_eff <= 0.0:
        raise ValueError("dm_eff must be positive.")

    n_eff_sr = n_eff_arcmin2 * arcmin2_per_steradian()

    return sigma_e**2 * dm_eff**2 / n_eff_sr


def pair_weighted_shape_noise(
    sigma_e: float,
    n_eff_arcmin2: float,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    geometry: FloatArray,
    mean_squared_inverse: FloatArray,
    *,
    h_ref: float,
) -> float:
    r"""Return the projected shape noise amplitude for pair-weighted lensing.

    The amplitude accounts for the redshift dependence of the projected
    annular area and the second moment of the estimated inverse critical
    surface density:

    .. math::

        \mathcal{N} =
        \frac{\sigma_e^2 h_{\rm ref}^2}
        {n_s^{\rm sr}
        \left\langle G_{\rm ref}(z_l) M_2(z_l)\right\rangle_l}.

    This recovers the independent-pair shape noise limit for constant
    per-component ellipticity dispersion and uniform angular source density.

    Args:
        sigma_e: Per-component intrinsic ellipticity dispersion.
        n_eff_arcmin2: Effective angular source density in
            :math:`\mathrm{arcmin}^{-2}`.
        z_lens: Lens-redshift integration grid.
        nz_lens: Nonnegative lens redshift distribution.
        geometry: Reference angular-area factors in :math:`\mathrm{Mpc}^{-2}`.
            Must have the same shape as ``z_lens``.
        mean_squared_inverse: Source-averaged second moment of the estimated
            inverse critical surface density in
            :math:`\mathrm{pc}^4/(h^2 M_\odot^2)`.
            Must have the same shape as ``z_lens``.
        h_ref: Reference Hubble parameter defining the projected units.

    Returns:
        Projected Delta Sigma shape noise amplitude in
        :math:`(\mathrm{Mpc}/h)^2(h M_\odot/\mathrm{pc}^2)^2`.

    Raises:
        ValueError: If the noise parameters, redshift distribution, geometry,
            lensing moments, or total pair weight are invalid.
    """
    for name, value in (
        ("sigma_e", sigma_e),
        ("n_eff_arcmin2", n_eff_arcmin2),
        ("h_ref", h_ref),
    ):
        validate_finite_scalar(value, name)

        if value <= 0.0:
            raise ValueError(f"{name} must be positive.")

    z_lens, nz_lens = validate_redshift_distribution(
        z_lens,
        nz_lens,
        name="nz_lens",
    )

    geometry = np.asarray(geometry, dtype=float)
    mean_squared_inverse = np.asarray(mean_squared_inverse, dtype=float)

    for name, values in (
        ("geometry", geometry),
        ("mean_squared_inverse", mean_squared_inverse),
    ):
        if values.shape != z_lens.shape or not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(f"Invalid {name}.")

    pair_weight = float(
        weighted_trapezoid_average(
            z_lens,
            geometry * mean_squared_inverse,
            nz_lens,
        )
    )

    if not np.isfinite(pair_weight) or pair_weight <= 0.0:
        raise ValueError("The lens-source pair has zero or invalid total weight.")

    return angular_shape_noise(sigma_e, n_eff_arcmin2) * h_ref**2 / pair_weight
