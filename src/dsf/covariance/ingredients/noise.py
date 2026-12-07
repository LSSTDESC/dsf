"""Poisson shot noise and source shape noise for projected covariance calculations."""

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
    """Compute Poisson shot noise from a comoving number density.

    Args:
        n_gal: Lens number density in ``(h_ref / Mpc)^3``.

    Returns:
        Inverse number density in ``(Mpc / h_ref)^3``.
    """
    if n_gal <= 0.0:
        raise ValueError("n_gal must be positive.")

    return 1.0 / n_gal


def angular_shape_noise(
    sigma_e: float,
    n_eff_arcmin2: float,
) -> float:
    """Compute angular source shape noise.

    Args:
        sigma_e: Per-component intrinsic ellipticity dispersion.
        n_eff_arcmin2: Effective source number density in ``arcmin^-2``.

    Returns:
        Shape noise amplitude in steradians.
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
    """Compute source shape noise in transverse comoving coordinates.

    Args:
        sigma_e: Per-component intrinsic ellipticity dispersion.
        n_eff_arcmin2: Effective source number density in ``arcmin^-2``.
        dm_eff: Effective transverse comoving distance in ``Mpc / h_ref``.

    Returns:
        Projected shape noise amplitude in ``(Mpc / h_ref)^2``.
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
    r"""Compute the projected Delta Sigma noise amplitude for pair weighting.

    .. math::

        \mathcal{N} =
        \frac{\sigma_e^2 h_{\rm ref}^2}
        {n_s^{\rm sr}
        \left\langle G_{\rm ref}(z_l) M_2(z_l)\right\rangle_l}.

    Here the lens average includes the reference angular area factor
    and the source-averaged second moment of the estimated inverse
    critical surface density.

    Args:
        sigma_e: Per-component intrinsic ellipticity dispersion.
        n_eff_arcmin2: Effective source number density in ``arcmin^-2``.
        z_lens: Lens redshift integration grid.
        nz_lens: Lens redshift distribution.
        geometry: Reference angular area factors in
            :math:`\mathrm{Mpc}^{-2}`, evaluated on ``z_lens``.
        mean_squared_inverse: Source-averaged second moment of the
            estimated inverse critical surface density in
            :math:`\mathrm{pc}^4/(h_{\rm ref}^2 M_\odot^2)`,
            evaluated on ``z_lens``.
        h_ref: Reference dimensionless Hubble parameter.

    Returns:
        Projected Delta Sigma noise amplitude in
        :math:`(\mathrm{Mpc}/h_{\rm ref})^2
        (h_{\rm ref} M_\odot/\mathrm{pc}^2)^2`.

    Raises:
        ValueError: If the noise parameters, redshift distribution,
            geometry, lensing moments, or total pair weight are invalid.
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
