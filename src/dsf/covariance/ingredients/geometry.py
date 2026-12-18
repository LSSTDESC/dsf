"""Geometric factors for projected Delta Sigma covariance calculations.

Uses CCL distances and critical surface density calculations to construct
effective distances and line-of-sight window integrals.
"""

from __future__ import annotations

import warnings

import numpy as np
import pyccl as ccl
from scipy.interpolate import PchipInterpolator

from dsf.lensing.sigma_crit import (
    _sigma_crit_inverse_grid,
    effective_squared_sigma_crit,
)
from dsf.utils.converters import (
    comoving_distance_h,
    resolve_h,
)
from dsf.utils.integrators import (
    normalize_distribution,
    restrict_integration_interval,
    trapezoid_integral,
    weighted_trapezoid_average,
)
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    validate_1d_pair,
    validate_finite_scalar,
    validate_positive_scalar,
    validate_redshift_distribution,
    validate_redshift_edges,
    validate_strictly_increasing,
)

__all__ = [
    "delta_pi_from_window",
    "delta_pi_gg_from_edges",
    "delta_pi_gm_factors",
    "delta_pi_gm_from_window",
    "delta_pi_gm_gg_from_window",
    "effective_transverse_comoving_distance",
    "pi_limits_from_lens_edges",
    "gm_lensing_window",
]


def _trapezoid_weights(
    z: FloatArray,
    nz: FloatArray,
) -> FloatArray:
    """Compute integration weights for a normalized redshift distribution.

    Args:
        z: Redshift grid.
        nz: Redshift distribution evaluated on ``z``.

    Returns:
        Trapezoidal weights including the normalized distribution.
    """
    dz = np.diff(z)
    weights = np.empty_like(z)

    weights[0] = 0.5 * dz[0]
    weights[-1] = 0.5 * dz[-1]
    weights[1:-1] = 0.5 * (dz[:-1] + dz[1:])

    return weights * normalize_distribution(z, nz)


def effective_transverse_comoving_distance(
    cosmo: ccl.Cosmology,
    z: FloatArray,
    nz: FloatArray,
    *,
    h_ref: float | None = None,
) -> float:
    """Compute the mean transverse comoving distance using CCL.

    Args:
        cosmo: CCL cosmology.
        z: Redshift grid.
        nz: Redshift distribution evaluated on ``z``.
        h_ref: Reference dimensionless Hubble parameter.

    Returns:
        Distribution-averaged transverse comoving distance in ``Mpc / h_ref``.
    """
    z_arr, nz_arr = validate_redshift_distribution(z, nz)
    a = 1.0 / (1.0 + z_arr)
    dm = ccl.comoving_angular_distance(cosmo, a) * resolve_h(cosmo, h_ref)

    return float(weighted_trapezoid_average(z_arr, dm, nz_arr))


def delta_pi_gg_from_edges(
    cosmo: ccl.Cosmology,
    *,
    z_min: float,
    z_max: float,
    h_ref: float | None = None,
) -> float:
    """Compute the radial comoving width of a lens bin.

    Args:
        cosmo: CCL cosmology.
        z_min: Lower nominal redshift edge.
        z_max: Upper nominal redshift edge.
        h_ref: Reference dimensionless Hubble parameter.

    Returns:
        Difference between the radial comoving distances in ``Mpc / h_ref``.
    """
    validate_redshift_edges(z_min, z_max)

    chi_min = float(comoving_distance_h(cosmo, z_min, h_ref=h_ref))
    chi_max = float(comoving_distance_h(cosmo, z_max, h_ref=h_ref))

    return chi_max - chi_min


def delta_pi_from_window(
    pi: FloatArray,
    window: FloatArray,
    *,
    squared: bool,
) -> float:
    """Integrate a line-of-sight window.

    Args:
        pi: Separation grid in ``Mpc / h_ref``.
        window: Dimensionless window evaluated on ``pi``.
        squared: Whether to integrate the squared window.

    Returns:
        Window integral in ``Mpc / h_ref``.
    """
    pi_arr = np.asarray(pi, dtype=float)
    window_arr = np.asarray(window, dtype=float)

    validate_1d_pair(pi_arr, window_arr, x_name="pi", y_name="window")

    integrand = window_arr**2 if squared else window_arr

    return float(trapezoid_integral(integrand, pi_arr))


def delta_pi_gm_from_window(
    pi: FloatArray,
    window: FloatArray,
) -> float:
    """Integrate the squared lensing window for the gm auto-covariance.

    Args:
        pi: Separation grid in ``Mpc / h_ref``.
        window: Dimensionless lensing window.

    Returns:
        Squared window integral in ``Mpc / h_ref``.
    """
    return delta_pi_from_window(pi, window, squared=True)


def delta_pi_gm_gg_from_window(
    pi: FloatArray,
    window: FloatArray,
    *,
    pi_min: float,
    pi_max: float,
) -> float:
    """Integrate the lensing window over the lens line-of-sight interval.

    The integration limits must lie within the supplied grid.
    Window values at intermediate boundaries are linearly interpolated.

    Args:
        pi: Separation grid in ``Mpc / h_ref``.
        window: Dimensionless lensing window.
        pi_min: Lower integration limit in ``Mpc / h_ref``.
        pi_max: Upper integration limit in ``Mpc / h_ref``.

    Returns:
        Window overlap integral in ``Mpc / h_ref``.
    """
    validate_finite_scalar(pi_min, "pi_min")
    validate_finite_scalar(pi_max, "pi_max")

    if pi_max <= pi_min:
        raise ValueError("pi_max must be greater than pi_min.")

    pi_use, window_use = restrict_integration_interval(
        pi,
        window,
        x_min=pi_min,
        x_max=pi_max,
    )

    return float(trapezoid_integral(window_use, pi_use))


def pi_limits_from_lens_edges(
    cosmo: ccl.Cosmology,
    *,
    z_min: float,
    z_max: float,
    z_center: float,
    h_ref: float | None = None,
) -> tuple[float, float]:
    """Compute radial comoving limits relative to a reference lens redshift.

    The reference redshift need not lie within the nominal bin edges.

    Args:
        cosmo: CCL cosmology.
        z_min: Lower nominal lens redshift edge.
        z_max: Upper nominal lens redshift edge.
        z_center: Reference lens redshift.
        h_ref: Reference dimensionless Hubble parameter.

    Returns:
        Lower and upper separation limits in ``Mpc / h_ref``.
    """
    validate_redshift_edges(z_min, z_max)
    validate_finite_scalar(z_center, "z_center")

    if z_center < 0.0:
        raise ValueError("z_center must be nonnegative.")

    chi_min = float(comoving_distance_h(cosmo, z_min, h_ref=h_ref))
    chi_max = float(comoving_distance_h(cosmo, z_max, h_ref=h_ref))
    chi_center = float(comoving_distance_h(cosmo, z_center, h_ref=h_ref))

    return chi_min - chi_center, chi_max - chi_center


def gm_lensing_window(
    cosmo: ccl.Cosmology,
    *,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    pi: FloatArray | None = None,
    pi_min: float = 0.1,
    pi_max: float | None = None,
    n_pi: int = 4000,
    z_interp_max: float | None = None,
    n_z_interp: int = 20000,
    h_ref: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compute the dimensionless galaxy-matter line-of-sight window.

    Averages the inverse critical surface density over source redshifts
    at displaced lens positions, then over the lens redshift distribution.
    The result is multiplied by the effective critical surface density.

    CCL distances and critical surface density calculations account for
    spatial curvature. The source average is interpolated in radial
    comoving distance using PCHIP without extrapolation.

    Args:
        cosmo: CCL cosmology.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        nz_source: Source redshift distribution.
        pi: Separation grid in ``Mpc / h_ref``.
            If omitted, construct a symmetric logarithmic grid excluding zero.
        pi_min: Minimum positive separation for the generated grid
            in ``Mpc / h_ref``.
        pi_max: Maximum positive separation in ``Mpc / h_ref``.
            If omitted, determine it from the redshift grid extents.
        n_pi: Number of positive separations in the generated grid.
        z_interp_max: Maximum redshift for the interpolation grid.
            Must cover the source redshift grid.
        n_z_interp: Number of initial interpolation grid points.
        h_ref: Reference dimensionless Hubble parameter.

    Returns:
        Separation grid in ``Mpc / h_ref`` and dimensionless lensing window.
    """
    z_lens_arr, nz_lens_arr = validate_redshift_distribution(z_lens, nz_lens)
    z_source_arr, nz_source_arr = validate_redshift_distribution(
        z_source,
        nz_source,
    )

    if (
        isinstance(n_z_interp, (bool, np.bool_))
        or not isinstance(n_z_interp, (int, np.integer))
        or n_z_interp < 2
    ):
        raise ValueError("n_z_interp must be an integer of at least 2.")

    if pi is None:
        validate_positive_scalar(pi_min, "pi_min")

        if pi_max is not None:
            validate_positive_scalar(pi_max, "pi_max")

            if pi_max <= pi_min:
                raise ValueError("pi_max must be greater than pi_min.")

        if (
            isinstance(n_pi, (bool, np.bool_))
            or not isinstance(n_pi, (int, np.integer))
            or n_pi < 2
        ):
            raise ValueError("n_pi must be an integer of at least 2.")
    else:
        pi_arr = validate_strictly_increasing(pi, "pi", min_size=2)

    chi_lens = comoving_distance_h(cosmo, z_lens_arr, h_ref=h_ref)
    chi_source = comoving_distance_h(cosmo, z_source_arr, h_ref=h_ref)

    if pi is None:
        if pi_max is None:
            pi_max = max(
                float(chi_lens[-1]),
                float(chi_source[-1] - chi_lens[0]),
                2.0 * pi_min,
            )

        pi_positive = np.geomspace(pi_min, pi_max, n_pi)
        pi_arr = np.concatenate((-pi_positive[::-1], pi_positive))

    max_source_z = float(z_source_arr[-1])
    max_source_chi = float(chi_source[-1])

    if z_interp_max is None:
        z_interp_max = max(
            float(z_lens_arr[-1]),
            max_source_z,
            5.0,
        )
    else:
        validate_positive_scalar(z_interp_max, "z_interp_max")

        if z_interp_max < max_source_z:
            raise ValueError("z_interp_max must cover the supplied source redshift grid.")

    z_interp = np.linspace(0.0, z_interp_max, n_z_interp)
    z_interp = np.unique(
        np.concatenate(
            (
                z_interp[z_interp < max_source_z],
                z_source_arr,
            )
        )
    )
    chi_interp = validate_strictly_increasing(
        comoving_distance_h(cosmo, z_interp, h_ref=h_ref),
        "chi_interp",
        min_size=2,
    )

    sigma_crit_average = np.sqrt(
        effective_squared_sigma_crit(
            cosmo,
            z_lens=z_lens_arr,
            nz_lens=nz_lens_arr,
            z_source=z_source_arr,
            nz_source=nz_source_arr,
            h_ref=h_ref,
        )
    )

    source_weights = _trapezoid_weights(z_source_arr, nz_source_arr)
    lens_weights = _trapezoid_weights(z_lens_arr, nz_lens_arr)

    # Ignore lens redshifts with zero weight
    active = lens_weights != 0.0
    chi_lens = chi_lens[active]
    lens_weights = lens_weights[active]

    batch_size = 256
    h_ref = resolve_h(cosmo, h_ref)

    curvature_density = cosmo.omega_x(1, "curvature")
    if curvature_density == 0:
        source_average = _sigma_crit_inv_avg_flat_cosmology(
            cosmo,
            z_interp,
            z_source_arr,
            source_weights,
            chi_source,
            chi_interp,
            h_ref=h_ref,
        )
    else:
        if np.isclose(curvature_density, 0.0):
            warnings.warn(
                """Curvature density is very close to zero, but does not qualify as a  
                flat cosmology. Check for floating-point precision in Omega_k.""",
                UserWarning,
                stacklevel=2,
            )
        source_average = _sigma_crit_inv_avg_general_cosmology(
            cosmo,
            z_interp,
            z_source_arr,
            source_weights,
            h_ref=h_ref,
            batch_size=batch_size,
        )

    interpolator = PchipInterpolator(
        chi_interp,
        source_average,
        extrapolate=False,
    )

    window = np.zeros_like(pi_arr, dtype=float)

    for start in range(0, pi_arr.size, batch_size):
        stop = min(start + batch_size, pi_arr.size)

        displaced_chi = chi_lens[None, :] + pi_arr[start:stop, None]

        valid = (displaced_chi > 0.0) & (displaced_chi < max_source_chi)

        displaced_average = np.zeros_like(displaced_chi)
        displaced_average[valid] = interpolator(displaced_chi[valid])

        window[start:stop] = (displaced_average @ lens_weights) * sigma_crit_average

    return pi_arr, window


def _sigma_crit_inv_avg_general_cosmology(
    cosmo: ccl.Cosmology,
    z_interp: FloatArray,
    z_source_arr: FloatArray,
    source_weights: FloatArray,
    h_ref: float,
    batch_size: int = 256,
) -> FloatArray:
    """Compute source-averaged inverse critical surface density.

    Args:
        cosmo: CCL cosmology.
        z_interp: Redshift grid for the interpolation.
        z_source_arr: Source redshift grid.
        source_weights: Weights for the source redshifts.
        h_ref: Reference Hubble parameter defining the units.
        batch_size: Number of interpolation points to process at once.

    Returns:
        Source-averaged inverse critical surface density.
    """

    source_average = np.zeros_like(z_interp)

    for start in range(0, z_interp.size, batch_size):
        stop = min(start + batch_size, z_interp.size)

        sigma_inv = _sigma_crit_inverse_grid(
            cosmo,
            z_interp[start:stop],
            z_source_arr,
            h_ref=h_ref,
        )

        source_average[start:stop] = sigma_inv @ source_weights

    return source_average


def _sigma_crit_inv_avg_flat_cosmology(
    cosmo: ccl.Cosmology,
    z_interp: FloatArray,
    z_source_arr: FloatArray,
    source_weights: FloatArray,
    chi_source: FloatArray,
    chi_interp: FloatArray,
    h_ref: float,
) -> FloatArray:
    r"""Compute flat cosmology source-averaged inverse critical surface density.

    This flat-cosmology case avoids a call to `_sigma_crit_inverse_grid()`, allowing
    for a more efficient vectorized calculation.

    We define the function in the `geometry` module for parity with the general
    cosmology case, even though it contains cosmology computations.

    Args:
        cosmo: CCL cosmology.
        z_interp: Redshift grid for the interpolation.
        z_source_arr: Source redshift grid.
        source_weights: Weights for the source redshifts.
        chi_source: Comoving distances for the source redshifts.
        chi_interp: Comoving distances for the interpolation redshifts.
        h_ref: Reference Hubble parameter defining the units.

    Returns:
        Source-averaged inverse critical surface density.
    """
    if cosmo.omega_x(1, "curvature") != 0:
        raise ValueError("This function is only valid for a flat cosmology.")

    h = resolve_h(cosmo, h_ref)

    a_lens = 1.0 / (1.0 + z_interp)
    a_source = 1.0 / (1.0 + z_source_arr)

    weighted_inverse_chi = np.divide(
        source_weights,
        chi_source,
        out=np.zeros_like(source_weights),
        where=chi_source > 0.0,
    )

    tail_weight = np.r_[np.cumsum(source_weights[::-1])[::-1], 0.0]
    tail_inverse_chi = np.r_[np.cumsum(weighted_inverse_chi[::-1])[::-1], 0.0]

    first_source = np.searchsorted(-a_source, -a_lens, side="right")
    efficiency = tail_weight[first_source] - chi_interp * tail_inverse_chi[first_source]

    dl = ccl.angular_diameter_distance(cosmo, a_lens)

    constants = ccl.physical_constants
    prefactor = (
        4.0
        * np.pi
        * constants.GNEWT
        * constants.SOLAR_MASS
        / (constants.CLIGHT**2 * constants.MPC_TO_METER)
    )
    return 1.0e12 * prefactor * h * dl / a_lens**2 * efficiency


def delta_pi_gm_factors(
    cosmo: ccl.Cosmology,
    *,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    z_min: float,
    z_max: float,
    z_center: float,
    pi: FloatArray | None = None,
    gm_window: FloatArray | None = None,
    h_ref: float | None = None,
) -> tuple[float, float]:
    """Compute line-of-sight factors for gm auto- and gm-gg cross-covariances.

    Uses a supplied lensing window or constructs one from the redshift
    distributions and cosmology.

    Args:
        cosmo: CCL cosmology.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        nz_source: Source redshift distribution.
        z_min: Lower nominal lens redshift edge.
        z_max: Upper nominal lens redshift edge.
        z_center: Reference lens redshift.
        pi: Separation grid in ``Mpc / h_ref``.
        gm_window: Dimensionless lensing window evaluated on ``pi``.
            Must be supplied together with ``pi``.
        h_ref: Reference dimensionless Hubble parameter.

    Returns:
        Squared lensing window integral and gm-gg window overlap,
        both in ``Mpc / h_ref``.
    """
    if (pi is None) != (gm_window is None):
        raise ValueError("pi and gm_window must either both be supplied or both be None.")

    pi_min, pi_max = pi_limits_from_lens_edges(
        cosmo,
        h_ref=h_ref,
        z_min=z_min,
        z_max=z_max,
        z_center=z_center,
    )

    if pi is None and gm_window is None:
        pi_arr, gm_window_arr = gm_lensing_window(
            cosmo,
            h_ref=h_ref,
            z_lens=z_lens,
            nz_lens=nz_lens,
            z_source=z_source,
            nz_source=nz_source,
        )

        if pi_min < pi_arr[0]:
            pi_arr = np.concatenate(([pi_min], pi_arr))
            gm_window_arr = np.concatenate(([0.0], gm_window_arr))

        if pi_max > pi_arr[-1]:
            pi_arr = np.concatenate((pi_arr, [pi_max]))
            gm_window_arr = np.concatenate((gm_window_arr, [0.0]))

    else:
        pi_arr = np.asarray(pi, dtype=float)
        gm_window_arr = np.asarray(gm_window, dtype=float)

    delta_pi_gm = delta_pi_gm_from_window(
        pi_arr,
        gm_window_arr,
    )

    delta_pi_gm_gg = delta_pi_gm_gg_from_window(
        pi_arr,
        gm_window_arr,
        pi_min=pi_min,
        pi_max=pi_max,
    )

    return delta_pi_gm, delta_pi_gm_gg
