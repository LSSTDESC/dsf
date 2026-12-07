"""Geometry ingredients for Delta Sigma covariance calculations.

This module converts tomographic redshift-bin metadata and cosmology into the
geometry quantities needed by the Delta Sigma covariance blocks.

Bin edges and redshift distributions are supplied by the tomography layer.
This module then computes cosmology-dependent distances, line-of-sight depths,
survey volumes, effective distances, and lens number densities.
"""

from __future__ import annotations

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
) -> np.ndarray:
    """Return trapezoidal weights for a normalized redshift distribution.

    Args:
        z: Redshift grid.
        nz: Redshift distribution evaluated on the grid.

    Returns:
        Integration weights for computing weighted averages using a dot product.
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
    """Return the effective transverse comoving distance of a tomographic sample.

    Args:
        cosmo: CCL cosmology object.
        z: Redshift grid.
        nz: Redshift distribution evaluated on ``z``.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Mean transverse comoving distance in ``Mpc / h``.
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
    """Return the line-of-sight width of a lens redshift bin.

    Args:
        cosmo: CCL cosmology object.
        z_min: Lower lens-bin redshift edge.
        z_max: Upper lens-bin redshift edge.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Comoving line-of-sight width in ``Mpc / h``.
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
    """Return a line-of-sight window integral.

    Args:
        pi: Line-of-sight separation grid in ``Mpc / h``.
        window: Dimensionless window evaluated on ``pi``.
        squared: Whether to integrate the squared window.

    Returns:
        Integrated line-of-sight window factor in ``Mpc / h``.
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
    """Return the squared line-of-sight window factor for ``gm x gm``.

    Args:
        pi: Line-of-sight separation grid in ``Mpc / h``.
        window: Dimensionless lensing window evaluated on ``pi``.

    Returns:
        Squared-window line-of-sight factor in ``Mpc / h``.
    """
    return delta_pi_from_window(pi, window, squared=True)


def delta_pi_gm_gg_from_window(
    pi: FloatArray,
    window: FloatArray,
    *,
    pi_min: float,
    pi_max: float,
) -> float:
    """Return the line-of-sight overlap factor for ``gm x gg``.

    The window is integrated between the exact requested limits,
    with linear interpolation at boundaries between grid points.
    Both limits must lie within the supplied separation grid.

    Args:
        pi: Line-of-sight separation grid in ``Mpc / h``.
        window: Dimensionless lensing window evaluated on ``pi``.
        pi_min: Lower line-of-sight limit in ``Mpc / h``.
        pi_max: Upper line-of-sight limit in ``Mpc / h``.

    Returns:
        Cross-window line-of-sight factor in ``Mpc / h``.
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
    """Return line-of-sight limits relative to a central lens redshift.

    The reference redshift may lie outside the nominal lens-bin edges.
    Both returned limits may therefore have the same sign.

    Args:
        cosmo: CCL cosmology object.
        z_min: Lower lens-bin redshift edge.
        z_max: Upper lens-bin redshift edge.
        z_center: Effective or central lens redshift.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Lower and upper line-of-sight limits in ``Mpc / h``.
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
) -> tuple[np.ndarray, np.ndarray]:
    """Return the galaxy-matter lensing line-of-sight window.

    The returned window is the dimensionless ``W(Pi)`` factor used for the
    ``gm x gm`` and ``gm x gg`` Delta Sigma covariance line-of-sight integrals.
    It follows the same structure as the legacy calculation: average
    ``Sigma_crit^{-1}`` over source redshifts at displaced lens positions,
    average that quantity over the lens redshift distribution, and multiply by
    the effective ``Sigma_crit`` normalization for the lens-source pair.

    The source-averaged inverse critical surface density is precomputed
    using CCL and interpolated at displaced comoving radial distances.
    This supports spatial curvature without repeatedly evaluating the
    full lens-source grid for every line-of-sight separation.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        nz_source: Source redshift distribution.
        pi: Optional line-of-sight separation grid in ``Mpc / h``. If not
            supplied, a symmetric logarithmic grid from ``-pi_max`` to
            ``pi_max`` is built.
        pi_min: Minimum positive line-of-sight separation used when building
            the default grid.
        pi_max: Maximum positive line-of-sight separation used when building
            the default grid. If None, the grid covers the physical support
            of the lensing window.
        n_pi: Number of positive grid points used when building the default
            grid.
        z_interp_max: Optional maximum redshift used for the distance-redshift
            interpolation. Must cover the supplied source redshift grid.
        n_z_interp: Number of redshift points used for the interpolation.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        Tuple containing the line-of-sight grid in ``Mpc / h`` and the
        dimensionless lensing window evaluated on that grid.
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

    source_average = np.zeros_like(z_interp)
    batch_size = 256

    for start in range(0, z_interp.size, batch_size):
        stop = min(start + batch_size, z_interp.size)

        sigma_inv = _sigma_crit_inverse_grid(
            cosmo,
            z_interp[start:stop],
            z_source_arr,
            h_ref=h_ref,
        )

        source_average[start:stop] = sigma_inv @ source_weights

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
    """Return line-of-sight factors for Delta Sigma ``gm`` covariance blocks.

    Args:
        cosmo: CCL cosmology object.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: Source redshift grid.
        nz_source: Source redshift distribution.
        z_min: Lower lens-bin redshift edge.
        z_max: Upper lens-bin redshift edge.
        z_center: Effective or central lens redshift.
        pi: Optional line-of-sight separation grid in ``Mpc / h``.
        gm_window: Optional galaxy-matter lensing window evaluated on ``pi``.
        h_ref: Reference Hubble parameter defining the units.
            Defaults to the Hubble parameter of ``cosmo``.

    Returns:
        The ``gm x gm`` and ``gm x gg`` line-of-sight factors in ``Mpc / h``.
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
