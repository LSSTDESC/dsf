r"""Covariance blocks for projected Delta Sigma observables.

This module provides covariance terms for Delta Sigma data vectors built from
galaxy-matter and galaxy-galaxy projected correlations. The functions return
auto- and cross-covariance blocks for lensing-style ``gm`` measurements,
clustering-style ``gg`` measurements, and their joint covariance matrix.

The inputs are assumed to describe a single lens/source bin pair or an
effective lens bin average: galaxy-galaxy, galaxy-matter, and matter-matter
power spectra, survey-volume factors, line-of-sight window integrals, noise
terms, and the projected-radius binning used by the Delta Sigma data vector.

Optional tapering applies a smooth window to the low- and high-wavenumber
edges of the input spectra before projection. This reduces numerical ringing
from finite ``k`` coverage and makes the Hankel-projected covariance less
sensitive to abrupt power spectrum cutoffs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dsf.hankel.matrix_zeros import HankelMatrixZeros
from dsf.hankel.transform import HankelTransform
from dsf.utils.types import ArrayLike
from dsf.utils.validators import (
    as_1d_float_array,
    as_2d_float_array,
    validate_joint_covariance_blocks,
    validate_positive_scalar,
    validate_power_spectrum_inputs,
)

__all__ = [
    "delta_sigma_gm_covariance",
    "delta_sigma_gg_covariance",
    "delta_sigma_gm_gg_cross_covariance",
    "joint_delta_sigma_covariance",
]



def _covariance_on_requested_radius_grid(
    hankel: HankelTransform,
    r: Any,
    cov: Any,
    rp_bin_edges: ArrayLike | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return covariance on the transform grid or requested radial bins.

    Args:
        hankel: Hankel transform object defining the radial grid and optional
            radial binning.
        r: Projected-radius grid associated with ``cov``.
        cov: Covariance matrix evaluated on ``r``.
        rp_bin_edges: Optional projected-radius bin edges.

    Returns:
        Projected radii and covariance matrix, either on the original transform
        grid or averaged into the requested radial bins.
    """
    r_arr = as_1d_float_array(r, "r")
    cov_arr = as_2d_float_array(cov, "cov")

    if cov_arr.shape != (r_arr.size, r_arr.size):
        raise ValueError(
            "cov must have shape (r.size, r.size). "
            f"Got cov.shape={cov_arr.shape} and r.size={r_arr.size}."
        )

    if rp_bin_edges is None:
        return r_arr, cov_arr

    return hankel.backend.bin_radial_matrix(r_arr, cov_arr, rp_bin_edges)


def _annular_noise_covariance(
    rp_bin_edges: ArrayLike,
    amplitude: float,
) -> np.ndarray:
    """Return the exact infinite-range white-noise covariance of annuli.

    Args:
        rp_bin_edges: Positive, strictly increasing radial bin edges.
        amplitude: Constant Fourier-space noise amplitude.

    Returns:
        Diagonal annular covariance matrix.
    """
    edges = as_1d_float_array(rp_bin_edges, "rp_bin_edges")

    if (
        edges.size < 2
        or np.any(~np.isfinite(edges))
        or np.any(edges <= 0.0)
        or np.any(np.diff(edges) <= 0.0)
    ):
        raise ValueError(
            "rp_bin_edges must contain at least two finite, positive, "
            "strictly increasing edges."
        )

    if not np.isfinite(amplitude) or amplitude < 0.0:
        raise ValueError("Noise amplitude must be finite and non-negative.")

    area = np.pi * np.diff(edges) * (edges[1:] + edges[:-1])

    return np.diag(amplitude / area)


def _use_analytical_binning(
    hankel: HankelTransform,
    rp_bin_edges: ArrayLike | None,
    order: int,
    analytical_binning: bool,
) -> bool:
    """Return whether direct analytical annular projection is supported."""
    return (
        analytical_binning
        and rp_bin_edges is not None
        and order in (0, 2)
        and isinstance(hankel.backend, HankelMatrixZeros)
    )


def _project_covariance(
    hankel: HankelTransform,
    *,
    k_pk: ArrayLike,
    pk1: ArrayLike,
    pk2: ArrayLike,
    order: int,
    taper: bool,
    taper_kwargs: dict | None,
    rp_bin_edges: ArrayLike | None,
    analytical_binning: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Project covariance directly into annuli when supported."""
    kwargs = {
        "k_pk": k_pk,
        "pk1": pk1,
        "pk2": pk2,
        "order": order,
        "taper": taper,
        "taper_kwargs": taper_kwargs,
    }

    if analytical_binning:
        kwargs["r_bins"] = rp_bin_edges

    return hankel.backend.projected_covariance(**kwargs)


def delta_sigma_gm_covariance(
    hankel: HankelTransform,
    k: ArrayLike,
    pk_gg: ArrayLike,
    pk_gm: ArrayLike,
    pk_mm: ArrayLike,
    *,
    omega_m: float,
    rho_crit: float,
    delta_pi_gm_squared_window: float,
    sigma_crit_eff_squared: float,
    shape_noise: float,
    shot_noise: float,
    volume: float,
    rp_bin_edges: ArrayLike | None = None,
    analytical_binning: bool = True,
    analytical_noise: bool = True,
    order: int = 2,
    taper: bool = False,
    taper_kwargs: dict | None = None,
    gkgk_taper: bool = False,
    gkgk_taper_kwargs: dict | None = None,
    pair_shape_noise_amplitude: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the auto-covariance of the galaxy-matter Delta Sigma signal.

    This block describes the uncertainty of a Delta Sigma measurement from lens
    galaxy positions and source galaxy shapes. It combines the covariance from
    lens-density and shear fluctuations with the covariance from their shared
    matter fluctuations, including lens shot noise, source shape noise, survey
    volume, and squared line-of-sight window weighting.

    Args:
        hankel: Hankel transform object used to project Fourier-space covariance
            terms into projected-radius space.
        k: Wavenumber grid in ``h / Mpc``.
        pk_gg: Lens-averaged galaxy-galaxy power spectrum evaluated on ``k``.
        pk_gm: Lens-averaged galaxy-matter power spectrum evaluated on ``k``.
        pk_mm: Lens-averaged matter-matter power spectrum evaluated on ``k``.
        omega_m: Present-day matter density parameter.
        rho_crit: Critical density factor used to convert matter fluctuations into
            Delta Sigma units.
        delta_pi_gm_squared_window: Squared line-of-sight window factor for the
            galaxy-matter auto-covariance.
        sigma_crit_eff_squared: Effective squared critical surface density for
            the lens-source bin pair.
        shape_noise: Source shape noise contribution.
        shot_noise: Lens shot noise contribution.
        volume: Effective survey volume for the lens bin.
        rp_bin_edges: Optional projected-radius bin edges for the final covariance.
            If omitted, the covariance is returned on the Hankel radial grid.
        analytical_binning: Whether to use direct analytical annular
            averaging when supported by the Hankel backend and Bessel
            order. Otherwise, use numerical radial averaging.
        analytical_noise: Whether to integrate constant pure noise
            exactly over the full Fourier domain for supported,
            untapered annular projections.
        order: Bessel order associated with the projected Delta Sigma statistic.
        taper: Whether to taper the lens-density and shear-fluctuation term before
            projection.
        taper_kwargs: Optional taper settings for the lens-density and
            shear-fluctuation term.
        gkgk_taper: Whether to taper the shared matter-fluctuation term before
            projection.
        gkgk_taper_kwargs: Optional taper settings for the shared
            matter-fluctuation term.
        pair_shape_noise_amplitude: Optional pair-weighted projected Delta Sigma
            noise amplitude in
            :math:`(\mathrm{Mpc}/h)^2(h M_\odot/\mathrm{pc}^2)^2`.
            Replaces the independent-pair noise contribution only.
            If omitted, the original noise normalization is retained.

    Returns:
        Projected radii and the ``gm x gm`` Delta Sigma covariance matrix.
    """
    k = np.asarray(k, dtype=float)
    pk_gg = np.asarray(pk_gg, dtype=float)
    pk_gm = np.asarray(pk_gm, dtype=float)
    pk_mm = np.asarray(pk_mm, dtype=float)

    validate_power_spectrum_inputs(k, pk_gg)
    validate_power_spectrum_inputs(k, pk_gm)
    validate_power_spectrum_inputs(k, pk_mm)
    validate_positive_scalar(omega_m, "omega_m")
    validate_positive_scalar(rho_crit, "rho_crit")
    validate_positive_scalar(
        delta_pi_gm_squared_window,
        "delta_pi_gm_squared_window",
    )
    validate_positive_scalar(sigma_crit_eff_squared, "sigma_crit_eff_squared")
    validate_positive_scalar(shape_noise, "shape_noise")
    validate_positive_scalar(shot_noise, "shot_noise")
    validate_positive_scalar(volume, "volume")


    p_g = pk_gg
    p_kappa = pk_mm * (rho_crit * omega_m) ** 2 * delta_pi_gm_squared_window
    p_gk = pk_gm * rho_crit * omega_m

    shape_delta_sigma_noise = shape_noise * sigma_crit_eff_squared

    if pair_shape_noise_amplitude is not None:
        validate_positive_scalar(
            pair_shape_noise_amplitude,
            "pair_shape_noise_amplitude",
        )

        total_galaxy_power = p_g + shot_noise

        if not np.all(np.isfinite(total_galaxy_power)) or np.any(total_galaxy_power <= 0.0):
            raise ValueError("Total galaxy power must be finite and positive.")

    analytical_binning = _use_analytical_binning(
        hankel, rp_bin_edges, order, analytical_binning
    )
    use_analytical_noise = (
        analytical_noise and analytical_binning and not taper
    )

    if use_analytical_noise:
        pair_noise = (
            shape_delta_sigma_noise
            if pair_shape_noise_amplitude is None
            else pair_shape_noise_amplitude
        )

        r_ggkk, cov_ggkk = _project_covariance(
            hankel,
            k_pk=k,
            pk1=p_g + shot_noise,
            pk2=p_kappa,
            order=order,
            taper=False,
            taper_kwargs=None,
            rp_bin_edges=rp_bin_edges,
            analytical_binning=True,
        )

        _, cov_mixed_shape = _project_covariance(
            hankel,
            k_pk=k,
            pk1=p_g,
            pk2=np.full_like(k, shape_delta_sigma_noise),
            order=order,
            taper=False,
            taper_kwargs=None,
            rp_bin_edges=rp_bin_edges,
            analytical_binning=True,
        )

        cov_ggkk += cov_mixed_shape
        cov_ggkk += _annular_noise_covariance(
            rp_bin_edges,
            shot_noise * pair_noise,
        )
    else:
        p_ggkk = p_kappa + shape_delta_sigma_noise

        if pair_shape_noise_amplitude is not None:
            p_ggkk = (
                p_kappa
                + (
                    p_g * shape_delta_sigma_noise
                    + shot_noise * pair_shape_noise_amplitude
                )
                / total_galaxy_power
            )

        r_ggkk, cov_ggkk = _project_covariance(
            hankel,
            k_pk=k,
            pk1=p_g + shot_noise,
            pk2=p_ggkk,
            order=order,
            taper=taper,
            taper_kwargs=taper_kwargs,
            rp_bin_edges=rp_bin_edges,
            analytical_binning=analytical_binning,
        )

    r_gkgk, cov_gkgk = _project_covariance(
        hankel,
        k_pk=k,
        pk1=p_gk,
        pk2=p_gk,
        order=order,
        taper=gkgk_taper,
        taper_kwargs=gkgk_taper_kwargs,
        rp_bin_edges=rp_bin_edges,
        analytical_binning=analytical_binning,
    )

    if r_gkgk.shape != r_ggkk.shape or not np.allclose(r_gkgk, r_ggkk):
        raise ValueError(
            "The ggkk and gkgk covariance terms must be evaluated on the same "
            "radial grid before they can be combined."
        )

    cov = (cov_ggkk + cov_gkgk * delta_pi_gm_squared_window) / volume

    if analytical_binning:
        return r_ggkk, cov

    return _covariance_on_requested_radius_grid(
        hankel, r_ggkk, cov, rp_bin_edges
    )


def delta_sigma_gg_covariance(
    hankel: HankelTransform,
    k: ArrayLike,
    pk_gg: ArrayLike,
    *,
    rho_crit: float,
    delta_pi_gg: float,
    shot_noise: float,
    volume: float,
    rp_bin_edges: ArrayLike | None = None,
    analytical_binning: bool = True,
    analytical_noise: bool = True,
    order: int = 2,
    taper: bool = False,
    taper_kwargs: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the auto-covariance of the galaxy-galaxy Delta Sigma-like signal.

    This block describes the uncertainty of the clustering-style projected
    galaxy-density measurement written in Delta Sigma units. It is controlled by
    the lens galaxy auto-power spectrum, lens shot noise, the line-of-sight depth
    of the lens bin, and the effective survey volume.

    Args:
        hankel: Hankel transform object used to project Fourier-space covariance
            terms into projected-radius space.
        k: Wavenumber grid in ``h / Mpc``.
        pk_gg: Lens-averaged galaxy-galaxy power spectrum evaluated on ``k``.
        rho_crit: Critical density factor used to express the projected clustering
            covariance in Delta Sigma-like units.
        delta_pi_gg: Line-of-sight width or window factor for the galaxy-galaxy
            covariance block.
        shot_noise: Lens shot noise contribution.
        volume: Effective survey volume for the lens bin.
        rp_bin_edges: Optional projected-radius bin edges for the final covariance.
        analytical_binning: Whether to use direct analytical annular
            averaging when supported by the Hankel backend and Bessel
            order. Otherwise, use numerical radial averaging.
        analytical_noise: Whether to integrate constant pure noise
            exactly over the full Fourier domain for supported,
            untapered annular projections.
        order: Bessel order associated with the projected statistic.
        taper: Whether to smoothly suppress the edges of the input ``k`` range before
            projection. This reduces artificial oscillations in projected-radius space
            caused by the finite Fourier-space range.
        taper_kwargs: Optional taper window settings. Accepted keys are
            ``low_k_lower``, ``low_k_upper``, ``large_k_lower``, and
            ``large_k_upper``. If not provided, default windows are chosen from the
            first and last values of ``k``.

    Returns:
        Projected radii and the ``gg x gg`` Delta Sigma covariance matrix.
    """
    k = np.asarray(k, dtype=float)
    pk_gg = np.asarray(pk_gg, dtype=float)

    validate_power_spectrum_inputs(k, pk_gg)
    validate_positive_scalar(rho_crit, "rho_crit")
    validate_positive_scalar(delta_pi_gg, "delta_pi_gg")
    validate_positive_scalar(shot_noise, "shot_noise")
    validate_positive_scalar(volume, "volume")


    p_g = pk_gg

    analytical_binning = _use_analytical_binning(
        hankel, rp_bin_edges, order, analytical_binning
    )
    use_analytical_noise = (
        analytical_noise and analytical_binning and not taper
    )

    if use_analytical_noise:
        r, cov = _project_covariance(
            hankel,
            k_pk=k,
            pk1=p_g,
            pk2=p_g + 2.0 * shot_noise,
            order=order,
            taper=False,
            taper_kwargs=None,
            rp_bin_edges=rp_bin_edges,
            analytical_binning=True,
        )

        cov += _annular_noise_covariance(
            rp_bin_edges,
            shot_noise**2,
        )
    else:
        r, cov = _project_covariance(
            hankel,
            k_pk=k,
            pk1=p_g + shot_noise,
            pk2=p_g + shot_noise,
            order=order,
            taper=taper,
            taper_kwargs=taper_kwargs,
            rp_bin_edges=rp_bin_edges,
            analytical_binning=analytical_binning,
        )

    cov = cov * 2.0 * delta_pi_gg * rho_crit**2 / volume

    if analytical_binning:
        return r, cov

    return _covariance_on_requested_radius_grid(
        hankel, r, cov, rp_bin_edges
    )


def delta_sigma_gm_gg_cross_covariance(
    hankel: HankelTransform,
    k: ArrayLike,
    pk_gg: ArrayLike,
    pk_gm: ArrayLike,
    *,
    omega_m: float,
    rho_crit: float,
    delta_pi_gm_gg: float,
    shot_noise: float,
    volume: float,
    rp_bin_edges: ArrayLike | None = None,
    analytical_binning: bool = True,
    order: int = 2,
    taper: bool = False,
    taper_kwargs: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the cross-covariance between galaxy-matter and galaxy-galaxy signals.

    This block describes how fluctuations in the lensing-style Delta Sigma
    measurement covary with fluctuations in the projected galaxy-density
    measurement. It couples the galaxy-matter and galaxy-galaxy power spectrum
    terms through the shared lens density field and the relevant line-of-sight
    window overlap.

    Args:
        hankel: Hankel transform object used to project Fourier-space covariance
            terms into projected-radius space.
        k: Wavenumber grid in ``h / Mpc``.
        pk_gg: Lens-averaged galaxy-galaxy power spectrum evaluated on ``k``.
        pk_gm: Lens-averaged galaxy-matter power spectrum evaluated on ``k``.
        omega_m: Present-day matter density parameter.
        rho_crit: Critical density factor used to convert matter fluctuations into
            Delta Sigma units.
        delta_pi_gm_gg: Line-of-sight overlap factor between the ``gm`` and ``gg``
            covariance terms.
        shot_noise: Lens shot noise contribution.
        volume: Effective survey volume for the lens bin.
        rp_bin_edges: Optional projected-radius bin edges for the final covariance.
        analytical_binning: Whether to use direct analytical annular
            averaging when supported by the Hankel backend and Bessel
            order. Otherwise, use numerical radial averaging.
        order: Bessel order associated with the projected statistic.
        taper: Whether to smoothly suppress the edges of the input ``k`` range before
            projection. This reduces artificial oscillations in projected-radius space
            caused by the finite Fourier-space range.
        taper_kwargs: Optional taper window settings. Accepted keys are
            ``low_k_lower``, ``low_k_upper``, ``large_k_lower``, and
            ``large_k_upper``. If not provided, default windows are chosen from the
            first and last values of ``k``.

    Returns:
        Projected radii and the ``gm x gg`` Delta Sigma cross-covariance matrix.
    """
    k = np.asarray(k, dtype=float)
    pk_gg = np.asarray(pk_gg, dtype=float)
    pk_gm = np.asarray(pk_gm, dtype=float)

    validate_power_spectrum_inputs(k, pk_gg)
    validate_power_spectrum_inputs(k, pk_gm)
    validate_positive_scalar(omega_m, "omega_m")
    validate_positive_scalar(rho_crit, "rho_crit")
    validate_positive_scalar(delta_pi_gm_gg, "delta_pi_gm_gg")
    validate_positive_scalar(shot_noise, "shot_noise")
    validate_positive_scalar(volume, "volume")


    p_g = pk_gg
    p_gk = pk_gm * rho_crit * omega_m

    analytical_binning = _use_analytical_binning(
        hankel, rp_bin_edges, order, analytical_binning
    )

    r, cov = _project_covariance(
        hankel,
        k_pk=k,
        pk1=p_gk,
        pk2=p_g + shot_noise,
        order=order,
        taper=taper,
        taper_kwargs=taper_kwargs,
        rp_bin_edges=rp_bin_edges,
        analytical_binning=analytical_binning,
    )

    cov = cov * 2.0 * delta_pi_gm_gg * rho_crit / volume

    if analytical_binning:
        return r, cov

    return _covariance_on_requested_radius_grid(
        hankel, r, cov, rp_bin_edges
    )


def joint_delta_sigma_covariance(
    cov_gm_gm: ArrayLike,
    cov_gg_gg: ArrayLike,
    cov_gm_gg: ArrayLike,
) -> np.ndarray:
    r"""Return the joint covariance matrix for ``gm`` and ``gg`` Delta Sigma data.

    The output matrix is ordered with the galaxy-matter Delta Sigma data vector
    first and the galaxy-galaxy Delta Sigma-like data vector second. The off-diagonal
    blocks contain the cross-covariance between the two projected observables.

    Args:
        cov_gm_gm: Auto-covariance block for the galaxy-matter Delta Sigma signal.
        cov_gg_gg: Auto-covariance block for the galaxy-galaxy Delta Sigma-like
            signal.
        cov_gm_gg: Cross-covariance block between the ``gm`` and ``gg`` signals.

    Returns:
        Joint block covariance matrix ordered as
        ``[DeltaSigma_gm, DeltaSigma_gg]``.
    """
    cov_gm_gm, cov_gg_gg, cov_gm_gg = validate_joint_covariance_blocks(
        cov_gm_gm,
        cov_gg_gg,
        cov_gm_gg,
    )

    return np.block(
        [
            [cov_gm_gm, cov_gm_gg],
            [cov_gm_gg.T, cov_gg_gg],
        ]
    )
