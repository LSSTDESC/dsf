"""Gaussian covariance blocks for projected Delta Sigma observables.

Computes galaxy-matter and galaxy-galaxy auto-covariances and their
cross-covariance for a single tomographic pair. Fourier integrals are
evaluated using Hankel transforms.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dsf.hankel.matrix_zeros import HankelMatrixZeros
from dsf.hankel.transform import HankelTransform
from dsf.utils.types import ArrayLike, FloatArray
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
) -> tuple[FloatArray, FloatArray]:
    """Return covariance on the requested radial grid.

    Args:
        hankel: Hankel transform.
        r: Projected radial grid.
        cov: Covariance matrix on ``r``.
        rp_bin_edges: Projected radial bin edges, if binning is requested.

    Returns:
        Original or binned radii and covariance matrix.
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
) -> FloatArray:
    """Integrate constant Fourier noise over the full wavenumber domain.

    Args:
        rp_bin_edges: Positive, strictly increasing radial bin edges.
        amplitude: Constant Fourier noise amplitude.

    Returns:
        Diagonal covariance with each entry equal to the amplitude
        divided by the corresponding annular area.
    """
    edges = as_1d_float_array(rp_bin_edges, "rp_bin_edges")

    if (
        edges.size < 2
        or np.any(~np.isfinite(edges))
        or np.any(edges <= 0.0)
        or np.any(np.diff(edges) <= 0.0)
    ):
        raise ValueError(
            "rp_bin_edges must contain at least two finite, positive, strictly increasing edges."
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
    """Check whether analytical annular projection is supported.

    Args:
        hankel: Hankel transform.
        rp_bin_edges: Requested radial bin edges.
        order: Bessel order.
        analytical_binning: Whether analytical binning is requested.

    Returns:
        Whether the matrix zeros backend can perform analytical
        annular projection for the requested Bessel order.
    """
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
    taper_kwargs: dict[str, Any] | None,
    rp_bin_edges: ArrayLike | None,
    analytical_binning: bool,
) -> tuple[FloatArray, FloatArray]:
    """Project a product of power spectra into radial covariance.

    Args:
        hankel: Hankel transform.
        k_pk: Wavenumber grid.
        pk1: First power spectrum.
        pk2: Second power spectrum.
        order: Bessel order.
        taper: Whether to taper the spectra.
        taper_kwargs: Taper settings.
        rp_bin_edges: Requested radial bin edges.
        analytical_binning: Whether to project directly into annuli.

    Returns:
        Projected radii and covariance matrix.
    """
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
    taper_kwargs: dict[str, Any] | None = None,
    gkgk_taper: bool = False,
    gkgk_taper_kwargs: dict[str, Any] | None = None,
    pair_shape_noise_amplitude: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Compute the Gaussian galaxy-matter Delta Sigma covariance.

    Combines the galaxy and matter auto-power contribution with the
    squared galaxy-matter cross-power contribution. Includes lens shot
    noise, source shape noise, and the squared line-of-sight window integral.

    Args:
        hankel: Hankel transform.
        k: Wavenumber grid in ``h_ref / Mpc``.
        pk_gg: Galaxy-galaxy power spectrum in ``(Mpc / h_ref)^3``.
        pk_gm: Galaxy-matter power spectrum in ``(Mpc / h_ref)^3``.
        pk_mm: Matter power spectrum in ``(Mpc / h_ref)^3``.
        omega_m: Present-day matter density parameter.
        rho_crit: Critical density factor in projected DSF units.
        delta_pi_gm_squared_window: Integral of the squared lensing
            window in ``Mpc / h_ref``.
        sigma_crit_eff_squared: Effective squared critical surface density.
        shape_noise: Projected source shape noise in ``(Mpc / h_ref)^2``.
        shot_noise: Lens shot noise in ``(Mpc / h_ref)^3``.
        volume: Lens survey volume in ``(Mpc / h_ref)^3``.
        rp_bin_edges: Projected radial bin edges in ``Mpc / h_ref``.
            If omitted, return the covariance on the transform grid.
        analytical_binning: Use analytical annular averaging when supported.
        analytical_noise: Integrate constant pure noise over the full
            Fourier domain for supported untapered annular projections.
        order: Bessel order.
        taper: Taper the galaxy and matter auto-power contribution.
        taper_kwargs: Taper settings for the auto-power contribution.
        gkgk_taper: Taper the squared galaxy-matter cross-power contribution.
        gkgk_taper_kwargs: Taper settings for the cross-power contribution.
        pair_shape_noise_amplitude: Pair-weighted Delta Sigma noise amplitude
            in :math:`(\mathrm{Mpc}/h_{\rm ref})^2
            (h_{\rm ref} M_\odot/\mathrm{pc}^2)^2`.
            Replaces only the independent-pair noise contribution.

    Returns:
        Projected radii and galaxy-matter covariance matrix.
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

    analytical_binning = _use_analytical_binning(hankel, rp_bin_edges, order, analytical_binning)
    use_analytical_noise = analytical_noise and analytical_binning and not taper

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
                + (p_g * shape_delta_sigma_noise + shot_noise * pair_shape_noise_amplitude)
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

    return _covariance_on_requested_radius_grid(hankel, r_ggkk, cov, rp_bin_edges)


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
    taper_kwargs: dict[str, Any] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compute the Gaussian projected galaxy-galaxy covariance.

    Projects the squared galaxy power spectrum including shot noise,
    with the lens line-of-sight width and survey volume normalization.

    Args:
        hankel: Hankel transform.
        k: Wavenumber grid in ``h_ref / Mpc``.
        pk_gg: Galaxy-galaxy power spectrum in ``(Mpc / h_ref)^3``.
        rho_crit: Critical density factor in projected DSF units.
        delta_pi_gg: Lens line-of-sight width in ``Mpc / h_ref``.
        shot_noise: Lens shot noise in ``(Mpc / h_ref)^3``.
        volume: Lens survey volume in ``(Mpc / h_ref)^3``.
        rp_bin_edges: Projected radial bin edges in ``Mpc / h_ref``.
        analytical_binning: Use analytical annular averaging when supported.
        analytical_noise: Integrate constant pure noise over the full
            Fourier domain for supported untapered annular projections.
        order: Bessel order.
        taper: Whether to taper the spectra before projection.
        taper_kwargs: Taper window settings.

    Returns:
        Projected radii and galaxy-galaxy covariance matrix.
    """
    k = np.asarray(k, dtype=float)
    pk_gg = np.asarray(pk_gg, dtype=float)

    validate_power_spectrum_inputs(k, pk_gg)
    validate_positive_scalar(rho_crit, "rho_crit")
    validate_positive_scalar(delta_pi_gg, "delta_pi_gg")
    validate_positive_scalar(shot_noise, "shot_noise")
    validate_positive_scalar(volume, "volume")

    p_g = pk_gg

    analytical_binning = _use_analytical_binning(hankel, rp_bin_edges, order, analytical_binning)
    use_analytical_noise = analytical_noise and analytical_binning and not taper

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

    return _covariance_on_requested_radius_grid(hankel, r, cov, rp_bin_edges)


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
    taper_kwargs: dict[str, Any] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compute the Gaussian cross-covariance between gm and gg signals.

    Projects the galaxy-matter power spectrum multiplied by the galaxy
    power spectrum including shot noise, with the line-of-sight window
    overlap and survey volume normalization.

    Args:
        hankel: Hankel transform.
        k: Wavenumber grid in ``h_ref / Mpc``.
        pk_gg: Galaxy-galaxy power spectrum in ``(Mpc / h_ref)^3``.
        pk_gm: Galaxy-matter power spectrum in ``(Mpc / h_ref)^3``.
        omega_m: Present-day matter density parameter.
        rho_crit: Critical density factor in projected DSF units.
        delta_pi_gm_gg: Line-of-sight window overlap in ``Mpc / h_ref``.
        shot_noise: Lens shot noise in ``(Mpc / h_ref)^3``.
        volume: Lens survey volume in ``(Mpc / h_ref)^3``.
        rp_bin_edges: Projected radial bin edges in ``Mpc / h_ref``.
        analytical_binning: Use analytical annular averaging when supported.
        order: Bessel order.
        taper: Whether to taper the spectra before projection.
        taper_kwargs: Taper window settings.

    Returns:
        Projected radii and gm-gg cross-covariance matrix.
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

    analytical_binning = _use_analytical_binning(hankel, rp_bin_edges, order, analytical_binning)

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

    return _covariance_on_requested_radius_grid(hankel, r, cov, rp_bin_edges)


def joint_delta_sigma_covariance(
    cov_gm_gm: ArrayLike,
    cov_gg_gg: ArrayLike,
    cov_gm_gg: ArrayLike,
) -> FloatArray:
    """Assemble the joint gm and gg covariance matrix.

    Args:
        cov_gm_gm: Galaxy-matter auto-covariance.
        cov_gg_gg: Galaxy-galaxy auto-covariance.
        cov_gm_gg: Cross-covariance with gm rows and gg columns.

    Returns:
        Joint covariance ordered as gm followed by gg, with the
        transposed cross-covariance in the lower-left block.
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
