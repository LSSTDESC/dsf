"""Scientific regression tests for analytical covariance noise."""

import numpy as np
import pytest

from dsf.covariance.ingredients.cov_blocks import (
    delta_sigma_gg_covariance,
    delta_sigma_gm_covariance,
    delta_sigma_gm_gg_cross_covariance,
    joint_delta_sigma_covariance,
)
from dsf.hankel.transform import HankelTransform


@pytest.mark.parametrize("backend", ["matrix_zeros", "matrix_direct"])
@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("pair_scale", [None, 0.5, 1.0, 2.0])
def test_exact_noise_is_independent_of_numerical_settings(
    backend, order, pair_scale
):
    """Tests that pure noise is independent of numerical integration settings."""
    edges = np.geomspace(1.0, 8.0, 10)

    omega_m = 0.3
    rho_crit = 0.28
    volume = 1.0e8

    pi_gm = 1500.0
    pi_gg = 1200.0
    pi_cross = 1000.0

    shot = 10.0
    shape = 0.02
    sigma_crit_sq = 1.0e6

    shape_amplitude = shape * sigma_crit_sq

    pair_amplitude = (
        None
        if pair_scale is None
        else pair_scale * shape_amplitude
    )

    effective_amplitude = (
        shape_amplitude
        if pair_amplitude is None
        else pair_amplitude
    )

    area = np.pi * np.diff(edges**2)
    centers = np.sqrt(edges[:-1] * edges[1:])

    expected_gm = np.diag(
        shot * effective_amplitude / (volume * area)
    )

    expected_gg = np.diag(
        2.0 * pi_gg * rho_crit**2 * shot**2
        / (volume * area)
    )

    expected_cross = np.zeros_like(expected_gm)

    configurations = [
        (0.05, 10.0, 1000, 20),
        (0.05, 20.0, 1500, 50),
        (0.02, 40.0, 4000, 200),
    ]

    previous = None

    for k_min, k_max, n_k, n_r in configurations:
        kwargs = (
            dict(n_zeros=n_k, n_zeros_step=500)
            if backend == "matrix_zeros"
            else dict(n_k=n_k, n_r=n_r)
        )

        hankel = HankelTransform(
            backend=backend,
            r_min=0.5,
            r_max=10.0,
            k_min=k_min,
            k_max=k_max,
            orders=(order,),
            **kwargs,
        )

        k = hankel.backend.k[order]
        zero = np.zeros_like(k)

        common = dict(
            shot_noise=shot,
            volume=volume,
            rp_bin_edges=edges,
            order=order,
            taper=False,
        )

        r_gm, gm = delta_sigma_gm_covariance(
            hankel,
            k,
            zero,
            zero,
            zero,
            omega_m=omega_m,
            rho_crit=rho_crit,
            delta_pi_gm_squared_window=pi_gm,
            sigma_crit_eff_squared=sigma_crit_sq,
            shape_noise=shape,
            pair_shape_noise_amplitude=pair_amplitude,
            **common,
        )

        r_gg, gg = delta_sigma_gg_covariance(
            hankel,
            k,
            zero,
            rho_crit=rho_crit,
            delta_pi_gg=pi_gg,
            **common,
        )

        r_cross, cross = delta_sigma_gm_gg_cross_covariance(
            hankel,
            k,
            zero,
            zero,
            omega_m=omega_m,
            rho_crit=rho_crit,
            delta_pi_gm_gg=pi_cross,
            **common,
        )

        for r in (r_gm, r_gg, r_cross):
            np.testing.assert_allclose(
                r, centers, rtol=1.0e-14, atol=0.0
            )

        np.testing.assert_allclose(
            gm, expected_gm, rtol=1.0e-14, atol=0.0
        )

        np.testing.assert_allclose(
            gg, expected_gg, rtol=1.0e-14, atol=0.0
        )

        np.testing.assert_array_equal(
            cross, expected_cross
        )

        joint = joint_delta_sigma_covariance(gm, gg, cross)

        assert np.all(np.isfinite(joint))
        assert np.all(np.linalg.eigvalsh(joint) > 0.0)

        if previous is not None:
            np.testing.assert_array_equal(joint, previous)

        previous = joint.copy()


@pytest.mark.parametrize("backend", ["matrix_zeros", "matrix_direct"])
@pytest.mark.parametrize("order", [0, 2])
def test_numerical_noise_preserves_finite_band_projection(
    backend, order
):
    """Tests that disabling exact noise preserves finite-band integration."""
    edges = np.geomspace(1.0, 8.0, 10)

    kwargs = (
        dict(n_zeros=1500, n_zeros_step=500)
        if backend == "matrix_zeros"
        else dict(n_k=1500, n_r=100)
    )

    hankel = HankelTransform(
        backend=backend,
        r_min=0.5,
        r_max=10.0,
        k_min=0.05,
        k_max=10.0,
        orders=(order,),
        **kwargs,
    )

    k = hankel.backend.k[order]
    zero = np.zeros_like(k)
    ones = np.ones_like(k)

    shot = 10.0
    shape = 0.02
    sigma_crit_sq = 1.0e6
    volume = 1.0e8
    rho_crit = 0.28
    pi_gg = 1200.0

    _, kernel = hankel.backend.projected_covariance(
        k_pk=k,
        pk1=ones,
        pk2=ones,
        order=order,
        r_bins=edges,
        taper=False,
    )

    common = dict(
        shot_noise=shot,
        volume=volume,
        rp_bin_edges=edges,
        order=order,
        taper=False,
        analytical_noise=False,
    )

    _, gm = delta_sigma_gm_covariance(
        hankel,
        k,
        zero,
        zero,
        zero,
        omega_m=0.3,
        rho_crit=rho_crit,
        delta_pi_gm_squared_window=1500.0,
        sigma_crit_eff_squared=sigma_crit_sq,
        shape_noise=shape,
        **common,
    )

    _, gg = delta_sigma_gg_covariance(
        hankel,
        k,
        zero,
        rho_crit=rho_crit,
        delta_pi_gg=pi_gg,
        **common,
    )

    expected_gm = (
        kernel * shot * shape * sigma_crit_sq / volume
    )

    expected_gg = (
        kernel * 2.0 * pi_gg * rho_crit**2
        * shot**2 / volume
    )

    np.testing.assert_allclose(
        gm, expected_gm, rtol=1.0e-12, atol=1.0e-15
    )

    np.testing.assert_allclose(
        gg, expected_gg, rtol=1.0e-12, atol=1.0e-15
    )

    exact_kernel = np.diag(
        1.0 / (np.pi * np.diff(edges**2))
    )

    relative_difference = (
        np.max(np.abs(kernel - exact_kernel))
        / np.max(np.abs(exact_kernel))
    )

    assert relative_difference > 1.0e-3


@pytest.mark.parametrize("backend", ["matrix_zeros", "matrix_direct"])
@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("pair_scale", [None, 0.5, 2.0])
def test_tapered_covariance_preserves_numerical_noise(
    backend, order, pair_scale
):
    """Tests that explicit tapering preserves numerical noise integration."""
    edges = np.geomspace(1.0, 8.0, 10)

    kwargs = (
        dict(n_zeros=1500, n_zeros_step=500)
        if backend == "matrix_zeros"
        else dict(n_k=1500, n_r=100)
    )

    hankel = HankelTransform(
        backend=backend,
        r_min=0.5,
        r_max=10.0,
        k_min=0.05,
        k_max=20.0,
        orders=(order,),
        **kwargs,
    )

    k = hankel.backend.k[order]

    pk_mm = 100.0 / (1.0 + k**2)
    pk_gg = 2.25 * pk_mm
    pk_gm = 1.5 * pk_mm

    shot = 10.0
    shape = 0.02
    sigma_crit_sq = 1.0e6

    pair_amplitude = (
        None
        if pair_scale is None
        else pair_scale * shape * sigma_crit_sq
    )

    common = dict(
        shot_noise=shot,
        volume=1.0e8,
        rp_bin_edges=edges,
        order=order,
        taper=True,
    )

    gm_kwargs = dict(
        omega_m=0.3,
        rho_crit=0.28,
        delta_pi_gm_squared_window=1500.0,
        sigma_crit_eff_squared=sigma_crit_sq,
        shape_noise=shape,
        pair_shape_noise_amplitude=pair_amplitude,
        **common,
    )

    gg_kwargs = dict(
        rho_crit=0.28,
        delta_pi_gg=1200.0,
        **common,
    )

    r_gm_auto, gm_auto = delta_sigma_gm_covariance(
        hankel,
        k,
        pk_gg,
        pk_gm,
        pk_mm,
        analytical_noise=True,
        **gm_kwargs,
    )

    r_gm_numeric, gm_numeric = delta_sigma_gm_covariance(
        hankel,
        k,
        pk_gg,
        pk_gm,
        pk_mm,
        analytical_noise=False,
        **gm_kwargs,
    )

    r_gg_auto, gg_auto = delta_sigma_gg_covariance(
        hankel,
        k,
        pk_gg,
        analytical_noise=True,
        **gg_kwargs,
    )

    r_gg_numeric, gg_numeric = delta_sigma_gg_covariance(
        hankel,
        k,
        pk_gg,
        analytical_noise=False,
        **gg_kwargs,
    )

    np.testing.assert_array_equal(r_gm_auto, r_gm_numeric)
    np.testing.assert_array_equal(r_gg_auto, r_gg_numeric)

    np.testing.assert_array_equal(gm_auto, gm_numeric)
    np.testing.assert_array_equal(gg_auto, gg_numeric)

    assert np.all(np.isfinite(gm_auto))
    assert np.all(np.isfinite(gg_auto))


@pytest.mark.parametrize("backend", ["matrix_zeros", "matrix_direct"])
@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("method", ["gradient", "voronoi", "polynomial"])
def test_legacy_radial_binning_preserves_numerical_noise(
    backend, order, method
):
    """Tests that legacy radial averaging preserves numerical noise."""
    edges = np.geomspace(1.0, 8.0, 10)

    kwargs = (
        dict(n_zeros=1500, n_zeros_step=500)
        if backend == "matrix_zeros"
        else dict(n_k=1500, n_r=200)
    )

    hankel = HankelTransform(
        backend=backend,
        r_min=0.5,
        r_max=10.0,
        k_min=0.05,
        k_max=20.0,
        orders=(order,),
        radial_weight_method=method,
        **kwargs,
    )

    k = hankel.backend.k[order]

    pk_mm = 100.0 / (1.0 + k**2)
    pk_gg = 2.25 * pk_mm
    pk_gm = 1.5 * pk_mm

    common = dict(
        shot_noise=10.0,
        volume=1.0e8,
        rp_bin_edges=edges,
        order=order,
        taper=False,
        analytical_binning=False,
    )

    gm_kwargs = dict(
        omega_m=0.3,
        rho_crit=0.28,
        delta_pi_gm_squared_window=1500.0,
        sigma_crit_eff_squared=1.0e6,
        shape_noise=0.02,
        **common,
    )

    gg_kwargs = dict(
        rho_crit=0.28,
        delta_pi_gg=1200.0,
        **common,
    )

    _, gm_auto = delta_sigma_gm_covariance(
        hankel,
        k,
        pk_gg,
        pk_gm,
        pk_mm,
        analytical_noise=True,
        **gm_kwargs,
    )

    _, gm_numeric = delta_sigma_gm_covariance(
        hankel,
        k,
        pk_gg,
        pk_gm,
        pk_mm,
        analytical_noise=False,
        **gm_kwargs,
    )

    _, gg_auto = delta_sigma_gg_covariance(
        hankel,
        k,
        pk_gg,
        analytical_noise=True,
        **gg_kwargs,
    )

    _, gg_numeric = delta_sigma_gg_covariance(
        hankel,
        k,
        pk_gg,
        analytical_noise=False,
        **gg_kwargs,
    )

    np.testing.assert_array_equal(gm_auto, gm_numeric)
    np.testing.assert_array_equal(gg_auto, gg_numeric)
