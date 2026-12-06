"""Independent scientific benchmarks for Gaussian covariance blocks."""

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import jv

from dsf import HankelTransform
from dsf.covariance.ingredients.cov_blocks import (
    delta_sigma_gg_covariance,
    delta_sigma_gm_covariance,
    delta_sigma_gm_gg_cross_covariance,
    joint_delta_sigma_covariance,
)


@pytest.mark.parametrize("correlation", [0.0, 0.5, 1.0])
def test_gaussian_covariance_blocks(correlation):
    """Tests that covariance blocks recover independently integrated amplitudes."""
    hankel = HankelTransform(
        backend="matrix_zeros",
        r_min=0.5,
        r_max=5.0,
        k_min=0.01,
        k_max=20.0,
        orders=(2,),
        n_zeros=5000,
    )

    k = np.linspace(1e-5, 20.0, 20001)

    amplitude = 100.0
    alpha = 0.5
    bias = 1.5

    omega_m = 0.3
    rho_crit = 0.2775
    rho_m = omega_m * rho_crit

    volume = 1e8
    delta_pi_gg = 200.0
    delta_pi_gm = 500.0
    delta_pi_cross = 150.0

    shot_noise = 10.0
    shape_noise = 0.02
    sigma_crit_squared = 1e6

    pk_mm = amplitude * np.exp(-alpha * k**2)
    pk_gg = bias**2 * pk_mm
    pk_gm = correlation * bias * pk_mm

    r_gm, cov_gm = delta_sigma_gm_covariance(
        hankel,
        k,
        pk_gg,
        pk_gm,
        pk_mm,
        omega_m=omega_m,
        rho_crit=rho_crit,
        delta_pi_gm_squared_window=delta_pi_gm,
        sigma_crit_squared_average=sigma_crit_squared,
        shape_noise=shape_noise,
        shot_noise=shot_noise,
        volume=volume,
        taper=False,
        gkgk_taper=False,
    )

    r_gg, cov_gg = delta_sigma_gg_covariance(
        hankel,
        k,
        pk_gg,
        rho_crit=rho_crit,
        delta_pi_gg=delta_pi_gg,
        shot_noise=shot_noise,
        volume=volume,
        taper=False,
    )

    r_cross, cov_cross = delta_sigma_gm_gg_cross_covariance(
        hankel,
        k,
        pk_gg,
        pk_gm,
        omega_m=omega_m,
        rho_crit=rho_crit,
        delta_pi_gm_gg=delta_pi_cross,
        shot_noise=shot_noise,
        volume=volume,
        taper=False,
    )

    np.testing.assert_allclose(r_gm, r_gg)
    np.testing.assert_allclose(r_gm, r_cross)

    integrand_gm = (
        (pk_gg + shot_noise) * (rho_m**2 * pk_mm * delta_pi_gm + shape_noise * sigma_crit_squared)
        + rho_m**2 * pk_gm**2 * delta_pi_gm
    ) / volume

    integrand_gg = 2.0 * rho_crit**2 * delta_pi_gg * (pk_gg + shot_noise) ** 2 / volume

    integrand_cross = (
        2.0 * rho_crit * rho_m * delta_pi_cross * pk_gm * (pk_gg + shot_noise) / volume
    )

    bessel = jv(2, np.outer(r_gm, k))

    for name, actual, integrand in (
        ("gm", cov_gm, integrand_gm),
        ("gg", cov_gg, integrand_gg),
        ("cross", cov_cross, integrand_cross),
    ):
        expected = np.empty_like(actual)

        for i in range(r_gm.size):
            expected[i] = simpson(
                bessel[i] * bessel * integrand * k / (2.0 * np.pi),
                x=k,
                axis=-1,
            )

        scale = np.max(np.abs(expected))
        residual = np.max(np.abs(actual - expected))

        print(f"\ncorrelation={correlation}, block={name}")
        print("Maximum absolute error:", residual)

        if scale > 0.0:
            print("Normalized absolute error:", residual / scale)

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-4,
            atol=1e-4 * scale,
        )

    joint = joint_delta_sigma_covariance(
        cov_gm,
        cov_gg,
        cov_cross,
    )

    np.testing.assert_allclose(joint, joint.T)

    eigenvalues = np.linalg.eigvalsh(joint)

    print("\nMinimum joint covariance eigenvalue:", eigenvalues[0])

    assert eigenvalues[0] >= -1e-10 * eigenvalues[-1]
