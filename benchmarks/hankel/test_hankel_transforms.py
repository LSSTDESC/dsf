"""Benchmarking tests for the Hankel transform module."""

import numpy as np
import pyccl as ccl
from scipy.special import jv

from dsf.hankel.transform import HankelTransform
from dsf.utils.integrators import trapezoid_integral


def _direct_projected_correlation(ell, c_ell, theta):
    """Integrate the order-two projected correlation on the supplied Fourier grid."""
    bessel_kernel = jv(2, ell[:, None] * theta[None, :])
    return trapezoid_integral(
        (ell * c_ell)[:, None] * bessel_kernel,
        ell,
        axis=0,
    ) / (2 * np.pi)


def _direct_projected_covariance(ell, c_ell, r):
    """Integrate the product of two order-two Bessel kernels."""
    bessel_kernel = jv(2, ell[:, None] * r[None, :])
    covariance = np.empty((r.size, r.size))
    for i in range(r.size):
        covariance[i] = trapezoid_integral(
            (ell * c_ell**2 * bessel_kernel[:, i])[:, None] * bessel_kernel,
            ell,
            axis=0,
        ) / (2 * np.pi)
    return covariance


def test_hankel_spherical_fftlog_matches_ccl():
    """Tests that fftlog hankel_spherical agrees with the CCL transform."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    k_arr = np.geomspace(1.0e-5, 1.0e5, 1000)
    r_arr = np.geomspace(0.1, 100, 100)
    z = 0.3

    ht_fft = HankelTransform(backend="fftlog")
    _, xi_dsf = ht_fft.spherical_correlation_interpolated(
        r_arr,
        k_pk=k_arr,
        pk=cosmo.nonlin_matter_power(k_arr, 1 / (1 + z)),
        use_offset=False,
    )
    xi_ccl = ccl.correlation_3d(cosmo, r=r_arr, a=1 / (1 + z), p_of_k_a=cosmo.get_nonlin_power())

    assert np.allclose(xi_dsf, xi_ccl, rtol=0.005, atol=0)


def test_hankel_spherical_levin_matches_ccl():
    """Tests that the pylevin spherical correlation agrees with the CCL transform."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    k_arr = np.geomspace(1.0e-5, 1.0e5, 1000)
    r_arr = np.geomspace(0.1, 100, 100)
    a = 1 / (1 + 0.3)

    ht_levin = HankelTransform(backend="levin")
    _, xi_dsf = ht_levin.spherical_correlation_interpolated(
        r_arr,
        k_pk=k_arr,
        pk=cosmo.nonlin_matter_power(k_arr, a),
    )
    xi_ccl = ccl.correlation_3d(cosmo, r=r_arr, a=a, p_of_k_a=cosmo.get_nonlin_power())

    np.testing.assert_allclose(xi_dsf, xi_ccl, rtol=0.005, atol=0)


def test_hankel_projected_fftlog_matches_direct_integration():
    """Tests that fftlog hankel_projected agrees with direct Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    theta_arr = np.radians(np.geomspace(0.1, 100, 100))
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)

    direct_integ_result = _direct_projected_correlation(ell_arr, c_ell_arr, theta_arr)

    ht_fft = HankelTransform(backend="fftlog")
    _, dsf_result = ht_fft.projected_correlation_interpolated(
        theta_arr,
        radial_input=ell_arr,
        spectrum=c_ell_arr,
        order=2,
        use_offset=False,
    )

    assert np.allclose(dsf_result, direct_integ_result, rtol=0.005, atol=0)


def test_hankel_projected_levin_matches_direct_integration():
    """Tests that the pylevin projected correlation agrees with direct Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    theta_arr = np.radians(np.geomspace(0.1, 100, 100))
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)
    direct_integ_result = _direct_projected_correlation(ell_arr, c_ell_arr, theta_arr)

    # Levin's native output grid has one radius per input multipole.
    ell_levin = np.geomspace(ell_arr[0], ell_arr[-1], 1000)
    ht_levin = HankelTransform(backend="levin")
    _, dsf_result = ht_levin.projected_correlation_interpolated(
        theta_arr,
        radial_input=ell_levin,
        spectrum=cosmo.nonlin_power(ell_levin, 1),
        order=2,
    )

    np.testing.assert_allclose(dsf_result, direct_integ_result, rtol=0.005, atol=0)


def test_hankel_projected_covariance_levin_matches_direct_integration():
    """Tests that the pylevin covariance agrees with direct 2D Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)
    theta_min, theta_max = np.radians([3, 100])

    # The pointwise matrix grows quadratically with the input grid size.
    ell_levin = np.geomspace(8e-2, 1e3, 100)
    c_ell_levin = cosmo.nonlin_power(ell_levin, 1)
    ht_levin = HankelTransform(backend="levin")
    r, dsf_result = ht_levin.projected_covariance(
        k_pk=ell_levin,
        pk1=c_ell_levin,
        pk2=c_ell_levin,
        order=2,
    )

    # Compare at native radii in the same angular range as the matrix benchmarks.
    indices = np.flatnonzero((r >= theta_min) & (r <= theta_max))
    assert indices.size > 1
    direct_integ_result = _direct_projected_covariance(ell_arr, c_ell_arr, r[indices])

    np.testing.assert_allclose(
        dsf_result[np.ix_(indices, indices)], direct_integ_result, rtol=0.005, atol=0
    )


def test_hankel_projected_matrix_zeros_matches_direct_integration():
    """Tests that matrix_zeros hankel_projected agrees with direct Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    theta_arr = np.radians(np.geomspace(3, 100, 100))
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)

    direct_integ_result = _direct_projected_correlation(ell_arr, c_ell_arr, theta_arr)

    ht_matz = HankelTransform(
        backend="matrix_zeros",
        r_min=np.min(theta_arr),
        r_max=np.max(theta_arr),
        k_min=8.0e-2,
        k_max=1.0e3,
        max_iterations=300,
        n_zeros=25000,
        n_zeros_step=5000,
        prune_r=0,
        verbose=True,
        orders=[2],
    )

    _, dsf_result = ht_matz.projected_correlation_interpolated(
        theta_arr,
        radial_input=ell_arr,
        spectrum=c_ell_arr,
        order=2,
        use_offset=False,
    )

    assert np.allclose(dsf_result, direct_integ_result, rtol=0.005, atol=0)


def test_hankel_projected_covariance_matrix_zeros_matches_direct_integration():
    """Tests that matrix_zeros covariance agrees with direct 2D Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    theta_arr = np.radians(np.geomspace(3, 100, 100))
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)

    ht_matz = HankelTransform(
        backend="matrix_zeros",
        r_min=np.min(theta_arr),
        r_max=np.max(theta_arr),
        k_min=8.0e-2,
        k_max=1.0e3,
        max_iterations=300,
        n_zeros=25000,
        n_zeros_step=5000,
        prune_r=0,
        verbose=True,
        orders=[2],
    )

    r, dsf_result = ht_matz.projected_covariance(
        k_pk=ell_arr,
        pk1=c_ell_arr,
        pk2=c_ell_arr,
        order=2,
    )

    # Sample the native grid to avoid interpolation and keep the reference small.
    indices = np.unique(np.geomspace(1, r.size, 30).astype(int) - 1)
    direct_integ_result = _direct_projected_covariance(ell_arr, c_ell_arr, r[indices])

    assert np.allclose(
        dsf_result[np.ix_(indices, indices)], direct_integ_result, rtol=0.005, atol=0
    )


def test_hankel_projected_matrix_direct_matches_direct_integration():
    """Tests that matrix_direct hankel_projected agrees with direct Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    theta_arr = np.radians(np.geomspace(3, 100, 100))
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)

    direct_integ_result = _direct_projected_correlation(ell_arr, c_ell_arr, theta_arr)

    ht_matd = HankelTransform(
        backend="matrix_direct",
        r_min=np.min(theta_arr),
        r_max=np.max(theta_arr),
        k_min=8.0e-2,
        k_max=1.0e3,
        n_k=5000,
        n_r=2000,
        orders=[2],
    )

    _, dsf_result = ht_matd.projected_correlation_interpolated(
        theta_arr,
        radial_input=ell_arr,
        spectrum=c_ell_arr,
        order=2,
        use_offset=False,
    )

    assert np.allclose(dsf_result, direct_integ_result, rtol=0.005, atol=0)


def test_hankel_projected_covariance_matrix_direct_matches_direct_integration():
    """Tests that matrix_direct covariance agrees with direct 2D Bessel integration."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    ell_arr = np.geomspace(1e-6, 1e6, 30000)
    theta_arr = np.radians(np.geomspace(3, 100, 100))
    c_ell_arr = cosmo.nonlin_power(ell_arr, 1)

    ht_matd = HankelTransform(
        backend="matrix_direct",
        r_min=np.min(theta_arr),
        r_max=np.max(theta_arr),
        k_min=8.0e-2,
        k_max=1.0e3,
        n_k=5000,
        n_r=2000,
        orders=[2],
    )

    r, dsf_result = ht_matd.projected_covariance(
        k_pk=ell_arr,
        pk1=c_ell_arr,
        pk2=c_ell_arr,
        order=2,
    )

    # Sample the native grid to avoid interpolation and keep the reference small.
    indices = np.unique(np.geomspace(1, r.size, 30).astype(int) - 1)
    direct_integ_result = _direct_projected_covariance(ell_arr, c_ell_arr, r[indices])

    assert np.allclose(
        dsf_result[np.ix_(indices, indices)], direct_integ_result, rtol=0.005, atol=0
    )


def test_hankel_projected_covariance_agrees_between_zeros_and_direct():
    """Tests that the projected covariance from matrix_zeros and matrix_direct backends agree."""
    cosmo = ccl.cosmology.CosmologyVanillaLCDM()

    theta_arr = np.radians(np.geomspace(3, 100, 100))
    r_out = np.geomspace(np.radians(5), np.radians(90), 30)
    a = 0.5

    ht_matz = HankelTransform(
        backend="matrix_zeros",
        r_min=np.min(theta_arr),
        r_max=np.max(theta_arr),
        k_min=8.0e-2,
        k_max=1.0e3,
        max_iterations=300,
        n_zeros=25000,
        n_zeros_step=5000,
        prune_r=0,
        verbose=True,
        orders=[2],
    )

    ell_z = ht_matz.backend.k[2]
    r_gkgk_z, cov_gkgk_z = ht_matz.projected_covariance(
        k_pk=ell_z,
        pk1=cosmo.nonlin_power(ell_z, a),
        pk2=cosmo.nonlin_power(ell_z, a),
        order=2,
    )
    r_matz, cov_matz = ht_matz.bin_radial_matrix(r_gkgk_z, cov_gkgk_z, r_out * cosmo["h"])

    ht_matd = HankelTransform(
        backend="matrix_direct",
        r_min=np.min(theta_arr),
        r_max=np.max(theta_arr),
        k_min=5.0e-2,
        k_max=1.0e3,
        n_k=5000,
        n_r=2000,
        orders=[2],
    )

    ell_d = ht_matd.backend.k[2]
    r_gkgk_d, cov_gkgk_d = ht_matd.projected_covariance(
        k_pk=ell_d,
        pk1=cosmo.nonlin_power(ell_d, a),
        pk2=cosmo.nonlin_power(ell_d, a),
        order=2,
    )
    r_matd, cov_matd = ht_matd.bin_radial_matrix(r_gkgk_d, cov_gkgk_d, r_out * cosmo["h"])

    assert np.allclose(cov_matz, cov_matd, rtol=0.05, atol=0)
    assert np.all(r_matz == r_matd)
