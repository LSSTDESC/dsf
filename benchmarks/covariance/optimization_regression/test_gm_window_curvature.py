"""Regression benchmarks for the GM window in curved cosmologies."""

import numpy as np
import pyccl as ccl
import pytest

from dsf.covariance.ingredients.geometry import gm_lensing_window
from dsf.modelling import make_ccl_cosmology


@pytest.mark.parametrize("omega_k", [-0.1, -0.01, 0.0, 0.01, 0.1])
def test_gm_lensing_window_matches_direct_curved_geometry(omega_k):
    """Tests that the GM window agrees with direct CCL calculations."""
    cosmo = make_ccl_cosmology(Omega_k=omega_k)
    h = cosmo["h"]

    z_lens = np.linspace(0.2, 0.8, 15)
    z_source = np.linspace(0.0, 2.0, 30)

    nz_lens = np.exp(-0.5 * ((z_lens - 0.5) / 0.1)**2)
    nz_source = np.exp(-0.5 * ((z_source - 1.2) / 0.3)**2)

    nz_lens /= np.trapezoid(nz_lens, z_lens)
    nz_source /= np.trapezoid(nz_source, z_source)

    a_lens = 1.0 / (1.0 + z_lens)
    a_source = 1.0 / (1.0 + z_source)

    chi_lens = ccl.comoving_radial_distance(cosmo, a_lens) * h
    chi_source = ccl.comoving_radial_distance(cosmo, a_source) * h

    fiducial_inverse = np.zeros((z_lens.size, z_source.size))

    for i, al in enumerate(a_lens):
        behind = a_source < al

        fiducial_inverse[i, behind] = (
            1e12 * h
            / (
                al**2
                * ccl.sigma_critical(
                    cosmo,
                    a_lens=al,
                    a_source=a_source[behind],
                )
            )
        )

    normalization = np.sqrt(
        np.trapezoid(
            np.trapezoid(
                fiducial_inverse**2 * nz_source[None, :],
                z_source,
                axis=1,
            ) * nz_lens,
            z_lens,
        )
    )

    pi = np.linspace(
        -1.1 * chi_lens[-1],
        1.1 * (chi_source[-1] - chi_lens[0]),
        101,
    )

    pi_out, actual = gm_lensing_window(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
        pi=pi,
    )

    expected = np.zeros_like(pi)

    for i, displacement in enumerate(pi):
        displaced_chi = chi_lens + displacement
        source_average = np.zeros_like(z_lens)

        valid = (
            (displaced_chi > 0.0)
            & (displaced_chi < chi_source[-1])
        )

        for j in np.flatnonzero(valid):
            al = ccl.scale_factor_of_chi(
                cosmo, displaced_chi[j] / h
            )

            behind = a_source < al
            inverse = np.zeros_like(z_source)

            inverse[behind] = (
                1e12 * h
                / (
                    al**2
                    * ccl.sigma_critical(
                        cosmo,
                        a_lens=al,
                        a_source=a_source[behind],
                    )
                )
            )

            source_average[j] = np.trapezoid(
                inverse * nz_source, z_source
            )

        expected[i] = (
            np.trapezoid(source_average * nz_lens, z_lens)
            / normalization
        )

    np.testing.assert_array_equal(pi_out, pi)

    assert np.all(np.isfinite(actual))
    assert np.all(actual >= 0.0)
    assert actual[0] == 0.0
    assert actual[-1] == 0.0

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-7,
    )
