"""Regression tests for numerical lensing edge cases."""

import numpy as np
import pyccl as ccl
import pytest


@pytest.fixture(scope="module")
def cosmo():
    """Return a fixed physical cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )


@pytest.mark.parametrize(
    "z_lens",
    [0.028056112224448895, 0.50501002004008011, 0.89779559118236463],
)
def test_coincident_scale_factor_lensing(cosmo, z_lens):
    """Tests that numerically coincident lens and source planes have zero efficiency."""
    from dsf.covariance.ingredients.sigma_crit import (
        sigma_crit_inverse_comoving,
    )

    z_source = np.nextafter(z_lens, np.inf)

    assert z_source > z_lens
    assert 1.0 / (1.0 + z_source) == 1.0 / (1.0 + z_lens)

    with np.errstate(divide="raise", invalid="raise"):
        result = sigma_crit_inverse_comoving(
            cosmo,
            z_lens,
            np.array([z_source, z_lens + 0.5]),
        )

    assert result[0] == 0.0
    assert np.isfinite(result[1])
    assert result[1] > 0.0


@pytest.mark.parametrize("omega_k", [-0.05, 0.0, 0.05])
def test_nearly_coincident_lensing_distances(omega_k):
    """Tests that nearly coincident lensing distances remain numerically stable."""
    from dsf.covariance.ingredients.sigma_crit import (
        sigma_crit_inverse_comoving,
    )

    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=omega_k,
        h=0.7,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
    )

    z_lens = 0.5
    a_lens = 1.0 / (1.0 + z_lens)

    a_source = a_lens - np.spacing(a_lens) * np.arange(1, 65)
    z_source = 1.0 / a_source - 1.0
    z_source = np.concatenate((z_source, [1.0]))

    with np.errstate(divide="raise", invalid="raise"):
        result = sigma_crit_inverse_comoving(
            cosmo,
            z_lens,
            z_source,
        )

    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
    assert result[-1] > 0.0
    assert np.max(result[:-1]) < 1e-10 * result[-1]

    expected = (
        1.0e12
        * cosmo["h"]
        / (
            a_lens**2
            * ccl.sigma_critical(
                cosmo,
                a_lens=a_lens,
                a_source=0.5,
            )
        )
    )

    assert result[-1] == pytest.approx(expected, rel=1e-12)
