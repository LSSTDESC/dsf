"""Tests for the projected galaxy-intrinsic correlation."""

import numpy as np
import pyccl as ccl
import pytest
from scipy.integrate import simpson
from scipy.special import jv

from dsf import Projection


@pytest.fixture(scope="module")
def cosmo():
    """Return the reference cosmology."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )


class GaussianSpectrum:
    """Gaussian power spectrum for projection regression tests."""

    def __init__(self, amplitude=1.0):
        """Initialize the spectrum amplitude."""
        self.amplitude = amplitude

    def __call__(self, k, a):
        """Return the Gaussian power spectrum."""
        return self.amplitude * a**2 * np.exp(-(np.asarray(k) ** 2))


@pytest.mark.parametrize("h_ref", [0.6, 0.7, 0.8])
def test_intrinsic_projection_direct_integration(cosmo, h_ref):
    """Tests that the IA projection agrees with direct Bessel integration."""
    k = np.geomspace(1e-5, 1e3, 10000)
    r = np.geomspace(0.5, 10.0, 20)
    a = 0.7

    spectrum = GaussianSpectrum(amplitude=-1.0)
    projection = Projection(pk2d=spectrum, k=k)

    actual = projection.projected_galaxy_intrinsic(
        cosmo,
        r,
        a,
        h_ref=h_ref,
    )

    k_native = np.geomspace(1e-6, 100.0, 30000)
    r_native = r / h_ref

    integrand = (
        k_native[None, :]
        * spectrum(k_native, a)[None, :]
        * jv(2, r_native[:, None] * k_native[None, :])
        / (2.0 * np.pi)
    )

    expected = h_ref * simpson(
        integrand,
        x=k_native,
        axis=1,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=5e-3,
        atol=1e-8,
    )


@pytest.mark.parametrize("amplitude", [-2.0, -1.0, 0.0, 0.5, 2.0])
def test_intrinsic_projection_amplitude_scaling(cosmo, amplitude):
    """Tests that the IA projection preserves signed amplitude scaling."""
    k = np.geomspace(1e-5, 1e3, 10000)
    r = np.geomspace(0.5, 10.0, 20)

    reference = Projection(
        pk2d=GaussianSpectrum(),
        k=k,
    ).projected_galaxy_intrinsic(cosmo, r, 0.7)

    actual = Projection(
        pk2d=GaussianSpectrum(amplitude=amplitude),
        k=k,
    ).projected_galaxy_intrinsic(cosmo, r, 0.7)

    np.testing.assert_allclose(
        actual,
        amplitude * reference,
        rtol=1e-10,
        atol=1e-12,
    )


def test_intrinsic_projection_reference_units(cosmo):
    """Tests that the IA projection preserves fixed reference units."""
    k = np.geomspace(1e-5, 1e3, 10000)
    r_native = np.geomspace(0.5, 10.0, 20)

    projection = Projection(
        pk2d=GaussianSpectrum(),
        k=k,
    )

    first = projection.projected_galaxy_intrinsic(
        cosmo,
        r_native * 0.6,
        0.7,
        h_ref=0.6,
    )

    second = projection.projected_galaxy_intrinsic(
        cosmo,
        r_native * 0.8,
        0.7,
        h_ref=0.8,
    )

    np.testing.assert_allclose(
        first / 0.6,
        second / 0.8,
        rtol=5e-3,
        atol=1e-8,
    )


def test_intrinsic_projection_zero_amplitude(cosmo):
    """Tests that zero IA power produces zero projected correlation."""
    projection = Projection(
        pk2d=GaussianSpectrum(amplitude=0.0),
    )

    r = np.geomspace(0.5, 10.0, 20)
    actual = projection.projected_galaxy_intrinsic(cosmo, r, 0.7)

    np.testing.assert_array_equal(actual, np.zeros_like(r))


@pytest.mark.parametrize(
    "r",
    [
        np.array([0.0, 1.0]),
        np.array([-1.0, 1.0]),
        np.array([np.nan, 1.0]),
    ],
)
def test_intrinsic_projection_rejects_invalid_radii(cosmo, r):
    """Tests that invalid IA projection radii are rejected."""
    projection = Projection(pk2d=GaussianSpectrum())

    with pytest.raises(ValueError):
        projection.projected_galaxy_intrinsic(cosmo, r, 0.7)
