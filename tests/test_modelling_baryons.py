"""Tests for baryonic concentration modifications."""

import numpy as np
import pyccl as ccl
import pytest

from dsf.modelling.baryons import rescale_concentration


@pytest.fixture
def cosmo():
    """Return a fiducial CCL cosmology."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
    )


@pytest.fixture
def concentration():
    """Return a native CCL concentration model."""
    return ccl.halos.ConcentrationDuffy08(
        mass_def="200c",
    )


def test_neutral_rescaling(concentration):
    """Tests that neutral rescaling returns the original model."""
    assert rescale_concentration(concentration, 1.0) is concentration


@pytest.mark.parametrize("f_c", [0.5, 0.8, 1.0, 1.2, 2.0])
@pytest.mark.parametrize("a", [0.5, 0.7, 1.0])
def test_concentration_rescaling(cosmo, concentration, f_c, a):
    """Tests that concentration is rescaled without changing the original."""
    masses = np.geomspace(1e11, 1e15, 20)

    original = concentration(cosmo, masses, a)
    modified = rescale_concentration(concentration, f_c)

    np.testing.assert_allclose(
        modified(cosmo, masses, a),
        f_c * original,
        rtol=1e-12,
    )

    np.testing.assert_array_equal(
        concentration(cosmo, masses, a),
        original,
    )

    assert modified.mass_def == concentration.mass_def


@pytest.mark.parametrize(
    "name",
    ["Duffy08", "Bhattacharya13", "Diemer15"],
)
def test_alternative_concentration_models(cosmo, name):
    """Tests that rescaling supports alternative native CCL models."""
    _, concentration = ccl.halos.MassDef.from_specs(
        mass_def="200c",
        concentration=name,
    )

    modified = rescale_concentration(concentration, 1.2)
    masses = np.geomspace(1e12, 1e14, 10)

    np.testing.assert_allclose(
        modified(cosmo, masses, 0.8),
        1.2 * concentration(cosmo, masses, 0.8),
        rtol=1e-12,
    )


def test_scalar_mass(cosmo, concentration):
    """Tests that rescaling supports scalar halo masses."""
    modified = rescale_concentration(concentration, 1.2)

    assert modified(cosmo, 1e13, 0.8) == pytest.approx(1.2 * concentration(cosmo, 1e13, 0.8))


@pytest.mark.parametrize(
    "f_c",
    [0.0, -0.1, np.nan, np.inf, -np.inf, [0.8, 1.2]],
)
def test_invalid_rescaling(concentration, f_c):
    """Tests that invalid concentration rescaling factors are rejected."""
    with pytest.raises((ValueError, TypeError)):
        rescale_concentration(concentration, f_c)


def test_existing_concentration_rescaling(cosmo):
    """Tests that rescaling preserves existing concentration modifications."""
    concentration = ccl.halos.ConcentrationDuffy08(
        mass_def="200c",
        fc_bar=0.8,
    )

    modified = rescale_concentration(concentration, 1.2)

    masses = np.geomspace(1e11, 1e15, 20)

    np.testing.assert_allclose(
        modified(cosmo, masses, 0.8),
        1.2 * concentration(cosmo, masses, 0.8),
        rtol=1e-12,
    )
