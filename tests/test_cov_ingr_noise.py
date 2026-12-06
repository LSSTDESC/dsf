"""Unit tests for ``dsf.covariance.ingredients.noise``."""

import numpy as np
import pytest

from dsf.covariance.ingredients.noise import (
    angular_shape_noise,
    pair_weighted_shape_noise,
    projected_shape_noise,
    shot_noise,
)
from dsf.utils.converters import arcmin2_per_steradian


def test_shot_noise_returns_inverse_number_density():
    """Tests that shot noise is the inverse lens number density."""
    n_gal = 2.5e-4

    result = shot_noise(n_gal)

    np.testing.assert_allclose(result, 1.0 / n_gal)


@pytest.mark.parametrize("n_gal", [0.0, -1.0, -1.0e-4])
def test_shot_noise_requires_positive_number_density(n_gal):
    """Tests that shot noise rejects non-positive lens number densities."""
    with pytest.raises(ValueError, match="n_gal must be positive"):
        shot_noise(n_gal)


def test_angular_shape_noise_uses_steradian_density():
    """Tests that angular shape noise converts source density to steradians."""
    sigma_e = 0.26
    n_eff_arcmin2 = 10.0

    n_eff_sr = n_eff_arcmin2 * arcmin2_per_steradian()
    expected = sigma_e**2 / n_eff_sr

    result = angular_shape_noise(sigma_e, n_eff_arcmin2)

    np.testing.assert_allclose(result, expected)


def test_angular_shape_noise_decreases_for_denser_source_sample():
    """Tests that angular shape noise decreases for denser source samples."""
    sigma_e = 0.26

    sparse = angular_shape_noise(sigma_e, n_eff_arcmin2=5.0)
    dense = angular_shape_noise(sigma_e, n_eff_arcmin2=20.0)

    assert dense < sparse


def test_angular_shape_noise_scales_as_sigma_e_squared():
    """Tests that angular shape noise scales quadratically with sigma_e."""
    n_eff_arcmin2 = 10.0

    noise_low = angular_shape_noise(sigma_e=0.2, n_eff_arcmin2=n_eff_arcmin2)
    noise_high = angular_shape_noise(sigma_e=0.4, n_eff_arcmin2=n_eff_arcmin2)

    np.testing.assert_allclose(noise_high / noise_low, 4.0)


@pytest.mark.parametrize(
    ("sigma_e", "n_eff_arcmin2", "message"),
    [
        (0.0, 10.0, "sigma_e must be positive"),
        (-0.1, 10.0, "sigma_e must be positive"),
        (0.26, 0.0, "n_eff_arcmin2 must be positive"),
        (0.26, -5.0, "n_eff_arcmin2 must be positive"),
    ],
)
def test_angular_shape_noise_requires_positive_inputs(
    sigma_e,
    n_eff_arcmin2,
    message,
):
    """Tests that angular shape noise rejects non-positive inputs."""
    with pytest.raises(ValueError, match=message):
        angular_shape_noise(sigma_e, n_eff_arcmin2)


def test_projected_shape_noise_uses_projected_source_density():
    """Tests that projected shape noise uses transverse projected density."""
    sigma_e = 0.26
    n_eff_arcmin2 = 10.0
    dm_eff = 1500.0

    n_eff_sr = n_eff_arcmin2 * arcmin2_per_steradian()
    n_eff_projected = n_eff_sr / dm_eff**2
    expected = sigma_e**2 / n_eff_projected

    result = projected_shape_noise(sigma_e, n_eff_arcmin2, dm_eff)

    np.testing.assert_allclose(result, expected)


def test_projected_shape_noise_matches_angular_noise_times_dm_squared():
    """Tests that projected shape noise equals angular noise times dm_eff squared."""
    sigma_e = 0.26
    n_eff_arcmin2 = 10.0
    dm_eff = 1500.0

    angular = angular_shape_noise(sigma_e, n_eff_arcmin2)
    projected = projected_shape_noise(sigma_e, n_eff_arcmin2, dm_eff)

    np.testing.assert_allclose(projected, angular * dm_eff**2)


def test_projected_shape_noise_scales_as_dm_squared():
    """Tests that projected shape noise scales quadratically with dm_eff."""
    sigma_e = 0.26
    n_eff_arcmin2 = 10.0

    noise_low = projected_shape_noise(sigma_e, n_eff_arcmin2, dm_eff=1000.0)
    noise_high = projected_shape_noise(sigma_e, n_eff_arcmin2, dm_eff=2000.0)

    np.testing.assert_allclose(noise_high / noise_low, 4.0)


def test_projected_shape_noise_decreases_for_denser_source_sample():
    """Tests that projected shape noise decreases for denser source samples."""
    sigma_e = 0.26
    dm_eff = 1500.0

    sparse = projected_shape_noise(sigma_e, n_eff_arcmin2=5.0, dm_eff=dm_eff)
    dense = projected_shape_noise(sigma_e, n_eff_arcmin2=20.0, dm_eff=dm_eff)

    assert dense < sparse


@pytest.mark.parametrize(
    ("sigma_e", "n_eff_arcmin2", "dm_eff", "message"),
    [
        (0.0, 10.0, 1500.0, "sigma_e must be positive"),
        (-0.1, 10.0, 1500.0, "sigma_e must be positive"),
        (0.26, 0.0, 1500.0, "n_eff_arcmin2 must be positive"),
        (0.26, -5.0, 1500.0, "n_eff_arcmin2 must be positive"),
        (0.26, 10.0, 0.0, "dm_eff must be positive"),
        (0.26, 10.0, -100.0, "dm_eff must be positive"),
    ],
)
def test_projected_shape_noise_requires_positive_inputs(
    sigma_e,
    n_eff_arcmin2,
    dm_eff,
    message,
):
    """Tests that projected shape noise rejects non-positive inputs."""
    with pytest.raises(ValueError, match=message):
        projected_shape_noise(sigma_e, n_eff_arcmin2, dm_eff)


def test_pair_weighted_shape_noise_constant_limit():
    """Tests that constant geometry and lensing moments recover projected shape noise."""
    z = np.linspace(0.2, 0.8, 101)
    nz = np.ones_like(z)
    h_ref = 0.7
    dm = 1500.0
    sigma_crit_squared = 1e6

    actual = pair_weighted_shape_noise(
        0.26,
        10.0,
        z,
        nz,
        np.full_like(z, (h_ref / dm) ** 2),
        np.full_like(z, 1.0 / sigma_crit_squared),
        h_ref=h_ref,
    )

    expected = projected_shape_noise(0.26, 10.0, dm) * sigma_crit_squared

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_pair_weighted_shape_noise_redshift_dependence():
    """Tests that shape noise uses the joint redshift-dependent pair weight."""
    z = np.linspace(0.2, 0.8, 101)
    nz = z**2
    geometry = 1e-6 / z**2
    squared = 1e-6 * z

    actual = pair_weighted_shape_noise(
        0.26,
        10.0,
        z,
        nz,
        geometry,
        squared,
        h_ref=0.7,
    )

    weight = np.trapezoid(nz * geometry * squared, z) / np.trapezoid(nz, z)
    density = 10.0 * (60.0 * 180.0 / np.pi) ** 2
    expected = 0.26**2 * 0.7**2 / (density * weight)

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_pair_weighted_shape_noise_distribution_normalization():
    """Tests that lens distribution normalization does not affect shape noise."""
    z = np.linspace(0.2, 0.8, 101)
    nz = z**2
    geometry = 1e-6 / z**2
    squared = 1e-6 * z

    reference = pair_weighted_shape_noise(
        0.26,
        10.0,
        z,
        nz,
        geometry,
        squared,
        h_ref=0.7,
    )

    actual = pair_weighted_shape_noise(
        0.26,
        10.0,
        z,
        100.0 * nz,
        geometry,
        squared,
        h_ref=0.7,
    )

    np.testing.assert_allclose(actual, reference, rtol=1e-12)


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_pair_weighted_shape_noise_reference_h(h_ref):
    """Tests that the combined projected noise amplitude is reference-h invariant."""
    z = np.linspace(0.2, 0.8, 101)
    nz = z**2
    geometry = 1e-6 / z**2
    squared = 1e-6 * z

    reference = pair_weighted_shape_noise(
        0.26,
        10.0,
        z,
        nz,
        geometry,
        squared,
        h_ref=1.0,
    )

    actual = pair_weighted_shape_noise(
        0.26,
        10.0,
        z,
        nz,
        geometry,
        squared * h_ref**2,
        h_ref=h_ref,
    )

    np.testing.assert_allclose(actual, reference, rtol=1e-12)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("sigma_e", 0.0),
        ("sigma_e", np.nan),
        ("n_eff_arcmin2", -1.0),
        ("n_eff_arcmin2", np.inf),
        ("h_ref", 0.0),
        ("h_ref", np.nan),
        ("geometry", np.array([1.0])),
        ("geometry", np.array([1.0, -1.0, 1.0])),
        ("geometry", np.array([1.0, np.nan, 1.0])),
        ("mean_squared_inverse", np.array([1.0])),
        ("mean_squared_inverse", np.array([1.0, -1.0, 1.0])),
        ("mean_squared_inverse", np.array([1.0, np.inf, 1.0])),
        ("mean_squared_inverse", np.zeros(3)),
    ],
)
def test_pair_weighted_shape_noise_invalid_inputs(name, value):
    """Tests that invalid noise parameters and pair weights are rejected."""
    inputs = {
        "sigma_e": 0.26,
        "n_eff_arcmin2": 10.0,
        "z_lens": np.array([0.2, 0.5, 0.8]),
        "nz_lens": np.ones(3),
        "geometry": np.full(3, 1e-6),
        "mean_squared_inverse": np.full(3, 1e-6),
        "h_ref": 0.7,
    }

    inputs[name] = value

    with pytest.raises(ValueError):
        pair_weighted_shape_noise(**inputs)
