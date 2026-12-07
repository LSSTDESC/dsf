"""Tests for exact analytical annular noise covariance."""

import numpy as np
import pytest

from dsf.covariance.ingredients.cov_blocks import (
    _annular_noise_covariance,
)


@pytest.mark.parametrize("amplitude", [0.0, 1.0, 10.0, 1.0e8])
def test_annular_noise_matches_exact_expression(amplitude):
    """Tests that annular noise matches the analytical expression."""
    edges = np.geomspace(1.0, 100.0, 20)

    expected = np.diag(
        amplitude / (np.pi * np.diff(edges**2))
    )

    actual = _annular_noise_covariance(edges, amplitude)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-14,
        atol=0.0,
    )


def test_annular_noise_is_diagonal():
    """Tests that nonoverlapping annuli have uncorrelated pure noise."""
    edges = np.geomspace(1.0, 100.0, 20)

    covariance = _annular_noise_covariance(edges, 10.0)

    np.testing.assert_array_equal(
        covariance,
        np.diag(np.diag(covariance)),
    )

    assert np.all(np.diag(covariance) > 0.0)


def test_annular_noise_is_positive_definite():
    """Tests that positive noise produces a positive definite covariance."""
    edges = np.geomspace(1.0, 100.0, 20)

    covariance = _annular_noise_covariance(edges, 10.0)

    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)


def test_annular_noise_is_stable_for_narrow_bins():
    """Tests that narrow annuli retain accurate noise normalization."""
    a = 100.0
    b = np.nextafter(a, np.inf)

    edges = np.array([a, b])

    covariance = _annular_noise_covariance(edges, 1.0)

    a_extended = np.longdouble(a)
    b_extended = np.longdouble(b)

    expected = 1.0 / (
        np.longdouble(np.pi)
        * (b_extended - a_extended)
        * (b_extended + a_extended)
    )

    np.testing.assert_allclose(
        covariance[0, 0],
        expected,
        rtol=1.0e-14,
        atol=0.0,
    )


def test_annular_noise_conserves_area_weighted_variance():
    """Tests that combining annuli recovers the full-annulus variance."""
    edges = np.geomspace(1.0, 100.0, 20)
    amplitude = 10.0

    covariance = _annular_noise_covariance(edges, amplitude)

    areas = np.pi * np.diff(edges**2)
    weights = areas / areas.sum()

    combined = weights @ covariance @ weights

    expected = _annular_noise_covariance(
        edges[[0, -1]],
        amplitude,
    )[0, 0]

    np.testing.assert_allclose(
        combined,
        expected,
        rtol=1.0e-14,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "edges",
    [
        [],
        [1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, np.nan],
        [1.0, np.inf],
    ],
)
def test_annular_noise_rejects_invalid_edges(edges):
    """Tests that invalid radial bin edges are rejected."""
    with pytest.raises(ValueError):
        _annular_noise_covariance(edges, 1.0)


@pytest.mark.parametrize(
    "amplitude",
    [-1.0, np.nan, np.inf, -np.inf],
)
def test_annular_noise_rejects_invalid_amplitude(amplitude):
    """Tests that invalid constant noise amplitudes are rejected."""
    with pytest.raises(ValueError):
        _annular_noise_covariance([1.0, 2.0], amplitude)
