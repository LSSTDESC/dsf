"""Tests for the theoretical lens magnification shear."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
import pytest

from dsf.modelling.mag_bias import magnification_shear


@pytest.fixture(scope="module")
def magnification_inputs():
    """Provides theoretical lens and source populations."""
    cosmo = ccl.CosmologyVanillaLCDM()
    cosmo.compute_nonlin_power()

    zl = np.linspace(0.292, 0.308, 512)
    zs = np.linspace(0.01, 2.5, 501)

    return {
        "cosmo": cosmo,
        "theta": np.geomspace(0.05, 2.0, 30),
        "z_lens": zl,
        "nz_lens": np.exp(-0.5 * ((zl - 0.3) / 0.001) ** 2),
        "z_source": zs,
        "nz_source": zs**2 * np.exp(-3.0 * zs),
    }


@pytest.fixture(scope="module")
def reference_shear(magnification_inputs):
    """Provides the reference magnification shear."""
    return magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
    )


def test_magnification_shear_finite(reference_shear):
    """Tests that magnification shear is finite and nonzero."""
    assert reference_shear.shape == (30,)
    assert np.all(np.isfinite(reference_shear))
    assert np.all(reference_shear > 0.0)


@pytest.mark.parametrize(
    "alpha",
    [
        1.0,
        ([0.0, 2.0], [1.0, 1.0]),
    ],
)
def test_magnification_shear_neutral(magnification_inputs, alpha):
    """Tests that neutral magnification produces exactly zero shear."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=alpha,
        A_IA=1.0,
    )

    np.testing.assert_array_equal(
        result,
        np.zeros_like(magnification_inputs["theta"]),
    )


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.25, 2.0, 3.0])
def test_magnification_shear_linear_amplitude(
    magnification_inputs,
    reference_shear,
    alpha,
):
    """Tests that magnification shear scales linearly with alpha minus one."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=alpha,
    )

    expected = 2.0 * (alpha - 1.0) * reference_shear

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-14,
    )


def test_magnification_shear_constant_tuple(
    magnification_inputs,
    reference_shear,
):
    """Tests that constant tabulated slopes recover scalar slopes."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=([0.0, 2.0], [1.5, 1.5]),
    )

    np.testing.assert_allclose(
        result,
        reference_shear,
        rtol=1e-10,
        atol=1e-14,
    )


def test_magnification_shear_evolving_slope(
    magnification_inputs,
    reference_shear,
):
    """Tests that magnification shear responds to evolving slopes."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=([0.0, 2.0], [1.0, 3.0]),
    )

    assert np.all(np.isfinite(result))
    assert np.all(result > 0.0)
    assert np.all(result < reference_shear)

    np.testing.assert_allclose(
        result,
        0.6 * reference_shear,
        rtol=1e-3,
        atol=1e-14,
    )


def test_magnification_shear_foreground_sources(
    magnification_inputs,
):
    """Tests that foreground sources retain magnification shear."""
    zs = np.linspace(0.092, 0.108, 512)
    ns = np.exp(-0.5 * ((zs - 0.1) / 0.001) ** 2)

    result = magnification_shear(
        **{
            **magnification_inputs,
            "z_source": zs,
            "nz_source": ns,
        },
        alpha_lens=1.5,
    )

    assert np.all(np.isfinite(result))
    assert np.all(result > 0.0)


def test_magnification_shear_distribution_normalization(
    magnification_inputs,
    reference_shear,
):
    """Tests that shear is invariant under distribution normalization."""
    result = magnification_shear(
        **{
            **magnification_inputs,
            "nz_lens": 3.0 * magnification_inputs["nz_lens"],
            "nz_source": 7.0 * magnification_inputs["nz_source"],
        },
        alpha_lens=1.5,
    )

    np.testing.assert_allclose(
        result,
        reference_shear,
        rtol=1e-8,
        atol=1e-14,
    )


@pytest.fixture(scope="module")
def reference_shear_with_ia(magnification_inputs):
    """Provides magnification shear including intrinsic alignments."""
    return magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
        A_IA=1.0,
    )


def test_magnification_ia_nonzero(
    reference_shear,
    reference_shear_with_ia,
):
    """Tests that positive IA amplitudes reduce magnification shear."""
    intrinsic = reference_shear_with_ia - reference_shear

    assert np.all(np.isfinite(intrinsic))
    assert np.all(intrinsic < 0.0)


@pytest.mark.parametrize("amplitude", [-2.0, -1.0, 0.0, 2.0])
def test_magnification_ia_linear_amplitude(
    magnification_inputs,
    reference_shear,
    reference_shear_with_ia,
    amplitude,
):
    """Tests that the magnification IA contribution scales linearly."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
        A_IA=amplitude,
    )

    intrinsic = reference_shear_with_ia - reference_shear

    expected = reference_shear + amplitude * intrinsic

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-4,
        atol=1e-14,
    )


def test_magnification_ia_constant_tuple(
    magnification_inputs,
    reference_shear_with_ia,
):
    """Tests that constant tabulated IA amplitudes recover scalar amplitudes."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
        A_IA=([0.0, 2.5], [1.0, 1.0]),
    )

    np.testing.assert_allclose(
        result,
        reference_shear_with_ia,
        rtol=1e-10,
        atol=1e-14,
    )


def test_magnification_ia_evolving_amplitude(
    magnification_inputs,
    reference_shear_with_ia,
):
    """Tests that magnification IA responds to redshift evolution."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
        A_IA=([0.0, 2.5], [1.0, 3.0]),
    )

    assert np.all(np.isfinite(result))
    assert np.all(result < reference_shear_with_ia)


def test_magnification_ia_neutral_normalization(
    magnification_inputs,
    reference_shear,
):
    """Tests that zero NLA normalization removes magnification IA."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
        A_IA=2.0,
        C1rhocrit=0.0,
    )

    np.testing.assert_array_equal(result, reference_shear)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("theta", [0.0, 1.0]),
        ("theta", [-1.0, 1.0]),
        ("theta", [np.nan]),
        ("z_lens", [-0.1, 0.5]),
        ("z_lens", [0.5, 0.1]),
        ("z_source", [0.5, 0.5]),
        ("nz_lens", [1.0, 2.0]),
        ("nz_source", [-1.0, 2.0]),
        ("nz_source", np.zeros(501)),
        ("nz_lens", np.zeros(512)),
        ("alpha_lens", np.nan),
        ("alpha_lens", ([0.0, 1.0], [1.0])),
        ("A_IA", np.inf),
        ("A_IA", ([0.0, 1.0], [np.nan, 1.0])),
        ("C1rhocrit", np.nan),
        ("ell", [0.0, 1.0]),
        ("ell", [10.0, 2.0]),
        ("ell", [10.0]),
        ("n_samples", 1),
        ("n_samples", 2.5),
    ],
)
def test_magnification_shear_invalid_inputs(
    magnification_inputs,
    parameter,
    value,
):
    """Tests that invalid magnification inputs are rejected."""
    inputs = {
        **magnification_inputs,
        "alpha_lens": 1.5,
        parameter: value,
    }

    with pytest.raises(ValueError):
        magnification_shear(**inputs)


def test_magnification_shear_projection_accuracy():
    """Tests that magnification shear agrees with independent quadrature."""
    cosmo = ccl.CosmologyVanillaLCDM()
    cosmo.compute_nonlin_power()

    zl = np.linspace(0.292, 0.308, 512)
    zs = np.linspace(0.01, 2.5, 1001)

    r = np.geomspace(0.1, 100.0, 50)[[0, 5, 10, 20, 30, 40, 49]]
    distance = ccl.comoving_angular_distance(cosmo, 1.0 / 1.3)
    theta = np.rad2deg(r / (cosmo["h"] * distance))

    result = magnification_shear(
        cosmo,
        theta=theta,
        z_lens=zl,
        nz_lens=np.exp(-0.5 * ((zl - 0.3) / 0.001) ** 2),
        z_source=zs,
        nz_source=zs**2 * np.exp(-3.0 * zs),
        alpha_lens=1.5,
        A_IA=1.0,
    )

    expected = np.array(
        [
            5.107769423312e-6,
            5.751611995306e-6,
            6.188452595069e-6,
            4.791261779915e-6,
            1.687838151435e-6,
            5.486462818643e-7,
            1.901255015261e-7,
        ]
    )

    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=0.0)


def test_magnification_shear_custom_ell(magnification_inputs):
    """Tests that custom multipole grids produce finite shear."""
    result = magnification_shear(
        **magnification_inputs,
        alpha_lens=1.5,
        ell=np.geomspace(2.0, 1.0e7, 4000),
    )

    assert np.all(np.isfinite(result))
    assert np.all(result > 0.0)


def test_magnification_shear_nonlogarithmic_ell(magnification_inputs):
    """Tests that nonlogarithmic multipole grids are rejected."""
    with pytest.raises(ValueError, match="logarithmically spaced"):
        magnification_shear(
            **magnification_inputs,
            alpha_lens=1.5,
            ell=np.array([2.0, 3.0, 10.0]),
        )
