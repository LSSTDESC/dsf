"""Tests for theoretical lens-source weighting."""

import numpy as np
import pyccl as ccl
import pytest
from binny.binning import photoz_probability_density
from scipy.integrate import trapezoid

from dsf import Tomography
from dsf.lensing.pair_weights import (
    lens_pair_geometry,
    pair_weighted_delta_sigma,
    source_lensing_moments,
    tomographic_source_moments,
)
from dsf.lensing.sigma_crit import _sigma_crit_inverse_grid


@pytest.fixture(scope="module")
def cosmo():
    """Return a reference cosmology."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )


@pytest.fixture(scope="module")
def source():
    """Return a theoretical parent source population."""
    z = np.linspace(0.0, 3.0, 301)
    nz = z**2 * np.exp(-((z / 0.8) ** 1.5))
    return z, nz


def test_perfect_redshifts(cosmo, source):
    """Tests that perfect redshifts give identical mixed and squared moments."""
    z, nz = source

    result = source_lensing_moments(
        cosmo,
        [0.2, 0.5, 0.8],
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": 0.0,
        },
    )

    np.testing.assert_allclose(
        result["mean_mixed_inverse"],
        result["mean_squared_inverse"],
        rtol=1.0e-12,
        atol=0.0,
    )


def test_deterministic_selection(cosmo, source):
    """Tests that deterministic redshifts reproduce direct source integration."""
    z, nz = source
    zl = np.array([0.2, 0.5, 0.8])

    result = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": 0.0,
        },
    )

    selected = (z >= 0.5) & (z < 2.0)
    selected_nz = nz * selected

    norm = trapezoid(selected_nz, x=z)

    q = _sigma_crit_inverse_grid(
        cosmo,
        zl,
        z,
        h_ref=cosmo["h"],
    )

    expected_first = (
        trapezoid(
            q * selected_nz[None, :],
            x=z,
            axis=1,
        )
        / norm
    )

    expected_second = (
        trapezoid(
            q**2 * selected_nz[None, :],
            x=z,
            axis=1,
        )
        / norm
    )

    np.testing.assert_allclose(
        result["mean_inverse"],
        expected_first,
        rtol=1.0e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        result["mean_squared_inverse"],
        expected_second,
        rtol=1.0e-12,
        atol=0.0,
    )


def test_foreground_sources(cosmo):
    """Tests that foreground sources produce no gravitational response."""
    z = np.linspace(0.1, 0.4, 101)
    nz = np.ones_like(z)

    result = source_lensing_moments(
        cosmo,
        [0.8],
        z,
        nz,
        photoz_edges=(0.8, 1.5),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": -0.8,
        },
    )

    assert result["mean_squared_inverse"][0] > 0.0
    assert result["mean_mixed_inverse"][0] == 0.0
    assert np.all(result["weighted_source"][0] > 0.0)
    assert result["mean_inverse"][0] > 0.0


def test_source_normalization(cosmo, source):
    """Tests that normalized moments are invariant under source rescaling."""
    z, nz = source

    kwargs = {
        "photoz_edges": (0.5, 2.0),
        "photoz_params": {
            "scatter_scale": 0.05,
            "mean_offset": 0.0,
        },
    }

    first = source_lensing_moments(cosmo, [0.2, 0.5], z, nz, **kwargs)

    second = source_lensing_moments(cosmo, [0.2, 0.5], z, 7.0 * nz, **kwargs)

    for key in (
        "mean_inverse",
        "mean_squared_inverse",
        "mean_mixed_inverse",
        "intrinsic_kernel",
        "weighted_source",
    ):
        np.testing.assert_allclose(
            first[key],
            second[key],
            rtol=1.0e-12,
            atol=0.0,
        )

    assert second["normalization"] == pytest.approx(7.0 * first["normalization"])


def test_gaussian_direct_integration(cosmo):
    """Tests that Gaussian moments agree with direct redshift quadrature."""
    z = np.linspace(0.2, 2.0, 31)
    nz = np.exp(-z)
    zl = np.array([0.4])

    result = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 1.5),
        photoz_params={
            "scatter_scale": 0.05,
            "mean_offset": 0.02,
        },
        quadrature_order=64,
    )

    z_ph = np.linspace(0.5, 1.5, 10001)

    probability = photoz_probability_density(
        z[:, None],
        z_ph[None, :],
        0.05,
        0.02,
    )

    q = _sigma_crit_inverse_grid(
        cosmo,
        zl,
        z_ph,
        h_ref=cosmo["h"],
    )[0]

    expected_first = trapezoid(
        probability * q[None, :],
        x=z_ph,
        axis=1,
    )

    expected_second = trapezoid(
        probability * q[None, :] ** 2,
        x=z_ph,
        axis=1,
    )

    np.testing.assert_allclose(
        result["conditional_inverse"][0],
        expected_first,
        rtol=1.0e-5,
        atol=1.0e-12,
    )

    np.testing.assert_allclose(
        result["conditional_squared_inverse"][0],
        expected_second,
        rtol=1.0e-5,
        atol=1.0e-15,
    )


@pytest.mark.parametrize("scatter", [0.05, 0.001, 1.0e-6])
def test_quadrature_convergence(cosmo, source, scatter):
    """Tests that moments converge for broad and narrow photo-z distributions."""
    z, nz = source

    kwargs = {
        "photoz_edges": (0.5, 2.0),
        "photoz_params": {
            "scatter_scale": scatter,
            "mean_offset": 0.0,
        },
    }

    low = source_lensing_moments(
        cosmo,
        [0.2, 0.5, 0.8],
        z,
        nz,
        quadrature_order=32,
        **kwargs,
    )

    high = source_lensing_moments(
        cosmo,
        [0.2, 0.5, 0.8],
        z,
        nz,
        quadrature_order=64,
        **kwargs,
    )

    for key in (
        "mean_inverse",
        "mean_squared_inverse",
        "mean_mixed_inverse",
    ):
        np.testing.assert_allclose(
            low[key],
            high[key],
            rtol=1.0e-6,
            atol=0.0,
        )


def test_deterministic_offset(cosmo, source):
    """Tests that deterministic offsets use the shifted source redshifts."""
    z, nz = source
    zl = np.array([0.3, 0.6])

    result = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": -0.2,
        },
    )

    z_ph = z + 0.2
    selected = (z_ph >= 0.5) & (z_ph < 2.0)

    q = _sigma_crit_inverse_grid(
        cosmo,
        zl,
        z_ph,
        h_ref=cosmo["h"],
    )

    np.testing.assert_allclose(
        result["conditional_inverse"],
        q * selected[None, :],
        rtol=1.0e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("core_scatter", "outlier_scatter"),
    [
        (0.05, 0.15),
        (0.0, 0.15),
        (0.05, 0.0),
        (0.0, 0.0),
    ],
)
def test_outlier_mixture(
    cosmo,
    source,
    core_scatter,
    outlier_scatter,
):
    """Tests that photo-z mixtures combine unnormalized component moments."""
    z, nz = source
    zl = [0.2, 0.5, 0.8]
    fraction = 0.3

    core_params = {
        "scatter_scale": core_scatter,
        "mean_offset": 0.0,
    }

    outlier_params = {
        "scatter_scale": outlier_scatter,
        "mean_offset": -0.4,
    }

    core = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params=core_params,
    )

    outlier = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params=outlier_params,
    )

    mixture = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            **core_params,
            "outlier_frac": fraction,
            "outlier_scatter_scale": outlier_scatter,
            "outlier_mean_offset": -0.4,
        },
    )

    norm = (1.0 - fraction) * core["normalization"] + fraction * outlier["normalization"]

    assert mixture["normalization"] == pytest.approx(norm)

    for key in (
        "mean_inverse",
        "mean_squared_inverse",
        "mean_mixed_inverse",
        "intrinsic_kernel",
        "weighted_source",
    ):
        expected = (
            (1.0 - fraction) * core["normalization"] * core[key]
            + fraction * outlier["normalization"] * outlier[key]
        ) / norm

        np.testing.assert_allclose(
            mixture[key],
            expected,
            rtol=1.0e-12,
            atol=0.0,
        )


def test_reference_cosmology(cosmo, source):
    """Tests that estimated weights remain fixed under cosmology variation."""
    z, nz = source

    varied_cosmo = ccl.Cosmology(
        Omega_c=0.35,
        Omega_b=0.05,
        h=0.75,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )

    kwargs = {
        "photoz_edges": (0.5, 2.0),
        "photoz_params": {
            "scatter_scale": 0.0,
            "mean_offset": 0.0,
        },
        "reference_cosmo": cosmo,
    }

    fiducial = source_lensing_moments(cosmo, [0.2, 0.5], z, nz, **kwargs)

    varied = source_lensing_moments(varied_cosmo, [0.2, 0.5], z, nz, **kwargs)

    np.testing.assert_allclose(
        fiducial["mean_squared_inverse"],
        varied["mean_squared_inverse"],
        rtol=1.0e-12,
        atol=0.0,
    )

    relative_change = varied["mean_mixed_inverse"] / fiducial["mean_mixed_inverse"] - 1.0

    assert np.any(np.abs(relative_change) > 1.0e-4)


def test_zero_lens_redshift(cosmo, source):
    """Tests that zero lens redshift gives zero lensing moments."""
    z, nz = source

    result = source_lensing_moments(
        cosmo,
        [0.0],
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": 0.05,
            "mean_offset": 0.0,
        },
    )

    for key in (
        "mean_inverse",
        "mean_squared_inverse",
        "mean_mixed_inverse",
        "intrinsic_kernel",
        "weighted_source",
    ):
        assert np.all(result[key][0] == 0.0)


def test_empty_selection(cosmo, source):
    """Tests that an empty source selection raises an error."""
    z, nz = source

    with pytest.raises(ValueError, match="normalization"):
        source_lensing_moments(
            cosmo,
            [0.5],
            z,
            nz,
            photoz_edges=(5.0, 6.0),
            photoz_params={
                "scatter_scale": 0.0,
                "mean_offset": 0.0,
            },
        )


def test_moment_inequality(cosmo, source):
    """Tests that the second moment is at least the squared first moment."""
    z, nz = source

    result = source_lensing_moments(
        cosmo,
        [0.2, 0.5, 0.8],
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": 0.05,
            "mean_offset": 0.0,
        },
    )

    assert np.all(result["mean_squared_inverse"] >= result["mean_inverse"] ** 2)


def test_reference_geometry(cosmo):
    """Tests that the reference geometry matches CCL transverse distances."""
    z = np.linspace(0.1, 1.0, 20)

    geometry, radial_scale = lens_pair_geometry(cosmo, z)

    dm = ccl.comoving_angular_distance(
        cosmo,
        1.0 / (1.0 + z),
    )

    np.testing.assert_allclose(
        geometry,
        1.0 / dm**2,
        rtol=1.0e-12,
    )

    np.testing.assert_allclose(
        radial_scale,
        1.0,
        rtol=1.0e-12,
    )


@pytest.mark.parametrize("omega_k", [-0.02, 0.0, 0.02])
def test_curved_reference_geometry(cosmo, omega_k):
    """Tests that radial remapping accounts for spatial curvature."""
    varied = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=omega_k,
        h=0.75,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )

    z = np.linspace(0.1, 1.0, 20)
    a = 1.0 / (1.0 + z)

    geometry, radial_scale = lens_pair_geometry(
        varied,
        z,
        reference_cosmo=cosmo,
    )

    dm_ref = ccl.comoving_angular_distance(cosmo, a)
    dm_true = ccl.comoving_angular_distance(varied, a)

    np.testing.assert_allclose(
        geometry,
        1.0 / dm_ref**2,
        rtol=1.0e-12,
    )

    np.testing.assert_allclose(
        radial_scale,
        dm_true / dm_ref,
        rtol=1.0e-12,
    )


def test_geometry_zero_redshift(cosmo):
    """Tests that singular lens geometry at zero redshift is rejected."""
    with pytest.raises(ValueError, match="positive redshifts"):
        lens_pair_geometry(cosmo, [0.0, 0.5])


def test_default_tomographic_source_moments(cosmo):
    """Tests that survey tomography reproduces the source lensing moments."""
    tomography = Tomography().prepare_bins()
    source_result = tomography["source_result"]

    source_bin = tomography["bin_pairs"][0][1]
    position = list(source_result.bin_indices).index(source_bin)

    edges = source_result.metadata["bins"]["bin_edges"]
    params = source_result.metadata["inputs"]["params"]

    zl = np.array([0.2, 0.5, 0.8])

    direct = source_lensing_moments(
        cosmo,
        zl,
        source_result.z,
        source_result.nz,
        photoz_edges=(
            edges[position],
            edges[position + 1],
        ),
        photoz_params=params,
    )

    result = tomographic_source_moments(
        cosmo,
        zl,
        source_result,
        source_bin,
    )

    for key in direct:
        np.testing.assert_allclose(
            result[key],
            direct[key],
            rtol=1.0e-12,
            atol=0.0,
        )


def test_pair_weighted_constant_profile(cosmo, source):
    """Tests that perfect redshifts recover a constant gravitational profile."""
    z, nz = source

    zl = np.linspace(0.2, 0.8, 51)
    nz_lens = np.exp(-zl)

    geometry, _ = lens_pair_geometry(cosmo, zl)

    moments = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.8, 2.5),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": 0.0,
        },
    )

    expected = np.array([100.0, 50.0, 10.0])

    profiles = np.broadcast_to(
        expected,
        (zl.size, expected.size),
    )

    result = pair_weighted_delta_sigma(
        zl,
        nz_lens,
        profiles,
        geometry,
        moments,
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1.0e-12,
    )


def test_pair_weighted_photoz_response(cosmo):
    """Tests that misidentified foreground sources dilute the signal."""
    zl = np.linspace(0.6, 0.8, 21)
    zs = np.linspace(0.1, 0.4, 101)

    geometry, _ = lens_pair_geometry(cosmo, zl)

    moments = source_lensing_moments(
        cosmo,
        zl,
        zs,
        np.ones_like(zs),
        photoz_edges=(0.8, 2.0),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": -1.0,
        },
    )

    result = pair_weighted_delta_sigma(
        zl,
        np.ones_like(zl),
        np.full((zl.size, 3), 100.0),
        geometry,
        moments,
    )

    np.testing.assert_array_equal(
        result,
        np.zeros(3),
    )


def test_pair_weighted_direct_integration():
    """Tests that the weighted signal agrees with its integral definition."""
    z = np.linspace(0.2, 1.0, 101)
    nz = np.exp(-z)

    geometry = 1.0 / z**2
    mixed = z**2 * 0.8
    squared = z**2

    profiles = np.column_stack((100.0 * z, 50.0 * z**2))

    result = pair_weighted_delta_sigma(
        z,
        nz,
        profiles,
        geometry,
        {
            "mean_mixed_inverse": mixed,
            "mean_squared_inverse": squared,
        },
    )

    expected = trapezoid(
        nz[:, None] * geometry[:, None] * mixed[:, None] * profiles,
        x=z,
        axis=0,
    ) / trapezoid(
        nz * geometry * squared,
        x=z,
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1.0e-12,
    )


def test_pair_weighted_zero_denominator():
    """Tests that lens-source populations with zero total weight are rejected."""
    z = np.linspace(0.2, 1.0, 21)

    with pytest.raises(ValueError, match="total weight"):
        pair_weighted_delta_sigma(
            z,
            np.ones_like(z),
            np.ones((z.size, 3)),
            np.ones_like(z),
            {
                "mean_mixed_inverse": np.zeros_like(z),
                "mean_squared_inverse": np.zeros_like(z),
            },
        )


def test_intrinsic_kernel_perfect_redshifts(cosmo, source):
    """Tests that perfect redshifts give zero Limber IA response."""
    z, nz = source
    zl = np.array([0.4, 0.6, 0.8, 1.0])

    moments = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.2, 2.0),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": 0.0,
        },
    )

    assert np.all(np.interp(zl, z, nz) > 0.0)

    np.testing.assert_array_equal(
        moments["intrinsic_kernel"],
        np.zeros_like(zl),
    )


def test_intrinsic_kernel_no_physical_overlap(cosmo):
    """Tests that disjoint true-redshift populations give zero Limber IA."""
    z = np.linspace(1.0, 2.0, 101)
    zl = np.array([0.2, 0.4, 0.6])

    moments = source_lensing_moments(
        cosmo,
        zl,
        z,
        np.ones_like(z),
        photoz_edges=(0.5, 2.5),
        photoz_params={
            "scatter_scale": 0.1,
            "mean_offset": 0.0,
        },
    )

    assert np.all(moments["mean_squared_inverse"] > 0.0)

    np.testing.assert_array_equal(
        moments["intrinsic_kernel"],
        np.zeros_like(zl),
    )


def test_intrinsic_kernel_deterministic_offset(cosmo, source):
    """Tests that deterministic redshift offsets produce the expected IA kernel."""
    z, nz = source
    zl = np.array([0.325, 0.575, 0.825])
    offset = -0.3

    moments = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": offset,
        },
    )

    q = np.diag(
        _sigma_crit_inverse_grid(
            cosmo,
            zl,
            zl - offset,
            h_ref=cosmo["h"],
        )
    )

    expected = np.interp(zl, z, nz) * q / moments["normalization"]

    assert np.all(expected > 0.0)

    np.testing.assert_allclose(
        moments["intrinsic_kernel"],
        expected,
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("scatter", [0.01, 0.05, 0.15])
def test_intrinsic_kernel_direct_integration(cosmo, source, scatter):
    """Tests that the IA kernel agrees with direct photo-z integration."""
    z, nz = source
    zl = np.array([0.325, 0.575, 0.825])

    moments = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": scatter,
            "mean_offset": 0.0,
        },
        quadrature_order=64,
    )

    z_ph = np.linspace(0.5, 2.0, 30001)

    probability = photoz_probability_density(
        zl[:, None],
        z_ph[None, :],
        scatter,
        0.0,
    )

    q = _sigma_crit_inverse_grid(
        cosmo,
        zl,
        z_ph,
        h_ref=cosmo["h"],
    )

    conditional = trapezoid(
        probability * q,
        x=z_ph,
        axis=1,
    )

    expected = np.interp(zl, z, nz) * conditional / moments["normalization"]

    np.testing.assert_allclose(
        moments["intrinsic_kernel"],
        expected,
        rtol=1e-5,
        atol=1e-12,
    )


def test_intrinsic_kernel_reference_cosmology(cosmo, source):
    """Tests that the IA kernel preserves the reference lensing weights."""
    z, nz = source
    zl = np.array([0.4, 0.6, 0.8])

    varied = ccl.Cosmology(
        Omega_c=0.35,
        Omega_b=0.05,
        h=0.75,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )

    kwargs = {
        "photoz_edges": (0.5, 2.0),
        "photoz_params": {
            "scatter_scale": 0.05,
            "mean_offset": 0.0,
        },
        "reference_cosmo": cosmo,
    }

    first = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        **kwargs,
    )

    second = source_lensing_moments(
        varied,
        zl,
        z,
        nz,
        **kwargs,
    )

    assert np.all(first["intrinsic_kernel"] > 0.0)

    np.testing.assert_allclose(
        first["intrinsic_kernel"],
        second["intrinsic_kernel"],
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("scatter", [0.0, 0.05, 0.15])
def test_weighted_source_distribution(cosmo, source, scatter):
    """Tests that the weighted source distribution reproduces the first moment."""
    z, nz = source
    zl = np.array([0.2, 0.5, 0.8])

    moments = source_lensing_moments(
        cosmo,
        zl,
        z,
        nz,
        photoz_edges=(0.5, 2.0),
        photoz_params={
            "scatter_scale": scatter,
            "mean_offset": 0.0,
        },
    )

    weighted = moments["weighted_source"]

    assert weighted.shape == (zl.size, z.size)
    assert np.all(np.isfinite(weighted))
    assert np.all(weighted >= 0.0)

    expected = moments["conditional_inverse"] * nz[None, :] / moments["normalization"]

    np.testing.assert_allclose(
        weighted,
        expected,
        rtol=1e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        trapezoid(weighted, x=z, axis=1),
        moments["mean_inverse"],
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("amplitude", [-2.0, 0.0, 1.0, 2.0])
def test_pair_weighted_magnification(amplitude):
    """Tests that magnification contributes additively to the weighted numerator."""
    z = np.linspace(0.2, 1.0, 101)
    nz = np.exp(-z)
    geometry = 1.0 / z**2

    mixed = 0.8 * z**2
    squared = z**2

    profiles = np.column_stack((100.0 * z, 50.0 * z**2))
    magnification = amplitude * np.column_stack((0.1 * z, 0.05 * z**2))

    moments = {
        "mean_mixed_inverse": mixed,
        "mean_squared_inverse": squared,
    }

    baseline = pair_weighted_delta_sigma(
        z,
        nz,
        profiles,
        geometry,
        moments,
    )

    actual = pair_weighted_delta_sigma(
        z,
        nz,
        profiles,
        geometry,
        moments,
        magnification=magnification,
    )

    expected = trapezoid(
        (nz * geometry)[:, None] * magnification,
        x=z,
        axis=0,
    ) / trapezoid(
        nz * geometry * squared,
        x=z,
    )

    np.testing.assert_allclose(
        actual - baseline,
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "magnification",
    [
        np.ones(3),
        np.ones((2, 3)),
        np.ones((21, 2)),
        np.full((21, 3), np.nan),
        np.full((21, 3), np.inf),
    ],
)
def test_pair_weighted_invalid_magnification(magnification):
    """Tests that invalid magnification profile arrays are rejected."""
    z = np.linspace(0.2, 1.0, 21)

    with pytest.raises(ValueError, match="Invalid magnification"):
        pair_weighted_delta_sigma(
            z,
            np.ones_like(z),
            np.ones((z.size, 3)),
            np.ones_like(z),
            {
                "mean_mixed_inverse": np.ones_like(z),
                "mean_squared_inverse": np.ones_like(z),
            },
            magnification=magnification,
        )
