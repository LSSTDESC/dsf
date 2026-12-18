"""Checks for the optional pylevin covariance projection."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv

import dsf.hankel.levin as levin_module
from dsf.covariance.ingredients.cov_blocks import _use_analytical_binning
from dsf.hankel.hankel_utils import bin_averaged_bessel
from dsf.hankel.matrix_direct import HankelMatrixDirect
from dsf.hankel.transform import HankelTransform


@pytest.fixture
def levin_transform():
    return levin_module.HankelLevin(rel_acc=1e-7, n_bisec_max=64)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("binning_method", ["analytical", "quadrature"])
def test_annular_covariance_matches_analytic_bin_kernels(levin_transform, order, binning_method):
    """Compare Levin annular covariance averaging to direct matrix computations."""
    reference = HankelMatrixDirect(
        r_min=0.5,
        r_max=5.0,
        k_min=1e-3,
        k_max=12.0,
        n_r=6,
        n_k=512,
        orders=(order,),
    )
    k = reference.k[order]
    pk = np.exp(-0.4 * k**2)
    edges = np.array([0.5, 1.0, 2.3, 5.0])

    centers, actual = levin_transform.projected_covariance(
        k,
        pk,
        pk,
        order=order,
        r_bins=edges,
        binning_method=binning_method,
    )
    expected_centers, expected = reference.projected_covariance(
        k,
        pk,
        pk,
        order=order,
        r_bins=edges,
    )

    np.testing.assert_array_equal(centers, expected_centers)
    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6 * np.max(expected))


def test_annular_covariance_cache_tracks_geometry(levin_transform):
    """Tests that cached geometry updates correctly."""
    k = np.geomspace(1e-3, 10, 128)
    pk = np.exp(-0.4 * k**2)
    edges = [0.5, 1.0, 2.5]
    project = levin_transform.projected_covariance
    _, initial = project(k, pk, pk, order=2, r_bins=edges)
    _, updated = project(k, 2 * pk, pk, order=2, r_bins=edges)
    np.testing.assert_allclose(updated, 2 * initial, rtol=1e-6, atol=1e-11)

    # The second set has the same number of quadrature nodes as the first.
    # Reusing the old quadrature would silently give the wrong result.
    changed_edges = [0.7, 1.5, 3.5]
    _, actual = project(k, pk, pk, order=2, r_bins=changed_edges)
    fresh = type(levin_transform)(rel_acc=1e-7, n_bisec_max=64)
    _, expected = fresh.projected_covariance(k, pk, pk, order=2, r_bins=changed_edges)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    assert not np.allclose(actual, initial)


@pytest.mark.parametrize(
    "method",
    [
        "projected_correlation",
        "spherical_correlation",
        "projected_covariance",
        "annular_covariance",
    ],
)
def test_geometry_reused_without_exposing_cached_arrays(levin_transform, monkeypatch, method):
    """Tests that cached geometry is returned correctly and safely."""
    k = np.geomspace(1e-3, 10, 32)
    pk = np.exp(-0.4 * k**2)
    covariance = "covariance" in method
    name = "projected_covariance" if covariance else method
    kwargs = (
        {
            "r_bins": [0.5, 1.0, 2.5],
            "n_radial_nodes": 4,
            "binning_method": "quadrature",
        }
        if method == "annular_covariance"
        else {}
    )
    project = getattr(levin_transform, name)
    args = (k, pk, pk) if covariance else (k, pk)
    radii, initial = project(*args, order=0, **kwargs)
    expected_radii = radii.copy()
    expected = 2 * initial
    geometry = next(iter(levin_transform._cache.values()))
    calculator = next(iter(levin_transform._cache.values())).calculator

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("Geometry was rebuilt on a cache hit")

    monkeypatch.setattr(levin_module, "leggauss", unexpected_allocation)
    monkeypatch.setattr(levin_module.np, "triu_indices", unexpected_allocation)
    radii[:] = -1
    initial[:] = -1
    scaled_args = (k.copy(), 2 * pk, pk) if covariance else (k.copy(), 2 * pk)
    actual_radii, actual = project(*scaled_args, order=0, **kwargs)
    assert next(iter(levin_transform._cache.values())) is geometry
    assert next(iter(levin_transform._cache.values())).calculator is calculator
    np.testing.assert_array_equal(actual_radii, expected_radii)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-11)
    assert not np.shares_memory(actual_radii, geometry.radii)


@pytest.mark.parametrize("change", ["grid", "edges", "nodes", "order"])
def test_geometry_changes_match_fresh_backend(levin_transform, change):
    """Check that input or quadrature changes invalidate geometry and calculator."""
    k = np.geomspace(1e-3, 10, 32)
    edges = np.array([0.5, 1.0, 2.5])
    kwargs = {
        "r_bins": edges,
        "n_radial_nodes": 4,
        "order": 0,
        "binning_method": "quadrature",
    }
    project = levin_transform.projected_covariance
    pk = np.exp(-0.4 * k**2)
    project(k, pk, pk, **kwargs)
    original = next(iter(levin_transform._cache.values()))
    if change == "grid":
        k[10] *= 1.01  # Same shape and endpoints; mutate the caller's array.
    elif change == "edges":
        edges[1] = 1.2
    elif change == "nodes":
        kwargs["n_radial_nodes"] = 6
    else:
        kwargs["order"] = 2
    pk = np.exp(-0.4 * k**2)
    r, actual = project(k, pk, pk, **kwargs)
    fresh = type(levin_transform)(rel_acc=1e-7, n_bisec_max=64)
    expected_r, expected = fresh.projected_covariance(k, pk, pk, **kwargs)
    key = (3, kwargs["order"], "quadrature")
    assert levin_transform._cache[key] is not original
    np.testing.assert_array_equal(r, expected_r)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    # Geometry changes replace the entry within each transform/order/bin mode.
    assert len(levin_transform._cache) <= 2


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("k_min,k_max", [(1e-3, 0.5), (3.0, 30.0), (1e-3, 30.0)])
def test_analytical_annuli_match_fourier_quadrature(levin_transform, order, k_min, k_max):
    """Benchmark analytical annular averaging against numerical averaging."""
    k = np.geomspace(k_min, k_max, 2048)
    edges = np.array([0.5, 1.0, 2.3, 5.0])
    pk = 1.0 / (1.0 + k**2)
    _, actual = levin_transform.projected_covariance(k, pk, pk, order=order, r_bins=edges)
    expected = np.empty_like(actual)
    for i, j in np.ndindex(expected.shape):

        def integrand(kval, i=i, j=j):
            kernels = bin_averaged_bessel(np.array([kval]), edges, order)[:, 0]
            return kval / (2 * np.pi) / (1 + kval**2) ** 2 * kernels[i] * kernels[j]

        expected[i, j] = quad(integrand, k_min, k_max, epsabs=1e-12, limit=500)[0]

    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7 * np.max(np.abs(expected)))


@pytest.mark.parametrize("order", [0, 2])
def test_analytical_annuli_narrow_bins_avoid_edge_cancellation(levin_transform, order):
    """Require that very thin annulus approaches the pointwise Bessel covariance."""
    k = np.geomspace(1e-3, 30, 2048)
    pk = 1.0 / (1 + k**2)
    edges = np.array([1.0 - 1e-5, 1.0 + 1e-5])
    _, actual = levin_transform.projected_covariance(k, pk, pk, order=order, r_bins=edges)
    expected = quad(
        lambda kval: kval / (2 * np.pi) / (1 + kval**2) ** 2 * jv(order, kval) ** 2,
        k[0],
        k[-1],
        epsabs=1e-12,
    )[0]
    np.testing.assert_allclose(actual[0, 0], expected, rtol=2e-7)


def test_analytical_geometry_and_calculator_reused(levin_transform, monkeypatch):
    """Test that analytic averaging caching works correctly."""

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("Unexpected geometry allocation")

    monkeypatch.setattr(levin_module, "leggauss", unexpected_allocation)
    k = np.geomspace(1e-3, 30, 256)
    pk = 1.0 / (1 + k**2)
    edges = np.array([0.5, 1.0, 2.5])
    radii, initial = levin_transform.projected_covariance(k, pk, pk, order=2, r_bins=edges)
    geometry = levin_transform._cache[(3, 2, "analytical")]
    calculator = levin_transform._cache[(3, 2, "analytical")].calculator
    monkeypatch.setattr(levin_module.np, "triu_indices", unexpected_allocation)
    radii[:] = -1
    returned_radii, actual = levin_transform.projected_covariance(
        k.copy(), -2 * pk, pk, order=2, r_bins=edges.copy(), n_radial_nodes=1
    )
    assert levin_transform._cache[(3, 2, "analytical")] is geometry
    assert levin_transform._cache[(3, 2, "analytical")].calculator is calculator
    np.testing.assert_array_equal(returned_radii, np.sqrt(edges[:-1] * edges[1:]))
    np.testing.assert_allclose(actual, -2 * initial, rtol=1e-6, atol=1e-11)


@pytest.mark.parametrize("change", ["grid", "edges", "order"])
def test_analytical_geometry_changes_update_cache(levin_transform, change):
    """Check that changes to geometry invalidate the cache and create a new calculator."""
    k = np.geomspace(1e-3, 30, 128)
    edges = np.array([0.5, 1.0, 2.5])
    pk = 1.0 / (1 + k**2)
    project = levin_transform.projected_covariance
    project(k, pk, pk, order=0, r_bins=edges)
    original = levin_transform._cache[(3, 0, "analytical")]
    order = 0
    if change == "grid":
        k[10] *= 1.01
    elif change == "edges":
        edges[1] = 1.2
    else:
        order = 2
    pk = 1.0 / (1 + k**2)
    radii, actual = project(k, pk, pk, order=order, r_bins=edges)
    fresh = type(levin_transform)(rel_acc=1e-7, n_bisec_max=64)
    expected_radii, expected = fresh.projected_covariance(k, pk, pk, order=order, r_bins=edges)
    assert levin_transform._cache[(3, order, "analytical")] is not original
    np.testing.assert_array_equal(radii, expected_radii)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_analytical_calculator_settings_updates(levin_transform):
    """Check that updates to pylevin settings reset the appropriate cache quantities."""
    k = np.geomspace(1e-3, 30, 128)
    pk = 1.0 / (1 + k**2)
    kwargs = {"order": 2, "r_bins": [0.5, 1.0, 2.5]}
    project = levin_transform.projected_covariance
    project(k, pk, pk, **kwargs)
    levin_transform.update_levin_settings(rel_acc=1e-8, n_thread=2)
    assert all(entry.calculator is None for entry in levin_transform._cache.values())
    _, actual = project(k, pk, pk, **kwargs)
    fresh = type(levin_transform)(rel_acc=1e-8, n_bisec_max=64, n_thread=2)
    _, expected = fresh.projected_covariance(k, pk, pk, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_all_backends_route_analytical_covariance_to_bins():
    """Test that covariance builder propagates analytical binning settings to Levin backend."""
    hankel = HankelTransform(backend="levin")
    edges = np.array([0.5, 1.0, 2.5])
    assert _use_analytical_binning(hankel, edges, 2, True)
    k = np.geomspace(1e-3, 30, 1024)
    pk = 1.0 / (1 + k**2)
    centers, covariance = hankel.projected_covariance(k, pk, pk, order=2, r_bins=edges)
    np.testing.assert_array_equal(centers, np.sqrt(edges[:-1] * edges[1:]))
    assert covariance.shape == (2, 2)
    assert np.all(np.isfinite(covariance))
    np.testing.assert_allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14)
