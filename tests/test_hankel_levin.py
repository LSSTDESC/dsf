"""Checks for the optional pylevin covariance projection."""

import numpy as np
import pytest

from dsf.hankel.matrix_direct import HankelMatrixDirect


@pytest.fixture
def levin_transform():
    """Construct a Levin backend when its optional dependency is installed."""
    pytest.importorskip("pylevin")
    from dsf.hankel.levin import HankelLevin

    return HankelLevin(rel_acc=1e-7, n_bisec_max=64)


@pytest.mark.parametrize("order", [0, 2])
def test_annular_covariance_matches_analytic_bin_kernels(levin_transform, order):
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
    """Repeated spectra reuse geometry and return independently owned outputs."""
    import dsf.hankel.levin as module

    k = np.geomspace(1e-3, 10, 32)
    pk = np.exp(-0.4 * k**2)
    covariance = "covariance" in method
    name = "projected_covariance" if covariance else method
    kwargs = (
        {"r_bins": [0.5, 1.0, 2.5], "n_radial_nodes": 4} if method == "annular_covariance" else {}
    )
    project = getattr(levin_transform, name)
    args = (k, pk, pk) if covariance else (k, pk)
    radii, initial = project(*args, order=0, **kwargs)
    expected_radii = radii.copy()
    expected = 2 * initial
    geometry = next(iter(levin_transform._geometry_cache.values()))
    calculator = next(iter(levin_transform._lp_cache.values()))[1]

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("Geometry was rebuilt on a cache hit")

    monkeypatch.setattr(module, "leggauss", unexpected_allocation)
    monkeypatch.setattr(module.np, "triu_indices", unexpected_allocation)
    radii[:] = -1
    initial[:] = -1
    scaled_args = (k.copy(), 2 * pk, pk) if covariance else (k.copy(), 2 * pk)
    actual_radii, actual = project(*scaled_args, order=0, **kwargs)
    assert next(iter(levin_transform._geometry_cache.values())) is geometry
    assert next(iter(levin_transform._lp_cache.values()))[1] is calculator
    np.testing.assert_array_equal(actual_radii, expected_radii)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-11)
    assert not np.shares_memory(actual_radii, geometry.radii)


@pytest.mark.parametrize("change", ["grid", "edges", "nodes", "order"])
def test_geometry_changes_match_fresh_backend(levin_transform, change):
    """Input mutations and changed quadrature settings invalidate both caches."""
    k = np.geomspace(1e-3, 10, 32)
    edges = np.array([0.5, 1.0, 2.5])
    kwargs = {"r_bins": edges, "n_radial_nodes": 4, "order": 0}
    project = levin_transform.projected_covariance
    pk = np.exp(-0.4 * k**2)
    project(k, pk, pk, **kwargs)
    original = next(iter(levin_transform._geometry_cache.values()))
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
    key = (3, kwargs["order"], True)
    assert levin_transform._geometry_cache[key] is not original
    np.testing.assert_array_equal(r, expected_r)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    # Geometry changes replace the entry within each transform/order/bin mode.
    assert len(levin_transform._geometry_cache) <= 2
