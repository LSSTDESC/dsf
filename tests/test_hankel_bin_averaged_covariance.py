"""Scientific tests for directly bin-averaged covariance projection."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv

from dsf.hankel.matrix_direct import HankelMatrixDirect
from dsf.hankel.matrix_zeros import HankelMatrixZeros


@pytest.fixture(params=["matrix_zeros", "matrix_direct"])
def transform(request):
    """Return a matrix backend for covariance projection."""
    kwargs = {
        "r_min": 0.5,
        "r_max": 10.0,
        "k_min": 0.05,
        "k_max": 20.0,
        "orders": (0, 2),
    }

    if request.param == "matrix_zeros":
        return HankelMatrixZeros(
            **kwargs,
            n_zeros=1500,
            n_zeros_step=500,
        )

    return HankelMatrixDirect(
        **kwargs,
        n_r=100,
        n_k=1500,
    )


def radial_integrand(r, order, k):
    """Return the annular Bessel integrand."""
    return r * jv(order, k * r)


@pytest.mark.parametrize("order", [0, 2])
def test_binned_covariance_matches_independent_quadrature(
    transform, order
):
    """Tests that direct covariance projection matches independent quadrature."""
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    k = transform.k[order]

    pk1 = np.exp(-0.5 * k**2)
    pk2 = 1.0 / (1.0 + k**2)

    r, actual = transform.projected_covariance(
        k_pk=k,
        pk1=pk1,
        pk2=pk2,
        order=order,
        r_bins=edges,
    )

    kernels = np.empty((edges.size - 1, k.size))

    for i, (a, b) in enumerate(
        zip(edges[:-1], edges[1:], strict=True)
    ):
        for j, kval in enumerate(k):
            integral, _ = quad(
                radial_integrand,
                a,
                b,
                args=(order, kval),
                epsabs=1.0e-12,
                epsrel=1.0e-10,
            )
            kernels[i, j] = 2.0 * integral / (b**2 - a**2)

    if isinstance(transform, HankelMatrixDirect):
        weights = transform.weights[order]
    else:
        weights = (
            transform.normalization[order]
            / transform.j_next_at_zeros[order] ** 2
        )

    expected = np.einsum(
        "ik,jk,k->ij",
        kernels,
        kernels,
        weights * pk1 * pk2,
    )

    np.testing.assert_allclose(
        r,
        np.sqrt(edges[:-1] * edges[1:]),
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-8,
        atol=1.0e-12,
    )


@pytest.mark.parametrize("order", [0, 2])
def test_binned_covariance_is_symmetric_and_psd(transform, order):
    """Tests that positive spectra produce a symmetric PSD covariance."""
    k = transform.k[order]
    pk = 1.0 / (1.0 + k**2)
    edges = np.geomspace(1.0, 8.0, 10)

    _, covariance = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=edges,
    )

    assert covariance.shape == (9, 9)
    assert np.all(np.isfinite(covariance))
    assert np.all(np.diag(covariance) > 0.0)

    np.testing.assert_allclose(
        covariance,
        covariance.T,
        rtol=1.0e-12,
        atol=1.0e-14,
    )

    eigenvalues = np.linalg.eigvalsh(covariance)
    tolerance = 1.0e-12 * np.max(eigenvalues)

    assert np.min(eigenvalues) >= -tolerance


@pytest.mark.parametrize("order", [0, 2])
def test_binned_covariance_does_not_require_pointwise_kernel(
    transform, order
):
    """Tests that direct bin averaging does not use pointwise Bessel matrices."""
    k = transform.k[order]
    pk = np.exp(-0.5 * k**2)
    edges = np.array([1.0, 2.0, 4.0, 8.0])

    _, expected = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=edges,
    )

    transform.j.clear()

    if isinstance(transform, HankelMatrixDirect):
        transform.j_t.clear()

    _, actual = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=edges,
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("order", [0, 2])
def test_binned_covariance_is_independent_of_radial_resolution(order):
    """Tests that analytical averaging is independent of radial sampling."""
    kwargs = {
        "r_min": 0.5,
        "r_max": 10.0,
        "k_min": 0.05,
        "k_max": 20.0,
        "n_k": 1500,
        "orders": (order,),
    }

    coarse = HankelMatrixDirect(**kwargs, n_r=2)
    dense = HankelMatrixDirect(**kwargs, n_r=500)

    k = coarse.k[order]
    pk = 1.0 / (1.0 + k**2)
    edges = np.geomspace(1.0, 8.0, 10)

    _, cov_coarse = coarse.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=edges,
    )

    _, cov_dense = dense.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=edges,
    )

    np.testing.assert_array_equal(cov_coarse, cov_dense)


@pytest.mark.parametrize("order", [0, 2])
def test_binned_covariance_preserves_unbinned_projection(
    transform, order
):
    """Tests that direct bin averaging leaves unbinned projection unchanged."""
    k = transform.k[order]
    pk = np.exp(-0.5 * k**2)

    r_before, cov_before = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
    )

    transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=np.array([1.0, 2.0, 4.0, 8.0]),
    )

    r_after, cov_after = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
    )

    np.testing.assert_array_equal(r_before, r_after)
    np.testing.assert_array_equal(cov_before, cov_after)


def test_pointwise_kernels_are_initially_empty(transform):
    """Tests that initialization does not allocate pointwise Bessel matrices."""
    assert not transform.j

    if isinstance(transform, HankelMatrixDirect):
        assert not transform.j_t


@pytest.mark.parametrize("order", [0, 2])
def test_analytical_projection_preserves_empty_pointwise_cache(
    transform, order
):
    """Tests that analytical covariance does not allocate pointwise kernels."""
    k = transform.k[order]
    pk = 1.0 / (1.0 + k**2)

    transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=np.array([1.0, 2.0, 4.0, 8.0]),
    )

    assert not transform.j

    if isinstance(transform, HankelMatrixDirect):
        assert not transform.j_t


@pytest.mark.parametrize("order", [0, 2])
def test_pointwise_kernel_is_allocated_on_demand(transform, order):
    """Tests that pointwise projection allocates only the requested kernel."""
    k = transform.k[order]
    pk = 1.0 / (1.0 + k**2)

    transform.projected_correlation(
        radial_input=k,
        spectrum=pk,
        order=order,
    )

    assert set(transform.j) == {order}

    expected = jv(
        order,
        np.outer(transform.r[order], k),
    )

    np.testing.assert_array_equal(
        transform.j[order],
        expected,
    )

    if isinstance(transform, HankelMatrixDirect):
        assert set(transform.j_t) == {order}
        assert np.shares_memory(
            transform.j[order],
            transform.j_t[order],
        )


@pytest.mark.parametrize("order", [0, 2])
def test_pointwise_kernel_is_reused(transform, order):
    """Tests that repeated projections reuse the allocated Bessel matrix."""
    k = transform.k[order]
    pk = np.exp(-0.5 * k**2)

    _, first = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
    )

    kernel = transform.j[order]

    _, second = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
    )

    assert transform.j[order] is kernel
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("order", [0, 2])
def test_pointwise_projection_matches_explicit_matrix(transform, order):
    """Tests that lazy allocation preserves pointwise numerical results."""
    k = transform.k[order]
    pk = 1.0 / (1.0 + k**2)

    kernel = jv(
        order,
        np.outer(transform.r[order], k),
    )

    if isinstance(transform, HankelMatrixDirect):
        weights = transform.weights[order]
    else:
        weights = (
            transform.normalization[order]
            / transform.j_next_at_zeros[order] ** 2
        )

    expected_correlation = kernel @ (weights * pk)
    expected_covariance = (
        kernel * weights * pk**2
    ) @ kernel.T

    _, correlation = transform.projected_correlation(
        radial_input=k,
        spectrum=pk,
        order=order,
    )

    _, covariance = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
    )

    np.testing.assert_allclose(
        correlation,
        expected_correlation,
        rtol=1.0e-12,
        atol=1.0e-14,
    )

    np.testing.assert_allclose(
        covariance,
        expected_covariance,
        rtol=1.0e-12,
        atol=1.0e-14,
    )


def test_annular_cache_is_initially_empty(transform):
    """Tests that initialization does not allocate annular kernels."""
    assert not transform._annular_kernels


@pytest.mark.parametrize("order", [0, 2])
def test_annular_kernel_is_reused(transform, order):
    """Tests that different spectra reuse the same annular kernel."""
    k = transform.k[order]
    pk = 1.0 / (1.0 + k**2)
    edges = np.array([1.0, 2.0, 4.0, 8.0])

    _, first = transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
        r_bins=edges,
    )

    kernel = transform._annular_kernels[order][1]

    _, second = transform.projected_covariance(
        k_pk=k,
        pk1=2.0 * pk,
        pk2=pk,
        order=order,
        r_bins=edges.copy(),
    )

    assert transform._annular_kernels[order][1] is kernel

    np.testing.assert_allclose(
        second,
        2.0 * first,
        rtol=1.0e-12,
        atol=1.0e-14,
    )

    assert not transform.j


@pytest.mark.parametrize("order", [0, 2])
def test_annular_cache_replaces_previous_binning(transform, order):
    """Tests that changing radial bins replaces the previous cached kernel."""
    first_edges = np.array([1.0, 2.0, 4.0, 8.0])
    second_edges = np.array([1.0, 3.0, 8.0])

    first = transform._get_annular_kernel(order, first_edges)
    second = transform._get_annular_kernel(order, second_edges)

    assert second is not first
    assert set(transform._annular_kernels) == {order}
    assert second.shape == (2, transform.k[order].size)

    cached_edges, cached_kernel = transform._annular_kernels[order]

    np.testing.assert_array_equal(cached_edges, second_edges)
    assert cached_kernel is second

    reconstructed = transform._get_annular_kernel(order, first_edges)

    assert reconstructed is not first
    np.testing.assert_array_equal(reconstructed, first)


@pytest.mark.parametrize("order", [0, 2])
def test_annular_cache_copies_input_edges(transform, order):
    """Tests that modifying caller-owned edges cannot corrupt cached bins."""
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    original_edges = edges.copy()

    first = transform._get_annular_kernel(order, edges)

    edges[1] = 2.5

    cached_edges = transform._annular_kernels[order][0]

    np.testing.assert_array_equal(cached_edges, original_edges)
    assert not np.shares_memory(cached_edges, edges)

    second = transform._get_annular_kernel(order, edges)

    assert second is not first
    assert not np.array_equal(first, second)


def test_annular_cache_separates_bessel_orders(transform):
    """Tests that each Bessel order retains its own annular kernel."""
    edges = np.array([1.0, 2.0, 4.0, 8.0])

    kernel_0 = transform._get_annular_kernel(0, edges)
    kernel_2 = transform._get_annular_kernel(2, edges)

    assert set(transform._annular_kernels) == {0, 2}

    assert transform._get_annular_kernel(0, edges) is kernel_0
    assert transform._get_annular_kernel(2, edges) is kernel_2


@pytest.mark.parametrize("order", [0, 2])
def test_grid_rebuild_invalidates_kernel_caches(transform, order):
    """Tests that rebuilding a grid invalidates its cached kernels."""
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    other_order = 2 if order == 0 else 0

    old_annular = transform._get_annular_kernel(order, edges)
    other_annular = transform._get_annular_kernel(other_order, edges)

    k = transform.k[order]

    transform.projected_correlation(
        radial_input=k,
        spectrum=np.ones_like(k),
        order=order,
    )

    old_pointwise = transform.j[order]

    transform.k_max *= 1.1
    transform._build_grid(order)

    assert order not in transform._annular_kernels
    assert order not in transform.j

    if isinstance(transform, HankelMatrixDirect):
        assert order not in transform.j_t

    assert transform._annular_kernels[other_order][1] is other_annular

    new_annular = transform._get_annular_kernel(order, edges)
    new_pointwise = transform._get_pointwise_kernel(order)

    assert new_annular is not old_annular
    assert new_pointwise is not old_pointwise

    assert new_annular.shape == (3, transform.k[order].size)

    np.testing.assert_array_equal(
        new_pointwise,
        jv(order, np.outer(transform.r[order], transform.k[order])),
    )


@pytest.mark.parametrize("order", [0, 2])
def test_unbinned_projection_preserves_annular_cache(transform, order):
    """Tests that pointwise projections leave annular kernels unchanged."""
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    kernel = transform._get_annular_kernel(order, edges)

    k = transform.k[order]
    pk = np.exp(-0.5 * k**2)

    transform.projected_covariance(
        k_pk=k,
        pk1=pk,
        pk2=pk,
        order=order,
    )

    assert transform._annular_kernels[order][1] is kernel
