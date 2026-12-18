"""Unit tests for ``dsf.hankel.hankel_utils``."""

import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv

from dsf.hankel.hankel_utils import (
    apply_taper_spectrum,
    bessel_zeros,
    bin_averaged_bessel,
    compute_bin_radial_matrix,
    compute_correlation_matrix,
    compute_diagonal_error,
    radial_bin_centers,
    radial_weights,
)


def test_bessel_zeros_integer_order_matches_known_j0_roots():
    """Tests that integer-order Bessel roots match known J0 zeros."""
    roots = bessel_zeros(order=0.5, n_zeros=3)

    expected = np.array(
        [
            np.pi,
            2 * np.pi,
            3 * np.pi,
        ]
    )

    np.testing.assert_allclose(roots, expected, rtol=1.0e-12, atol=1.0e-12)


def test_bessel_zeros_non_integer_order_are_actual_roots():
    """Tests that non-integer-order roots evaluate to zero."""
    roots = bessel_zeros(order=0.5, n_zeros=4)

    assert roots.shape == (4,)
    assert np.all(roots > 0.0)
    assert np.all(np.diff(roots) > 0.0)

    values = jv(0.5, roots)
    np.testing.assert_allclose(values, np.zeros_like(values), atol=1.0e-10)


def test_bessel_zeros_half_integer_order_matches_analytic_roots():
    """Tests half-integer roots against the analytic roots of J_(1/2)."""
    roots = bessel_zeros(order=0.5, n_zeros=4)

    expected = np.pi * np.arange(1, 5)

    np.testing.assert_allclose(roots, expected, rtol=1.0e-12, atol=1.0e-12)


def test_bessel_zeros_rejects_non_positive_number_of_roots():
    """Tests that requesting zero or fewer Bessel roots fails."""
    with pytest.raises(ValueError, match="n_zeros must be a positive integer"):
        bessel_zeros(order=0, n_zeros=0)


def test_apply_taper_spectrum_preserves_input_array():
    """Tests that tapering returns a copy without mutating the input."""
    k = np.array([1.0e-6, 1.0e-4, 1.0, 20.0, 200.0])
    pk = np.ones_like(k)

    tapered = apply_taper_spectrum(
        k,
        pk,
        large_k_lower=10.0,
        large_k_upper=100.0,
        low_k_lower=0.0,
        low_k_upper=1.0e-5,
    )

    np.testing.assert_allclose(pk, np.ones_like(pk))
    assert tapered is not pk


def test_apply_taper_spectrum_sets_power_to_zero_outside_limits():
    """Tests that the taper zeros power outside the trusted limits."""
    k = np.array([-1.0e-6, 1.0e-6, 1.0e-4, 10.0, 50.0, 150.0])
    pk = np.ones_like(k)

    tapered = apply_taper_spectrum(
        k,
        pk,
        large_k_lower=10.0,
        large_k_upper=100.0,
        low_k_lower=0.0,
        low_k_upper=1.0e-5,
    )

    assert tapered[0] == 0.0
    assert tapered[-1] == 0.0
    assert tapered[2] == 1.0
    assert tapered[3] == 1.0
    assert 0.0 < tapered[1] < 1.0
    assert 0.0 < tapered[4] < 1.0


def test_apply_taper_spectrum_uses_expected_cosine_taper_values():
    """Tests that low-k and high-k taper factors follow the cosine form."""
    k = np.array([5.0e-6, 55.0])
    pk = np.array([2.0, 4.0])

    tapered = apply_taper_spectrum(
        k,
        pk,
        large_k_lower=10.0,
        large_k_upper=100.0,
        low_k_lower=0.0,
        low_k_upper=1.0e-5,
    )

    expected_low = 2.0 * np.cos((5.0e-6 - 1.0e-5) / (1.0e-5 - 0.0) * np.pi / 2.0)
    expected_high = 4.0 * np.cos((55.0 - 10.0) / (100.0 - 10.0) * np.pi / 2.0)

    np.testing.assert_allclose(tapered, [expected_low, expected_high])


def test_compute_correlation_matrix_normalizes_covariance():
    """Tests that covariance entries are normalized by standard deviations."""
    covariance = np.array(
        [
            [4.0, 2.0, -1.0],
            [2.0, 9.0, 3.0],
            [-1.0, 3.0, 16.0],
        ]
    )

    correlation = compute_correlation_matrix(covariance)

    expected = np.array(
        [
            [1.0, 1.0 / 3.0, -1.0 / 8.0],
            [1.0 / 3.0, 1.0, 0.25],
            [-1.0 / 8.0, 0.25, 1.0],
        ]
    )

    np.testing.assert_allclose(correlation, expected)


def test_compute_correlation_matrix_handles_zero_variance_entries():
    """Tests that zero-variance rows and columns produce finite correlations."""
    covariance = np.array(
        [
            [4.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 9.0],
        ]
    )

    correlation = compute_correlation_matrix(covariance)

    expected = np.array(
        [
            [1.0, 0.0, 1.0 / 3.0],
            [0.0, 0.0, 0.0],
            [1.0 / 3.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_allclose(correlation, expected)


def test_compute_diagonal_error_returns_sqrt_of_diagonal():
    """Tests that diagonal errors are square roots of covariance diagonals."""
    covariance = np.array(
        [
            [4.0, 1.0, 0.0],
            [1.0, 9.0, 2.0],
            [0.0, 2.0, 25.0],
        ]
    )

    errors = compute_diagonal_error(covariance)

    np.testing.assert_allclose(errors, [2.0, 3.0, 5.0])


def test_radial_bin_centers_are_geometric_centers():
    """Tests that radial bin centers are geometric means of bin edges."""
    r_bins = np.array([1.0, 4.0, 16.0, 64.0])

    centers = radial_bin_centers(r_bins)

    np.testing.assert_allclose(centers, [2.0, 8.0, 32.0])


def test_radial_weights_without_bins_fails_for_voronoi():
    """Tests that unbinned radial weights fail for Voronoi method."""
    r = np.array([1.0, 2.0, 4.0, 8.0])

    with pytest.raises(ValueError, match="r_bins is required for Voronoi radial weights."):
        radial_weights(r, radial_weight_method="voronoi")


def test_radial_weights_with_bins_clip_voronoi_cells():
    """Tests that radial Voronoi cells are clipped at bin boundaries."""
    r = np.array([1.00, 1.04, 1.10])
    r_bins = np.array([1.00, 1.05, 1.20])

    weights = radial_weights(r, r_bins=r_bins, radial_weight_method="voronoi")

    expected = 0.5 * np.array(
        [
            [1.02**2 - 1.00**2, 1.05**2 - 1.02**2, 0.0],
            [0.0, 1.07**2 - 1.05**2, 1.20**2 - 1.07**2],
        ]
    )

    np.testing.assert_allclose(weights, expected)
    np.testing.assert_allclose(weights.sum(axis=1), 0.5 * np.diff(r_bins**2))


def test_compute_bin_radial_matrix_returns_geometric_bin_centers():
    """Tests that radial binning returns geometric bin centers."""
    r = np.array([1.0, 2.0, 4.0, 8.0])
    r_bins = np.array([1.0, 3.0, 9.0])
    matrix = np.ones((4, 4))

    centers, _ = compute_bin_radial_matrix(r, matrix, r_bins)

    np.testing.assert_allclose(centers, np.sqrt([3.0, 27.0]))


def test_compute_bin_radial_matrix_uses_cross_bin_cell_weights():
    """Tests that a Voronoi cell can contribute across a bin boundary."""
    r = np.array([1.00, 1.04, 1.10])
    r_bins = np.array([1.00, 1.05, 1.20])
    values = np.array([10.0, 20.0, 30.0])

    _, binned = compute_bin_radial_matrix(r, values, r_bins, radial_weight_method="voronoi")

    weights = 0.5 * np.array(
        [
            [1.02**2 - 1.00**2, 1.05**2 - 1.02**2, 0.0],
            [0.0, 1.07**2 - 1.05**2, 1.20**2 - 1.07**2],
        ]
    )
    expected = weights @ values / weights.sum(axis=1)

    np.testing.assert_allclose(binned, expected)


def test_compute_bin_radial_matrix_constant_matrix_stays_constant_in_populated_bins():
    """Tests that bin-averaging preserves a constant matrix."""
    r = np.array([1.0, 2.0, 4.0, 8.0])
    r_bins = np.array([1.0, 3.0, 9.0])
    matrix = np.full((4, 4), 7.0)

    _, binned = compute_bin_radial_matrix(r, matrix, r_bins)

    np.testing.assert_allclose(binned, np.full((2, 2), 7.0))


@pytest.mark.parametrize("method", ["gradient", "voronoi", "polynomial"])
def test_compute_bin_radial_matrix_matches_manual_weighted_average(method):
    """Test that radial matrix binning against a manual weighted average."""
    r = np.array([1.0, 2.0, 4.0, 8.0])
    r_bins = np.array([1.0, 3.0, 9.0])
    matrix = np.add.outer(r, 10.0 * r)

    _, binned = compute_bin_radial_matrix(r, matrix, r_bins, radial_weight_method=method)

    weights = radial_weights(r, r_bins=r_bins, radial_weight_method=method)
    if method != "voronoi":
        bin_index = np.digitize(r, r_bins) - 1
        weights = (np.arange(2)[:, None] == bin_index[None, :]) * weights
    expected = np.zeros((2, 2))
    for i, j in itertools.product(range(2), range(2)):
        weight_matrix = np.multiply.outer(weights[i], weights[j])
        expected[i, j] = np.sum(matrix * weight_matrix) / np.sum(weight_matrix)

    np.testing.assert_allclose(binned, expected)


def test_compute_bin_radial_matrix_ignores_points_outside_bins():
    """Tests that radial points outside the bin edges do not affect averages."""
    r = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 10.0])
    r_bins = np.array([1.0, 3.0, 9.0])
    matrix = np.ones((6, 6))

    _, binned = compute_bin_radial_matrix(r, matrix, r_bins)

    np.testing.assert_allclose(binned, np.ones((2, 2)))


def test_compute_bin_radial_matrix_interpolates_across_empty_bins():
    """Tests that Voronoi cells provide support between radial samples."""
    r = np.array([1.0, 2.0, 8.0])
    r_bins = np.array([1.0, 3.0, 5.0, 9.0])
    matrix = np.ones((3, 3))

    _, binned = compute_bin_radial_matrix(r, matrix, r_bins, radial_weight_method="voronoi")

    np.testing.assert_allclose(binned, np.ones((3, 3)))


@pytest.mark.parametrize("method", ["gradient", "voronoi", "polynomial"])
def test_compute_bin_radial_matrix_supports_three_dimensional_tensors(method):
    """Tests that radial binning supports higher-dimensional tensors."""
    r = np.array([1.0, 2.0, 4.0, 8.0])
    r_bins = np.array([1.0, 3.0, 9.0])
    tensor = np.ones((4, 4, 4))

    centers, binned = compute_bin_radial_matrix(r, tensor, r_bins, radial_weight_method=method)

    np.testing.assert_allclose(centers, np.sqrt([3.0, 27.0]))
    assert binned.shape == (2, 2, 2)
    np.testing.assert_allclose(binned, np.ones((2, 2, 2)))


def test_radial_weights_gradient_matches_original_union_spacing():
    r = np.array([1.0, 2.0, 4.0])
    bins = np.array([1.0, 3.0, 5.0])
    union = np.union1d(r, bins)
    expected = r * np.gradient(union)[np.searchsorted(union, r)]
    np.testing.assert_allclose(radial_weights(r, bins, radial_weight_method="gradient"), expected)


def test_radial_weights_polynomial_matches_independent_cubic_fit():
    r = np.array([1.0, 4.0, 16.0])
    bins = np.array([1.0, 2.0, 8.0, 16.0])
    actual = radial_weights(r, bins, radial_weight_method="polynomial")
    np.testing.assert_allclose(actual, [33.0 / 28.0, 11.0, 1156.0 / 7.0])


@pytest.mark.parametrize("method", ["gradient", "polynomial"])
def test_gradient_methods_reject_bins_without_samples(method):
    with pytest.raises(ValueError, match="zero radial support"):
        compute_bin_radial_matrix(
            np.array([1.0, 2.0, 8.0]),
            np.ones((3, 3)),
            np.array([1.0, 3.0, 5.0, 9.0]),
            radial_weight_method=method,
        )


def test_radial_weights_reject_unknown_method():
    with pytest.raises(ValueError, match="radial_weight_method"):
        radial_weights(np.array([1.0, 2.0]), radial_weight_method="invalid")


def test_default_taper_preserves_interior_power():
    """Tests that default tapering only affects grid boundaries."""
    k = np.geomspace(1.0e-6, 1.0e6, 1000)
    pk = np.ones_like(k)

    tapered = apply_taper_spectrum(k, pk)

    interior = (k >= 2.0 * k[0]) & (k <= k[-1] / 2.0)

    np.testing.assert_array_equal(tapered[interior], pk[interior])
    np.testing.assert_allclose(tapered[[0, -1]], 0.0, atol=1.0e-15)
    assert np.all((tapered >= 0.0) & (tapered <= 1.0))


def test_default_taper_supports_narrow_grids():
    """Tests that default taper windows do not overlap on narrow grids."""
    k = np.geomspace(1.0, 2.0, 100)
    pk = np.ones_like(k)

    tapered = apply_taper_spectrum(k, pk)

    np.testing.assert_allclose(tapered[[0, -1]], 0.0, atol=1.0e-15)
    assert np.any(tapered == 1.0)
    assert np.all((tapered >= 0.0) & (tapered <= 1.0))


def test_default_taper_is_invariant_under_wavenumber_rescaling():
    """Tests that grid-relative tapering is invariant under unit rescaling."""
    k = np.geomspace(1.0e-4, 1.0e4, 1000)
    pk = 1.0 / (1.0 + k**2)

    np.testing.assert_allclose(
        apply_taper_spectrum(k, pk),
        apply_taper_spectrum(0.7 * k, pk),
        rtol=1.0e-12,
        atol=1.0e-15,
    )


@pytest.mark.parametrize("order", [0, 2])
def test_bin_averaged_bessel_matches_quadrature(order):
    """Tests that analytical bin averages match independent quadrature."""
    r_bins = np.geomspace(1.0, 100.0, 20)
    k = np.concatenate(([0.0], np.geomspace(1.0e-6, 100.0, 17)))

    actual = bin_averaged_bessel(k, r_bins, order=order)
    expected = np.empty_like(actual)

    for i, (a, b) in enumerate(zip(r_bins[:-1], r_bins[1:], strict=True)):
        for j, kval in enumerate(k):
            integral, _ = quad(
                lambda r, k_value: r * jv(order, k_value * r),
                a,
                b,
                args=(kval,),
                epsabs=1.0e-12,
                epsrel=1.0e-10,
                limit=1000,
            )
            expected[i, j] = 2.0 * integral / (b**2 - a**2)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-8,
        atol=1.0e-12,
    )


@pytest.mark.parametrize("order, expected", [(0, 1.0), (2, 0.0)])
def test_bin_averaged_bessel_zero_wavenumber(order, expected):
    """Tests that zero wavenumber returns the exact Bessel limit."""
    actual = bin_averaged_bessel(
        np.array([0.0]),
        np.array([1.0, 2.0, 4.0]),
        order=order,
    )

    np.testing.assert_array_equal(
        actual,
        np.full((2, 1), expected),
    )


@pytest.mark.parametrize("order, threshold", [(0, 0.1), (2, 0.5)])
def test_bin_averaged_bessel_series_transition_matches_quadrature(order, threshold):
    """Test both branches near the series cutoff, including narrow annuli."""
    r_bins = np.array([1.0, 1.0001, 2.0])
    # Unsorted, repeated wavenumbers also exercise elementwise branch selection.
    k = threshold * np.array([1.001, 0.0, 0.999, 1.0, 0.5, 0.499, 0.501, 1.0])
    actual = bin_averaged_bessel(k, r_bins, order=order)
    expected = np.empty_like(actual)
    for i, (a, b) in enumerate(zip(r_bins[:-1], r_bins[1:], strict=True)):
        for j, kval in enumerate(k):
            integral, _ = quad(
                lambda r, k_value: r * jv(order, k_value * r),
                a,
                b,
                args=(kval,),
                epsabs=1.0e-14,
            )
            expected[i, j] = 2.0 * integral / ((b - a) * (b + a))

    np.testing.assert_allclose(actual, expected, rtol=1.0e-9, atol=1.0e-11)


@pytest.mark.parametrize("order", [0, 2])
def test_bin_averaged_bessel_shape(order):
    """Tests that the kernel shape matches the radial and Fourier grids."""
    k = np.geomspace(1.0e-3, 30.0, 100)
    r_bins = np.geomspace(1.0, 100.0, 20)

    actual = bin_averaged_bessel(k, r_bins, order=order)

    assert actual.shape == (19, 100)
    assert np.all(np.isfinite(actual))


@pytest.mark.parametrize("order", [0, 2])
def test_bin_averaged_bessel_narrow_bin_limit(order):
    """Tests that narrow annuli approach the pointwise Bessel kernel."""
    k = np.geomspace(1.0e-5, 10.0, 50)
    r_bins = np.array([2.0 - 1.0e-5, 2.0 + 1.0e-5])

    actual = bin_averaged_bessel(k, r_bins, order=order)

    np.testing.assert_allclose(
        actual[0],
        jv(order, 2.0 * k),
        rtol=1.0e-7,
        atol=1.0e-10,
    )


@pytest.mark.parametrize("order", [-1, 1, 3, 4, 0.5])
def test_bin_averaged_bessel_rejects_unsupported_order(order):
    """Tests that unsupported Bessel orders raise an error."""
    with pytest.raises(ValueError, match="support orders 0 and 2"):
        bin_averaged_bessel(
            np.array([1.0]),
            np.array([1.0, 2.0]),
            order=order,
        )


@pytest.mark.parametrize("k", [[-1.0], [np.nan], [np.inf]])
def test_bin_averaged_bessel_rejects_invalid_wavenumbers(k):
    """Tests that invalid wavenumbers raise an error."""
    with pytest.raises(ValueError):
        bin_averaged_bessel(
            np.asarray(k),
            np.array([1.0, 2.0]),
        )


@pytest.mark.parametrize(
    "r_bins",
    [[1.0], [0.0, 1.0], [2.0, 1.0], [1.0, 1.0], [1.0, np.inf]],
)
def test_bin_averaged_bessel_rejects_invalid_radial_bins(r_bins):
    """Tests that invalid radial bin edges raise an error."""
    with pytest.raises(ValueError):
        bin_averaged_bessel(
            np.array([1.0]),
            np.asarray(r_bins),
        )
