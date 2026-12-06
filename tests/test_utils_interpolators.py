"""Tests for ``dsf.utils.interpolators.py``."""

from __future__ import annotations

import numpy as np
import pytest

from dsf.utils.interpolators import (
    evaluate_redshift_dependent,
    evaluate_tomographic_parameter,
    interpolate_linear,
    interpolate_loglog,
)

XP_LINEAR = np.array([0.0, 1.0, 2.0])  # monotonic, positive
FP_LINEAR = np.array([0.0, 10.0, 20.0])  # simple linear relationship

XP_LOGLOG = np.array([1.0, 10.0, 100.0])  # strictly increasing, > 0
FP_LOGLOG = np.array([1.0, 10.0, 100.0])  # same values → identity on log‑log scale


def test_interpolate_linear_vectorised():
    """A 1D array of points must be interpolated element-wise."""
    xs = np.array([0.0, 0.25, 1.5, 2.0])
    expected = 10.0 * xs
    result = interpolate_linear(xs, XP_LINEAR, FP_LINEAR)
    assert np.allclose(result, expected)


def test_interpolate_linear_out_of_bounds():
    """Values outside the xp range should trigger a validation error."""
    xs = np.array([-0.1, 2.1])
    with pytest.raises(ValueError):
        interpolate_linear(xs, XP_LINEAR, FP_LINEAR)


def test_interpolate_linear_non_monotonic_xp():
    """xp that is not strictly increasing must raise an error."""
    bad_xp = np.array([0.0, 0.0, 1.0])
    xs = np.array([0.5])
    with pytest.raises(ValueError):
        interpolate_linear(xs, bad_xp, FP_LINEAR)


def test_interpolate_loglog_vectorised():
    """Vectorised version must return a NumPy array of correct values."""
    xs = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
    expected = xs
    result = interpolate_loglog(xs, XP_LOGLOG, FP_LOGLOG)
    assert np.allclose(result, expected)


def test_interpolate_loglog_negative_input():
    """Test that log of a non-positive number is undefined."""
    xs = np.array([-1.0, 0.0, 0.5])
    with pytest.raises(ValueError):
        interpolate_loglog(xs, XP_LOGLOG, FP_LOGLOG)


def test_interpolate_loglog_non_monotonic_xp():
    """Test that xp must be strictly increasing and positive for log-log."""
    bad_xp = np.array([1.0, 1.0, 10.0])
    xs = np.array([5.0])
    with pytest.raises(ValueError):
        interpolate_loglog(xs, bad_xp, FP_LOGLOG)


@pytest.mark.parametrize("name", ["A_IA", "alpha_lens"])
@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0, 2.0])
def test_evaluate_redshift_dependent_scalar(name, value):
    """Tests that scalar parameters are constant across redshift."""
    z = np.linspace(0.0, 2.0, 20)

    actual = evaluate_redshift_dependent(z, value, name=name)

    np.testing.assert_array_equal(
        actual,
        np.full_like(z, value),
    )


@pytest.mark.parametrize("name", ["A_IA", "alpha_lens"])
def test_evaluate_redshift_dependent_interpolation(name):
    """Tests that tabulated parameters are interpolated in redshift."""
    z = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    actual = evaluate_redshift_dependent(
        z,
        ([0.0, 1.0], [-1.0, 3.0]),
        name=name,
    )

    np.testing.assert_allclose(
        actual,
        [-1.0, 0.0, 1.0, 2.0, 3.0],
    )


@pytest.mark.parametrize("name", ["A_IA", "alpha_lens"])
def test_evaluate_redshift_dependent_endpoints(name):
    """Tests that parameters remain constant beyond their tabulated grid."""
    z = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

    actual = evaluate_redshift_dependent(
        z,
        ([0.5, 1.5], [1.0, 3.0]),
        name=name,
    )

    np.testing.assert_allclose(
        actual,
        [1.0, 1.0, 2.0, 3.0, 3.0],
    )


@pytest.mark.parametrize("name", ["A_IA", "alpha_lens"])
@pytest.mark.parametrize(
    "parameter",
    [
        np.nan,
        np.inf,
        -np.inf,
        [1.0, 2.0],
        (),
        ([0.0], [1.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0, 2.0]),
        ([0.0, 0.0], [1.0, 2.0]),
        ([-1.0, 1.0], [1.0, 2.0]),
        ([0.0, np.nan], [1.0, 2.0]),
        ([0.0, 1.0], [1.0, np.inf]),
    ],
)
def test_evaluate_redshift_dependent_invalid_parameter(name, parameter):
    """Tests that invalid redshift-dependent parameters are rejected."""
    with pytest.raises(ValueError, match=name):
        evaluate_redshift_dependent(
            np.array([0.5]),
            parameter,
            name=name,
        )


@pytest.mark.parametrize(
    "z",
    [
        [-0.1, 0.5],
        [0.0, np.nan],
        [0.0, np.inf],
        [],
        [[0.0, 1.0]],
    ],
)
def test_evaluate_redshift_dependent_invalid_redshifts(z):
    """Tests that invalid evaluation redshifts are rejected."""
    with pytest.raises(ValueError):
        evaluate_redshift_dependent(z, 1.0, name="A_IA")


@pytest.mark.parametrize(
    "parameter, expected",
    [
        (1.0, [1.0, 1.0, 1.0]),
        ([0.5, 1.5, 2.5], [1.5, 1.5, 1.5]),
        (np.array([0.5, 1.5, 2.5]), [1.5, 1.5, 1.5]),
        (([0.2, 0.8], [1.0, 3.0]), [1.0, 2.0, 3.0]),
        ({0: 0.5, 2: 1.5, 4: 2.5}, [1.5, 1.5, 1.5]),
        (
            {
                0: ([0.2, 0.8], [0.0, 2.0]),
                2: ([0.2, 0.8], [1.0, 3.0]),
                4: ([0.2, 0.8], [2.0, 4.0]),
            },
            [1.0, 2.0, 3.0],
        ),
        (
            {0: 0.5, 2: ([0.2, 0.8], [1.0, 3.0]), 4: 2.5},
            [1.0, 2.0, 3.0],
        ),
    ],
)
def test_evaluate_tomographic_parameter_accepts_supported_configurations(parameter, expected):
    """Tests that supported tomographic parameter configurations are evaluated correctly."""
    actual = evaluate_tomographic_parameter(
        np.array([0.2, 0.5, 0.8]),
        parameter,
        bin_index=2,
        bin_indices=[0, 2, 4],
        name="A_IA",
    )

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "parameter",
    [
        [1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0],
        [1.0, np.nan, 3.0],
        [1.0, 2.0, np.inf],
        [1.0, None, 3.0],
        {0: 1.0, 2: 2.0},
        {0: 1.0, 2: 2.0, 4: 3.0, 6: 4.0},
        {0: 1.0, 2: np.nan, 4: 3.0},
        (1.0, 2.0),
        ([0.8, 0.2], [1.0, 2.0]),
        ([0.2, 0.8], [1.0]),
        np.nan,
        np.inf,
    ],
)
def test_evaluate_tomographic_parameter_rejects_invalid_configuration(parameter):
    """Tests that invalid tomographic parameter configurations are rejected."""
    with pytest.raises(ValueError):
        evaluate_tomographic_parameter(
            np.array([0.2, 0.5, 0.8]),
            parameter,
            bin_index=2,
            bin_indices=[0, 2, 4],
            name="A_IA",
        )


@pytest.mark.parametrize(
    "bin_index, bin_indices",
    [
        (2, []),
        (2, [0, 2, 2]),
        (3, [0, 2, 4]),
    ],
)
def test_evaluate_tomographic_parameter_rejects_invalid_bin_indices(bin_index, bin_indices):
    """Tests that invalid tomographic bin indices are rejected."""
    with pytest.raises(ValueError):
        evaluate_tomographic_parameter(
            np.array([0.2, 0.5, 0.8]),
            1.0,
            bin_index=bin_index,
            bin_indices=bin_indices,
            name="A_IA",
        )


def test_evaluate_tomographic_parameter_uses_configured_bin_order():
    """Tests that per-bin sequences follow the configured bin ordering."""
    actual = evaluate_tomographic_parameter(
        np.array([0.2, 0.5, 0.8]),
        [1.0, 2.0, 3.0],
        bin_index=0,
        bin_indices=[4, 0, 2],
        name="alpha_lens",
    )

    np.testing.assert_array_equal(actual, [2.0, 2.0, 2.0])


def test_evaluate_tomographic_parameter_preserves_endpoint_values():
    """Tests that tomographic redshift evolution uses constant endpoint continuation."""
    actual = evaluate_tomographic_parameter(
        np.array([0.0, 0.5, 1.0]),
        {0: 1.0, 2: ([0.2, 0.8], [1.0, 3.0])},
        bin_index=2,
        bin_indices=[0, 2],
        name="A_IA",
    )

    np.testing.assert_allclose(actual, [1.0, 2.0, 3.0])
