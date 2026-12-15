"""Unit tests for ``dsf.data_vector.projection``."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv

from dsf.data_vector.projection import Projection
from dsf.hankel.transform import HankelTransform


class DummyPk2D:
    """Small callable stand-in for a CCL Pk2D object."""

    def __init__(self):
        """Initialize an empty call log."""
        self.calls = []

    def __call__(self, k, a):
        """Return a Gaussian spectrum while recording inputs."""
        k = np.asarray(k, dtype=float)
        self.calls.append((k.copy(), a))
        return 1.0e12 * a * np.exp(-(k**2))


def test_delta_sigma_stores_pk2d_object():
    """Tests that the projection stores the supplied Pk2D object."""
    pk2d = DummyPk2D()

    projection = Projection(pk2d=pk2d)

    assert projection.pk2d is pk2d


def test_delta_sigma_uses_fftlog_backend():
    """Tests that the projection uses the FFTLog Hankel backend."""
    projection = Projection(pk2d=DummyPk2D())

    assert projection.hankel.backend_name == "fftlog"


@pytest.mark.parametrize(
    ("backend", "settings", "prebuilt"),
    [
        ("matrix_direct", {"k_min": 1e-4, "k_max": 20.0, "orders": (0, 2)}, False),
        ("matrix_direct", {"k_min": 1e-4, "k_max": 20.0}, True),
        ("matrix_zeros", {"r_min": 0.25, "r_max": 4.0, "k_max": 30.0}, False),
        ("levin", {}, False),
        ("levin", {}, True),
    ],
)
def test_radial_projections_use_configured_hankel_backend(backend, settings, prebuilt):
    """Check both order-two projections with alternate Hankel backends."""
    config = {"backend": backend, **settings}
    hankel = HankelTransform(**config) if prebuilt else config
    k = np.geomspace(1e-3, 15.0, 512)
    projection = Projection(pk2d=DummyPk2D(), k=k, hankel=hankel)

    assert projection.hankel.backend_name == backend
    if backend.startswith("matrix_"):
        assert projection.hankel.backend.available_orders() == settings.get(
            "orders", (0, 2) if prebuilt else (2,)
        )
    if prebuilt:
        assert projection.hankel is hankel
    else:
        assert hankel == {"backend": backend, **settings}

    r = np.array([0.5, 1.0, 2.0])
    x = r**2 / 4.0
    expected = (1.0 - (1.0 + x) * np.exp(-x)) / (np.pi * r**2)
    np.testing.assert_allclose(projection.delta_sigma({"h": 1.0}, r, 1.0), expected, rtol=5e-3)
    intrinsic = projection.projected_galaxy_intrinsic({"h": 1.0}, r, 1.0)
    np.testing.assert_allclose(intrinsic / 1e12, expected, rtol=5e-3)


@pytest.mark.parametrize("prebuilt", [False, True])
def test_matrix_projection_requires_order_two(prebuilt):
    """Report a missing order when constructing the projection."""
    config = {"backend": "matrix_direct", "orders": (0,), "n_r": 8, "n_k": 8}
    hankel = HankelTransform(**config) if prebuilt else config

    with pytest.raises(ValueError, match="requires a Hankel transform with order 2"):
        Projection(pk2d=DummyPk2D(), hankel=hankel)


def test_matrix_projection_samples_spectrum_outside_supplied_grid():
    """Recover the broad-grid result when the input covers only part of the backend grid."""
    hankel = HankelTransform(backend="matrix_direct", orders=(2,), k_min=1e-4, k_max=20.0, n_k=128)
    k = hankel.backend.k[2]
    full = Projection(pk2d=DummyPk2D(), k=k, hankel=hankel)
    narrow = Projection(pk2d=DummyPk2D(), k=k[80:90], hankel=hankel)

    r = np.array([0.5, 1.0, 2.0])
    np.testing.assert_array_equal(narrow.k, k)
    np.testing.assert_array_equal(
        narrow.delta_sigma({"h": 1.0}, r, 1.0), full.delta_sigma({"h": 1.0}, r, 1.0)
    )


@pytest.mark.parametrize(
    ("k_min", "k_max", "n_k"),
    [
        (1.0e-3, 1.0e3, 100),
        (1.0e-4, 1.0e4, 250),
        (1.0e-6, 1.0e6, 5000),
    ],
)
def test_delta_sigma_configures_wavenumber_grid(k_min, k_max, n_k):
    """Tests that the requested logarithmic wavenumber grid is constructed."""
    k = np.geomspace(k_min, k_max, n_k)
    projection = Projection(
        pk2d=DummyPk2D(),
        k=k,
    )

    assert projection.k.shape == (n_k,)
    np.testing.assert_allclose(projection.k[0], k_min)
    np.testing.assert_allclose(projection.k[-1], k_max)
    np.testing.assert_allclose(
        np.diff(np.log(projection.k)),
        np.log(k_max / k_min) / (n_k - 1),
    )


@pytest.mark.parametrize(
    ("k_min", "k_max"),
    [
        (0.0, 10.0),
        (-1.0, 10.0),
        (10.0, 1.0),
        (1.0, 1.0),
        (np.nan, 10.0),
        (1.0, np.inf),
    ],
)
def test_delta_sigma_rejects_invalid_wavenumber_bounds(k_min, k_max):
    """Tests that invalid wavenumber bounds raise a ValueError."""
    k = np.array([k_min, k_max], dtype=float)
    with pytest.raises(ValueError):
        Projection(pk2d=DummyPk2D(), k=k)


def test_delta_sigma_rejects_invalid_grid_size():
    """Tests that the wavenumber grid requires at least two samples."""
    k = np.array([1.0])
    with pytest.raises(ValueError, match="k must contain at least 2 values."):
        Projection(pk2d=DummyPk2D(), k=k)


def test_delta_sigma_forwards_wavenumbers_and_scale_factor():
    """Tests that the stored Pk2D receives the configured grid and scale factor."""
    pk2d = DummyPk2D()
    k = np.geomspace(1.0e-3, 1.0e3, 256)
    projection = Projection(pk2d=pk2d, k=k)

    projection.delta_sigma(cosmo={"h": 1.0}, r=np.array([0.5, 1.0]), a=0.7)

    called_k, called_a = pk2d.calls[-1]

    np.testing.assert_array_equal(called_k, projection.k)
    assert called_k.dtype == float
    assert called_a == 0.7


def test_delta_sigma_returns_expected_shape():
    """Tests that the projected profile matches the requested radial grid."""
    k = np.geomspace(1.0e-6, 1.0e6, 1024)
    projection = Projection(pk2d=DummyPk2D(), k=k)
    r = np.geomspace(0.1, 10.0, 20)

    result = projection.delta_sigma(cosmo={"h": 1.0}, r=r, a=0.8)

    assert result.shape == r.shape
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("a", [0.25, 0.5, 1.0])
def test_delta_sigma_scales_with_pk2d_amplitude(a):
    """Tests that the projected profile scales linearly with the input spectrum."""
    k = np.geomspace(1.0e-6, 1.0e6, 1024)
    projection = Projection(pk2d=DummyPk2D(), k=k)
    r = np.geomspace(0.1, 10.0, 20)

    reference = projection.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)
    result = projection.delta_sigma(cosmo={"h": 1.0}, r=r, a=a)

    np.testing.assert_allclose(result, a * reference, rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.parametrize(
    "r",
    [
        np.array([0.0, 1.0]),
        np.array([-1.0, 1.0]),
        np.array([np.nan, 1.0]),
        np.array([np.inf, 1.0]),
    ],
)
def test_delta_sigma_rejects_invalid_radii(r):
    """Tests that projected radii must be positive and finite."""
    projection = Projection(pk2d=DummyPk2D())

    with pytest.raises(ValueError):
        projection.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)


@pytest.mark.parametrize("a", [-0.5, 0.0, 1.5, np.nan])
def test_delta_sigma_rejects_invalid_scale_factor(a):
    """Tests that the scale factor must lie in the valid range."""
    projection = Projection(pk2d=DummyPk2D())

    with pytest.raises(ValueError):
        projection.delta_sigma(cosmo={"h": 1.0}, r=np.array([1.0, 2.0]), a=a)


def test_delta_sigma_matches_direct_hankel_integration():
    r"""Tests the FFTLog projection against direct numerical integration.

    For a Gaussian Fourier-space profile,

    .. math::

        P(k) = \exp(-k^2),

    the excess surface density is

    .. math::

        \Delta\Sigma(R) =
        \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
        P(k) J_2(kR).

    The reference is evaluated independently using adaptive quadrature.
    """
    k = np.geomspace(1.0e-4, 1.0e3, 4096)
    projection = Projection(pk2d=DummyPk2D(), k=k)

    r = np.geomspace(0.5, 5.0, 10)
    result = projection.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)

    expected = np.array(
        [
            quad(
                lambda k, radius=radius: k * np.exp(-(k**2)) * jv(2, k * radius) / (2.0 * np.pi),
                0.0,
                20.0,
                args=(),
                epsabs=1.0e-11,
                epsrel=1.0e-11,
            )[0]
            for radius in r
        ]
    )

    np.testing.assert_allclose(result, expected, rtol=1.0e-2, atol=1.0e-6)


def test_delta_sigma_matches_analytic_gaussian_transform():
    r"""Tests the FFTLog projection against the analytic Gaussian transform.

    For a Gaussian Fourier-space profile,

    .. math::

        P(k) = \exp(-\alpha k^2),

    the second-order Hankel transform is

    .. math::

        \Delta\Sigma(R) =
        \frac{1}{\pi R^2}
        \left[
            1 -
            \left(1 + \frac{R^2}{4\alpha}\right)
            \exp\left(-\frac{R^2}{4\alpha}\right)
        \right].
    """
    alpha = 1.0

    def gaussian_pk(k, a):
        """Evaluate the Gaussian Fourier-space profile."""
        return 1.0e12 * a * np.exp(-alpha * np.asarray(k, dtype=float) ** 2)

    k = np.geomspace(1.0e-6, 1.0e6, 4096)
    projection = Projection(pk2d=gaussian_pk, k=k)

    r = np.geomspace(0.5, 5.0, 20)
    result = projection.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)

    x = r**2 / (4.0 * alpha)
    expected = (1.0 - (1.0 + x) * np.exp(-x)) / (np.pi * r**2)

    np.testing.assert_allclose(result, expected, rtol=1.0e-2, atol=1.0e-6)


def test_delta_sigma_is_linear_in_input_spectrum():
    """Tests that the Hankel projection is linear under spectrum addition."""

    def first_pk(k, a):
        """Return the first Gaussian spectrum."""
        return 1.0e12 * a * np.exp(-(np.asarray(k, dtype=float) ** 2))

    def second_pk(k, a):
        """Return the second Gaussian spectrum."""
        return 1.0e12 * a * np.exp(-0.5 * np.asarray(k, dtype=float) ** 2)

    def combined_pk(k, a):
        """Return the sum of both spectra."""
        return first_pk(k, a) + second_pk(k, a)

    k = np.geomspace(1.0e-4, 1.0e3, 2048)

    first = Projection(pk2d=first_pk, k=k)
    second = Projection(pk2d=second_pk, k=k)
    combined = Projection(pk2d=combined_pk, k=k)

    r = np.geomspace(0.5, 5.0, 20)

    result_first = first.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)
    result_second = second.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)
    result_combined = combined.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)

    np.testing.assert_allclose(
        result_combined,
        result_first + result_second,
        rtol=1.0e-8,
        atol=1.0e-10,
    )


def test_delta_sigma_preserves_radius_order():
    """Tests that the projection preserves the ordering of requested radii."""
    k = np.geomspace(1.0e-4, 1.0e3, 2048)
    projection = Projection(pk2d=DummyPk2D(), k=k)

    r_sorted = np.array([0.5, 1.0, 2.0, 5.0])
    r_unsorted = np.array([5.0, 0.5, 2.0, 1.0])

    sorted_result = projection.delta_sigma(cosmo={"h": 1.0}, r=r_sorted, a=1.0)
    unsorted_result = projection.delta_sigma(cosmo={"h": 1.0}, r=r_unsorted, a=1.0)

    expected = sorted_result[[3, 0, 2, 1]]

    np.testing.assert_allclose(unsorted_result, expected, rtol=1.0e-10)


def test_delta_sigma_is_independent_of_model_h_at_fixed_reference_h():
    """Tests that fixed reference units do not depend on the model h."""
    k = np.geomspace(1.0e-6, 1.0e6, 1024)
    projection = Projection(pk2d=DummyPk2D(), k=k)
    r = np.geomspace(0.5, 5.0, 10)

    first = projection.delta_sigma(cosmo={"h": 0.6}, r=r, a=0.7, h_ref=0.7)
    second = projection.delta_sigma(cosmo={"h": 0.8}, r=r, a=0.7, h_ref=0.7)

    np.testing.assert_allclose(first, second, rtol=1.0e-12)


def test_delta_sigma_converges_with_wavenumber_resolution():
    """Tests numerical stability as the FFTLog wavenumber grid is refined."""
    r = np.geomspace(0.5, 5.0, 20)

    k_coarse = np.geomspace(1.0e-4, 1.0e3, 2048)
    coarse = Projection(pk2d=DummyPk2D(), k=k_coarse)

    k_fine = np.geomspace(1.0e-4, 1.0e3, 4096)
    fine = Projection(pk2d=DummyPk2D(), k=k_fine)

    coarse_result = coarse.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)
    fine_result = fine.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)

    np.testing.assert_allclose(
        coarse_result,
        fine_result,
        rtol=1.0e-2,
        atol=1.0e-6,
    )

    coarse_result = coarse.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)
    fine_result = fine.delta_sigma(cosmo={"h": 1.0}, r=r, a=1.0)

    np.testing.assert_allclose(
        coarse_result,
        fine_result,
        rtol=1.0e-2,
        atol=1.0e-6,
    )


def test_delta_sigma_suppresses_fftlog_ringing():
    """Tests that FFTLog boundary tapering stabilizes the projected profile."""

    def power_spectrum(k, a):
        """Return a smooth spectrum with extended power-law tails."""
        k = np.asarray(k, dtype=float)
        return 1.0e12 * a / (1.0 + k**2)

    r = np.geomspace(0.2, 30.0, 24)
    k_ref = np.geomspace(1.0e-6, 1.0e6, 5000)

    reference = Projection(pk2d=power_spectrum, k=k_ref)

    k_comp = np.geomspace(1.0e-4, 1.0e4, 5000)
    comparison = Projection(pk2d=power_spectrum, k=k_comp)

    reference_result = reference.delta_sigma(cosmo={"h": 1.0}, r=r, a=0.7)
    comparison_result = comparison.delta_sigma(cosmo={"h": 1.0}, r=r, a=0.7)

    assert np.all(np.isfinite(reference_result))
    assert np.all(np.isfinite(comparison_result))

    np.testing.assert_allclose(
        comparison_result,
        reference_result,
        rtol=1.0e-3,
        atol=1.0e-8,
    )


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_projection_matches_analytic_gaussian_in_reference_units(h_ref):
    """Tests that the Gaussian projection has the correct reference units."""
    projection = Projection(
        pk2d=DummyPk2D(),
        k=np.geomspace(1.0e-6, 1.0e6, 4096),
    )

    r = np.geomspace(0.5, 5.0, 20)

    actual = projection.delta_sigma(
        cosmo={"h": 0.7},
        r=r,
        a=1.0,
        h_ref=h_ref,
    )

    r_native = r / h_ref
    x = r_native**2 / 4.0

    expected = (1.0 - (1.0 + x) * np.exp(-x)) / (np.pi * r_native**2 * h_ref)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-2,
        atol=1.0e-8,
    )


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8])
def test_projection_converts_wavenumbers_at_ccl_boundary(h_ref):
    """Tests that native CCL receives wavenumbers in inverse Mpc."""
    pk2d = DummyPk2D()
    k = np.geomspace(1.0e-3, 1.0e3, 256)
    projection = Projection(pk2d=pk2d, k=k)

    projection.delta_sigma(
        cosmo={"h": 0.7},
        r=np.array([1.0, 2.0]),
        a=0.8,
        h_ref=h_ref,
    )

    called_k, called_a = pk2d.calls[-1]

    np.testing.assert_allclose(called_k, h_ref * k)
    np.testing.assert_array_equal(projection.k, k)
    assert called_a == 0.8


@pytest.mark.parametrize("h", [0.5, 0.67, 0.8])
def test_projection_defaults_to_cosmology_h(h):
    """Tests that standalone projection defaults to the cosmology's h."""
    projection = Projection(pk2d=DummyPk2D())
    r = np.array([1.0, 2.0, 5.0])

    default = projection.delta_sigma(cosmo={"h": h}, r=r, a=0.8)

    explicit = projection.delta_sigma(cosmo={"h": h}, r=r, a=0.8, h_ref=h)

    np.testing.assert_array_equal(default, explicit)


@pytest.mark.parametrize("h_ref", [0.0, -0.1, np.nan, np.inf])
def test_projection_rejects_invalid_reference_h(h_ref):
    """Tests that projection rejects invalid reference Hubble parameters."""
    projection = Projection(pk2d=DummyPk2D())

    with pytest.raises(ValueError):
        projection.delta_sigma(
            cosmo={"h": 0.7},
            r=np.array([1.0, 2.0]),
            a=0.8,
            h_ref=h_ref,
        )


def test_projection_disables_taper_by_default():
    """Tests that projection tapering is disabled by default."""
    projection = Projection(pk2d=DummyPk2D())

    assert projection.taper is False
    assert projection.taper_kwargs == {}


def test_projection_copies_taper_configuration():
    """Tests that external changes do not mutate the taper configuration."""
    settings = {
        "large_k_lower": 1000.0,
        "large_k_upper": 10000.0,
    }

    projection = Projection(
        pk2d=DummyPk2D(),
        taper_kwargs=settings,
    )

    settings["large_k_lower"] = 10.0

    assert projection.taper_kwargs["large_k_lower"] == 1000.0


@pytest.mark.parametrize("taper", [True, False])
@pytest.mark.parametrize(
    "method",
    ["delta_sigma", "projected_galaxy_intrinsic"],
)
def test_projection_forwards_taper_configuration(
    monkeypatch,
    taper,
    method,
):
    """Tests that both projection methods forward the taper configuration."""
    settings = {
        "large_k_lower": 1000.0,
        "large_k_upper": 10000.0,
    }

    projection = Projection(
        pk2d=DummyPk2D(),
        taper=taper,
        taper_kwargs=settings,
    )

    calls = []

    def transform(**kwargs):
        """Record the Hankel transform configuration."""
        calls.append(kwargs)
        return kwargs["theta"], np.ones_like(kwargs["theta"])

    monkeypatch.setattr(
        projection.hankel,
        "projected_correlation_interpolated",
        transform,
    )

    getattr(projection, method)(
        cosmo={"h": 1.0},
        r=np.array([0.04, 0.1, 1.0]),
        a=0.8,
    )

    assert len(calls) == 1
    assert calls[0]["taper"] is taper
    assert calls[0]["taper_kwargs"] == settings


def test_extended_taper_preserves_small_scale_signal():
    """Tests that an extended taper preserves the analytic small-scale signal."""
    alpha = 1.0e-4

    def gaussian_pk(k, a):
        """Return a Gaussian spectrum with substantial high-k power."""
        return 1.0e12 * a * np.exp(-alpha * np.asarray(k) ** 2)

    k = np.geomspace(1.0e-6, 1.0e4, 8192)
    r = np.geomspace(0.01, 0.1, 20)

    default = Projection(
        pk2d=gaussian_pk,
        k=k,
    )

    extended = Projection(
        pk2d=gaussian_pk,
        k=k,
        taper=True,
        taper_kwargs={
            "large_k_lower": 1000.0,
            "large_k_upper": 10000.0,
        },
    )

    untapered = Projection(
        pk2d=gaussian_pk,
        k=k,
        taper=False,
    )

    x = r**2 / (4.0 * alpha)

    expected = (1.0 - (1.0 + x) * np.exp(-x)) / (np.pi * r**2)

    default_result = default.delta_sigma(
        cosmo={"h": 1.0},
        r=r,
        a=1.0,
    )

    extended_result = extended.delta_sigma(
        cosmo={"h": 1.0},
        r=r,
        a=1.0,
    )

    untapered_result = untapered.delta_sigma(
        cosmo={"h": 1.0},
        r=r,
        a=1.0,
    )

    np.testing.assert_allclose(
        extended_result,
        expected,
        rtol=1.0e-3,
    )

    np.testing.assert_allclose(
        untapered_result,
        expected,
        rtol=1.0e-3,
    )

    np.testing.assert_allclose(
        default_result,
        expected,
        rtol=1.0e-3,
    )

    np.testing.assert_array_equal(
        default_result,
        untapered_result,
    )
