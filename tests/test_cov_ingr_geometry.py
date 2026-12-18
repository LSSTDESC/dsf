"""Unit tests for ``dsf.covariance.ingredients.geometry``."""

import warnings

import numpy as np
import pytest

from dsf.covariance.ingredients.geometry import (
    _sigma_crit_inv_avg_flat_cosmology,
    _sigma_crit_inv_avg_general_cosmology,
    delta_pi_from_window,
    delta_pi_gg_from_edges,
    delta_pi_gm_factors,
    delta_pi_gm_from_window,
    delta_pi_gm_gg_from_window,
    effective_transverse_comoving_distance,
    gm_lensing_window,
    pi_limits_from_lens_edges,
)
from dsf.utils.geometry import (
    lens_number_density_3d_from_angular_density,
    survey_volume_from_edges,
)

MODULE = "dsf.covariance.ingredients.geometry"


def patch_linear_comoving_distance(monkeypatch, *, factor=1000.0):
    """Patches comoving distance to a linear function of redshift."""
    monkeypatch.setattr(
        f"{MODULE}.comoving_distance_h",
        lambda cosmo, z, *, h_ref=None: factor * np.asarray(z, dtype=float),
    )


@pytest.fixture
def cosmo():
    """Returns a dummy cosmology object."""
    return object()


@pytest.fixture
def redshift_distribution():
    """Returns a small redshift distribution."""
    z = np.asarray([0.0, 0.5, 1.0], dtype=float)
    nz = np.asarray([0.5, 1.0, 0.5], dtype=float)

    return z, nz


@pytest.mark.parametrize("h_ref", [0.67, 1.0])
@pytest.mark.parametrize("batch_size", [1, 4, 256])
def test_sigma_crit_inv_avg_flat_matches_general(h_ref, batch_size):
    """Tests agreement on irregular grids, including source-plane boundaries."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()
    z_source = np.array([0.0, 0.4, 0.9, 1.7])
    z_interp = np.array([0.0, 0.1, 0.4, 0.6, 0.9, 1.2, 1.7, 2.0, 3.0])
    weights = np.array([0.1, 0.2, 0.4, 0.3])
    chi_source = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_source)) * h_ref
    chi_interp = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_interp)) * h_ref

    actual = _sigma_crit_inv_avg_flat_cosmology(
        cosmo, z_interp, z_source, weights, chi_source, chi_interp, h_ref=h_ref
    )
    expected = _sigma_crit_inv_avg_general_cosmology(
        cosmo, z_interp, z_source, weights, h_ref=h_ref, batch_size=batch_size
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("omega_k", [-0.05, 0.05])
def test_sigma_crit_inv_avg_flat_rejects_curved_cosmology(omega_k):
    """Tests rejection of both open and closed cosmologies."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM(Omega_k=omega_k)
    z_interp = np.array([0.0, 0.3, 1.0])
    z_source = np.array([0.0, 0.6, 1.0])
    chi_source = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_source))
    chi_interp = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_interp))

    with pytest.raises(ValueError, match="only valid for a flat cosmology"):
        _sigma_crit_inv_avg_flat_cosmology(
            cosmo,
            z_interp,
            z_source,
            np.ones(3) / 3.0,
            chi_source,
            chi_interp,
            h_ref=1.0,
        )


@pytest.mark.parametrize(
    ("helper", "omega_k"),
    [
        (_sigma_crit_inv_avg_flat_cosmology, 0.0),
        (_sigma_crit_inv_avg_general_cosmology, 0.0),
        (_sigma_crit_inv_avg_general_cosmology, -0.05),
        (_sigma_crit_inv_avg_general_cosmology, 0.05),
    ],
)
def test_sigma_crit_inv_avg_physical_outputs_and_preserves_inputs(helper, omega_k):
    """Tests shape, support, units, and a single-plane CCL reference."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM(Omega_k=omega_k)
    h_ref = 0.8
    z_interp = np.array([0.0, 0.2, 0.7, 1.0, 1.5])
    z_source = np.array([0.0, 0.7, 1.0])
    weights = np.array([0.0, 1.0, 0.0])
    chi_source = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_source)) * h_ref
    chi_interp = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_interp)) * h_ref
    arrays = (z_interp, z_source, weights, chi_source, chi_interp)
    originals = tuple(array.copy() for array in arrays)
    kwargs = {"h_ref": h_ref}
    if helper is _sigma_crit_inv_avg_flat_cosmology:
        kwargs.update(chi_source=chi_source, chi_interp=chi_interp)
    else:
        kwargs["batch_size"] = 2

    with np.errstate(divide="raise", invalid="raise"):
        actual = helper(cosmo, z_interp, z_source, weights, **kwargs)
        zero_weight_average = helper(cosmo, z_interp, z_source, np.zeros(3), **kwargs)
        scaled_average = helper(cosmo, z_interp, z_source, 2.0 * weights, **kwargs)

    assert actual.shape == z_interp.shape
    assert np.issubdtype(actual.dtype, np.floating)
    assert np.all(np.isfinite(actual))
    assert np.all(actual >= 0.0)
    np.testing.assert_array_equal(actual[[0, 2, 3, 4]], np.zeros(4))
    np.testing.assert_array_equal(zero_weight_average, np.zeros_like(z_interp))
    np.testing.assert_allclose(scaled_average, 2.0 * actual, rtol=1e-12, atol=1e-15)

    a_lens = 1.0 / 1.2
    expected = (
        1e12 * h_ref / (a_lens**2 * ccl.sigma_critical(cosmo, a_lens=a_lens, a_source=1.0 / 1.7))
    )
    assert actual[1] == pytest.approx(float(expected), rel=1e-12, abs=1e-15)
    for array, original in zip(arrays, originals, strict=True):
        np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize("omega_k", [-0.1, -0.01, 0.0, 0.01, 0.1])
def test_effective_transverse_comoving_distance_integrates_distance_weighted_nz(
    redshift_distribution,
    omega_k,
):
    """Tests that effective distance averages transverse comoving distances."""
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        Omega_k=omega_k,
        transfer_function="eisenstein_hu",
    )

    z, nz = redshift_distribution
    a = 1.0 / (1.0 + z)

    dm = ccl.comoving_angular_distance(cosmo, a) * cosmo["h"]
    expected = np.trapezoid(dm * nz, z) / np.trapezoid(nz, z)

    actual = effective_transverse_comoving_distance(cosmo, z, nz)

    assert actual == pytest.approx(expected, rel=1e-12)


def test_delta_pi_gg_from_edges_returns_comoving_width(monkeypatch, cosmo):
    """Tests that gg line-of-sight width is the distance difference."""
    patch_linear_comoving_distance(monkeypatch)

    delta_pi = delta_pi_gg_from_edges(
        cosmo,
        z_min=0.2,
        z_max=0.5,
    )

    assert delta_pi == pytest.approx(300.0)


@pytest.mark.parametrize(
    ("squared", "expected"),
    [
        (False, np.trapezoid([1.0, 2.0, 3.0], [0.0, 1.0, 2.0])),
        (True, np.trapezoid([1.0, 4.0, 9.0], [0.0, 1.0, 2.0])),
    ],
)
def test_delta_pi_from_window_integrates_window_or_squared_window(
    squared,
    expected,
):
    """Tests that delta-pi integrates either window or window squared."""
    pi = np.asarray([0.0, 1.0, 2.0], dtype=float)
    window = np.asarray([1.0, 2.0, 3.0], dtype=float)

    delta_pi = delta_pi_from_window(pi, window, squared=squared)

    assert delta_pi == pytest.approx(expected)


def test_delta_pi_gm_from_window_integrates_squared_window():
    """Tests that gm line-of-sight factor integrates squared window."""
    pi = np.asarray([0.0, 1.0, 2.0], dtype=float)
    window = np.asarray([1.0, 2.0, 3.0], dtype=float)

    delta_pi = delta_pi_gm_from_window(pi, window)

    expected = np.trapezoid(window**2, pi)

    assert delta_pi == pytest.approx(expected)


def test_delta_pi_gm_gg_from_window_integrates_selected_pi_range():
    """Tests that gm-gg line-of-sight factor integrates only selected pi values."""
    pi = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    window = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=float)

    delta_pi = delta_pi_gm_gg_from_window(
        pi,
        window,
        pi_min=-1.0,
        pi_max=1.0,
    )

    expected = np.trapezoid([2.0, 3.0, 4.0], [-1.0, 0.0, 1.0])

    assert delta_pi == pytest.approx(expected)


@pytest.mark.parametrize(
    ("pi_min", "pi_max"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
    ],
)
def test_delta_pi_gm_gg_from_window_rejects_invalid_pi_limits(pi_min, pi_max):
    """Tests that gm-gg line-of-sight factor rejects invalid pi limits."""
    pi = np.asarray([0.0, 1.0, 2.0], dtype=float)
    window = np.asarray([1.0, 2.0, 3.0], dtype=float)

    with pytest.raises(ValueError, match="pi_max must be greater than pi_min"):
        delta_pi_gm_gg_from_window(
            pi,
            window,
            pi_min=pi_min,
            pi_max=pi_max,
        )


def test_delta_pi_gm_gg_from_window_accepts_narrow_interval():
    """Tests that intervals narrower than the grid spacing are integrated."""
    pi = np.array([0.0, 1.0, 2.0])
    window = 1.0 + pi

    actual = delta_pi_gm_gg_from_window(
        pi,
        window,
        pi_min=0.2,
        pi_max=0.4,
    )

    assert actual == pytest.approx(0.26)


def test_survey_volume_from_edges_returns_shell_volume():
    """Tests that survey volume recovers the analytical flat shell volume."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    volume = survey_volume_from_edges(
        cosmo,
        z_min=0.1,
        z_max=0.4,
        area_deg2=100.0,
    )

    a = 1.0 / (1.0 + np.array([0.1, 0.4]))
    chi = ccl.comoving_radial_distance(cosmo, a) * cosmo["h"]
    area_sr = 100.0 * (np.pi / 180.0) ** 2

    expected = area_sr * (chi[1] ** 3 - chi[0] ** 3) / 3.0

    assert volume == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    "omega_k",
    [-0.1, -0.01, -1e-5, 1e-5, 0.01, 0.1],
)
def test_survey_volume_from_edges_supports_curvature(omega_k):
    """Tests that survey volume accounts for spatial curvature."""
    import pyccl as ccl

    from dsf.modelling import make_ccl_cosmology

    cosmo = make_ccl_cosmology(Omega_k=omega_k)

    volume = survey_volume_from_edges(
        cosmo,
        z_min=0.2,
        z_max=0.6,
        area_deg2=1000.0,
    )

    a = 1.0 / (1.0 + np.array([0.2, 0.6]))
    chi = ccl.comoving_radial_distance(cosmo, a) * cosmo["h"]
    area_sr = 1000.0 * (np.pi / 180.0) ** 2

    flat_volume = area_sr * (chi[1] ** 3 - chi[0] ** 3) / 3.0

    assert np.isfinite(volume)
    assert volume > 0.0

    if omega_k > 0.0:
        assert volume > flat_volume
    else:
        assert volume < flat_volume


def test_survey_volume_from_edges_rejects_non_positive_area(monkeypatch, cosmo):
    """Tests that survey volume rejects non-positive survey area."""
    with pytest.raises(ValueError):
        survey_volume_from_edges(
            cosmo,
            z_min=0.1,
            z_max=0.4,
            area_deg2=0.0,
        )


def test_lens_number_density_3d_from_angular_density_uses_volume(
    monkeypatch,
    cosmo,
):
    """Tests that lens density divides total angular counts by survey volume."""

    monkeypatch.setattr(
        "dsf.utils.geometry.survey_volume_from_edges",
        lambda cosmo, z_min, z_max, area_deg2, h_ref=None: 2.0e6,
    )

    density = lens_number_density_3d_from_angular_density(
        cosmo,
        n_lens_arcmin2=10.0,
        z_min=0.1,
        z_max=0.4,
        area_deg2=2.0,
    )

    expected = 10.0 * 2.0 * 60.0**2 / 2.0e6

    assert density == pytest.approx(expected)


def test_lens_number_density_3d_from_angular_density_rejects_non_positive_density(
    cosmo,
):
    """Tests that lens number density rejects non-positive angular density."""
    with pytest.raises(ValueError):
        lens_number_density_3d_from_angular_density(
            cosmo,
            n_lens_arcmin2=0.0,
            z_min=0.1,
            z_max=0.4,
            area_deg2=2.0,
        )


def test_pi_limits_from_lens_edges_returns_limits_relative_to_center(
    monkeypatch,
    cosmo,
):
    """Tests that pi limits are measured relative to the center distance."""
    patch_linear_comoving_distance(monkeypatch)

    pi_min, pi_max = pi_limits_from_lens_edges(
        cosmo,
        z_min=0.1,
        z_max=0.5,
        z_center=0.3,
    )

    assert pi_min == pytest.approx(-200.0)
    assert pi_max == pytest.approx(200.0)


@pytest.mark.parametrize(
    ("center", "expected"),
    [
        (0.0, (100.0, 500.0)),
        (0.05, (50.0, 450.0)),
        (0.1, (0.0, 400.0)),
        (0.3, (-200.0, 200.0)),
        (0.5, (-400.0, 0.0)),
        (0.6, (-500.0, -100.0)),
    ],
)
def test_pi_limits_from_lens_edges_supports_arbitrary_centers(
    monkeypatch,
    cosmo,
    center,
    expected,
):
    """Tests that signed separation limits support centers outside nominal edges."""
    patch_linear_comoving_distance(monkeypatch)

    actual = pi_limits_from_lens_edges(
        cosmo,
        z_min=0.1,
        z_max=0.5,
        z_center=center,
    )

    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert actual[1] - actual[0] == pytest.approx(400.0)


@pytest.mark.parametrize("center", [-0.1, np.nan, np.inf, -np.inf])
def test_pi_limits_from_lens_edges_rejects_invalid_centers(
    cosmo,
    center,
):
    """Tests that negative and nonfinite reference redshifts are rejected."""
    with pytest.raises(ValueError, match="z_center"):
        pi_limits_from_lens_edges(
            cosmo,
            z_min=0.1,
            z_max=0.5,
            z_center=center,
        )


def test_gm_lensing_window_uses_supplied_pi_grid():
    """Tests that gm lensing window returns values on the supplied pi grid."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    z_lens = np.asarray([0.1, 0.2, 0.3], dtype=float)
    nz_lens = np.asarray([0.0, 1.0, 0.0], dtype=float)
    z_source = np.asarray([0.5, 0.6, 0.7], dtype=float)
    nz_source = np.asarray([0.0, 1.0, 0.0], dtype=float)
    pi = np.asarray([-10.0, 0.0, 10.0], dtype=float)

    pi_out, window = gm_lensing_window(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
        pi=pi,
        n_z_interp=20,
    )

    np.testing.assert_allclose(pi_out, pi)
    assert window.shape == pi.shape
    assert np.all(np.isfinite(window))
    assert np.all(window > 0.0)
    assert np.all(np.diff(window) > 0.0)


@pytest.mark.parametrize(
    ("omega_k", "should_warn"),
    [(-1e-7, False), (-1e-9, True), (0.0, False), (1e-9, True), (1e-7, False)],
)
def test_gm_lensing_window_warns_for_near_zero_curvature(omega_k, should_warn):
    """Tests that only near-zero nonzero curvature triggers a warning."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM(Omega_k=omega_k)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gm_lensing_window(
            cosmo,
            z_lens=[0.1, 0.2, 0.3],
            nz_lens=[0.0, 1.0, 0.0],
            z_source=[0.5, 0.6, 0.7],
            nz_source=[0.0, 1.0, 0.0],
            pi=[-10.0, 0.0, 10.0],
            n_z_interp=20,
        )

    # The inverse-grid calls inside the window also emit curvature warnings.
    window_warnings = [warning for warning in caught if warning.filename == __file__]
    assert len(window_warnings) == int(should_warn)
    if should_warn:
        assert window_warnings[0].category is UserWarning
        assert "Curvature density is very close to zero" in str(window_warnings[0].message)


def test_gm_lensing_window_builds_default_symmetric_pi_grid():
    """Tests that gm lensing window builds a symmetric default pi grid."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    z_lens = np.asarray([0.1, 0.2, 0.3], dtype=float)
    nz_lens = np.asarray([0.0, 1.0, 0.0], dtype=float)
    z_source = np.asarray([0.5, 0.6, 0.7], dtype=float)
    nz_source = np.asarray([0.0, 1.0, 0.0], dtype=float)

    pi_out, window = gm_lensing_window(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
        pi_min=1.0,
        pi_max=10.0,
        n_pi=3,
        n_z_interp=20,
    )

    assert pi_out.size == 6
    np.testing.assert_allclose(pi_out[:3], -pi_out[:2:-1])
    assert window.shape == pi_out.shape
    assert np.all(np.isfinite(window))
    assert np.all(window > 0.0)
    assert np.all(np.diff(window) > 0.0)


@pytest.mark.parametrize(
    "bad_pi",
    [
        np.asarray([[0.0, 1.0], [2.0, 3.0]]),
        np.asarray([0.0]),
        np.asarray([]),
        np.asarray([1.0, 0.0]),
        np.asarray([0.0, 0.0]),
        np.asarray([0.0, np.nan]),
        np.asarray([-np.inf, 0.0]),
        np.asarray([0.0, np.inf]),
    ],
)
def test_gm_lensing_window_rejects_invalid_supplied_pi_grid(
    monkeypatch,
    cosmo,
    bad_pi,
):
    """Tests that gm lensing window rejects invalid supplied pi grids."""
    with pytest.raises(ValueError):
        gm_lensing_window(
            cosmo,
            z_lens=[0.1, 0.2, 0.3],
            nz_lens=[0.0, 1.0, 0.0],
            z_source=[0.5, 0.6, 0.7],
            nz_source=[0.0, 1.0, 0.0],
            pi=bad_pi,
        )


def test_gm_lensing_window_rejects_invalid_default_pi_limits(monkeypatch, cosmo):
    """Tests that gm lensing window rejects invalid default pi limits."""
    with pytest.raises(ValueError, match="pi_max must be greater than pi_min"):
        gm_lensing_window(
            cosmo,
            z_lens=[0.1, 0.2, 0.3],
            nz_lens=[0.0, 1.0, 0.0],
            z_source=[0.5, 0.6, 0.7],
            nz_source=[0.0, 1.0, 0.0],
            pi_min=10.0,
            pi_max=1.0,
        )


def test_delta_pi_gm_factors_uses_supplied_window(monkeypatch, cosmo):
    """Tests that gm factors use supplied pi and window arrays."""
    monkeypatch.setattr(
        f"{MODULE}.pi_limits_from_lens_edges",
        lambda cosmo, z_min, z_max, z_center, *, h_ref=None: (-1.0, 1.0),
    )

    pi = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    window = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=float)

    delta_pi_gm, delta_pi_gm_gg = delta_pi_gm_factors(
        cosmo,
        z_lens=[0.1, 0.2, 0.3],
        nz_lens=[0.0, 1.0, 0.0],
        z_source=[0.5, 0.6, 0.7],
        nz_source=[0.0, 1.0, 0.0],
        z_min=0.1,
        z_max=0.3,
        z_center=0.2,
        pi=pi,
        gm_window=window,
    )

    expected_gm = np.trapezoid(window**2, pi)
    expected_gm_gg = np.trapezoid([2.0, 3.0, 4.0], [-1.0, 0.0, 1.0])

    assert delta_pi_gm == pytest.approx(expected_gm)
    assert delta_pi_gm_gg == pytest.approx(expected_gm_gg)


@pytest.mark.parametrize(
    ("pi", "gm_window"),
    [
        (None, np.asarray([1.0, 2.0, 3.0])),
        (np.asarray([0.0, 1.0, 2.0]), None),
    ],
)
def test_delta_pi_gm_factors_rejects_partially_supplied_window(
    cosmo,
    pi,
    gm_window,
):
    """Tests that gm factors require pi and window to be supplied together."""
    with pytest.raises(ValueError, match="both be supplied or both be None"):
        delta_pi_gm_factors(
            cosmo,
            z_lens=[0.1, 0.2, 0.3],
            nz_lens=[0.0, 1.0, 0.0],
            z_source=[0.5, 0.6, 0.7],
            nz_source=[0.0, 1.0, 0.0],
            z_min=0.1,
            z_max=0.3,
            z_center=0.2,
            pi=pi,
            gm_window=gm_window,
        )


def test_delta_pi_gm_factors_builds_window_when_not_supplied(monkeypatch, cosmo):
    """Tests that gm factors build the lensing window when none is supplied."""
    monkeypatch.setattr(
        f"{MODULE}.gm_lensing_window",
        lambda *args, **kwargs: (
            np.asarray([-1.0, 0.0, 1.0], dtype=float),
            np.asarray([2.0, 3.0, 4.0], dtype=float),
        ),
    )

    monkeypatch.setattr(
        f"{MODULE}.pi_limits_from_lens_edges",
        lambda cosmo, z_min, z_max, z_center, *, h_ref=None: (-1.0, 1.0),
    )

    delta_pi_gm, delta_pi_gm_gg = delta_pi_gm_factors(
        cosmo,
        z_lens=[0.1, 0.2, 0.3],
        nz_lens=[0.0, 1.0, 0.0],
        z_source=[0.5, 0.6, 0.7],
        nz_source=[0.0, 1.0, 0.0],
        z_min=0.1,
        z_max=0.3,
        z_center=0.2,
    )

    expected_gm = np.trapezoid([4.0, 9.0, 16.0], [-1.0, 0.0, 1.0])
    expected_gm_gg = np.trapezoid([2.0, 3.0, 4.0], [-1.0, 0.0, 1.0])

    assert delta_pi_gm == pytest.approx(expected_gm)
    assert delta_pi_gm_gg == pytest.approx(expected_gm_gg)


@pytest.mark.parametrize("factor", [0.01, 0.5, 2.0, 100.0])
def test_effective_transverse_comoving_distance_is_normalization_invariant(factor):
    """Tests that rescaling the distribution preserves effective distance."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    z = np.array([0.1, 0.3, 0.8, 1.2])
    nz = np.array([0.2, 1.0, 0.7, 0.1])

    reference = effective_transverse_comoving_distance(cosmo, z, nz)
    actual = effective_transverse_comoving_distance(cosmo, z, factor * nz)

    assert actual == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize(
    ("lens_factor", "source_factor"),
    [
        (0.01, 1.0),
        (1.0, 100.0),
        (2.0, 0.5),
        (100.0, 100.0),
    ],
)
def test_gm_lensing_window_is_normalization_invariant(lens_factor, source_factor):
    """Tests that independent redshift rescaling preserves the GM window."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    z_lens = np.array([0.1, 0.2, 0.4, 0.7])
    nz_lens = np.array([0.2, 1.0, 0.7, 0.1])
    z_source = np.array([0.2, 0.5, 0.9, 1.5])
    nz_source = np.array([0.1, 0.7, 1.0, 0.2])
    pi = np.array([-300.0, -100.0, 0.0, 100.0, 300.0])

    kwargs = {
        "z_lens": z_lens,
        "z_source": z_source,
        "pi": pi,
        "n_z_interp": 100,
    }

    _, reference = gm_lensing_window(
        cosmo,
        nz_lens=nz_lens,
        nz_source=nz_source,
        **kwargs,
    )
    _, actual = gm_lensing_window(
        cosmo,
        nz_lens=lens_factor * nz_lens,
        nz_source=source_factor * nz_source,
        **kwargs,
    )

    assert np.any(reference > 0.0)
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0.0)

    for squared in (False, True):
        expected = delta_pi_from_window(pi, reference, squared=squared)
        result = delta_pi_from_window(pi, actual, squared=squared)

        assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (-1.7, 1.3),
        (-0.2, 0.2),
        (0.1, 0.2),
        (-2.0, 2.0),
        (-2.0, 0.3),
        (-0.3, 2.0),
    ],
)
def test_delta_pi_gm_gg_from_window_matches_analytic_integral(
    lower,
    upper,
):
    """Tests that exact cross-window integration matches a linear integral."""
    pi = np.array([-2.0, -0.8, 0.0, 0.7, 2.0])
    window = 3.0 + pi

    actual = delta_pi_gm_gg_from_window(
        pi,
        window,
        pi_min=lower,
        pi_max=upper,
    )

    expected = 3.0 * (upper - lower) + 0.5 * (upper**2 - lower**2)

    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (-3.0, 1.0),
        (-1.0, 3.0),
        (3.0, 4.0),
    ],
)
def test_delta_pi_gm_gg_from_window_rejects_extrapolation(lower, upper):
    """Tests that cross-window integration rejects out-of-grid boundaries."""
    pi = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    window = 3.0 + pi

    with pytest.raises(ValueError, match="outside the data grid"):
        delta_pi_gm_gg_from_window(
            pi,
            window,
            pi_min=lower,
            pi_max=upper,
        )


def test_delta_pi_gm_gg_from_window_integrates_constant_window():
    """Tests that a constant window integrates to amplitude times width."""
    pi = np.array([-2.0, -0.8, 0.0, 0.7, 2.0])
    window = np.full_like(pi, 2.5)

    actual = delta_pi_gm_gg_from_window(
        pi,
        window,
        pi_min=-1.3,
        pi_max=0.9,
    )

    assert actual == pytest.approx(2.5 * 2.2)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("n_pi", 0),
        ("n_pi", 1),
        ("n_pi", -2),
        ("n_pi", 2.5),
        ("n_pi", True),
        ("n_z_interp", 0),
        ("n_z_interp", 1),
        ("n_z_interp", -2),
        ("n_z_interp", 2.5),
        ("n_z_interp", True),
        ("z_interp_max", 0.0),
        ("z_interp_max", -1.0),
        ("z_interp_max", np.nan),
        ("z_interp_max", np.inf),
        ("z_interp_max", 0.5),
    ],
)
def test_gm_lensing_window_rejects_invalid_grid_settings(
    monkeypatch,
    cosmo,
    parameter,
    value,
):
    """Tests that invalid separation and interpolation settings are rejected."""
    patch_linear_comoving_distance(monkeypatch)

    with pytest.raises(ValueError, match=parameter):
        gm_lensing_window(
            cosmo,
            z_lens=[0.1, 0.2, 0.3],
            nz_lens=[0.0, 1.0, 0.0],
            z_source=[0.5, 0.6, 0.7],
            nz_source=[0.0, 1.0, 0.0],
            **{parameter: value},
        )


def test_gm_lensing_window_vanishes_outside_physical_support():
    """Tests that displaced lenses outside physical support contribute zero."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    chi_l, chi_s = (
        ccl.comoving_radial_distance(
            cosmo,
            1.0 / (1.0 + np.array([0.2, 0.6])),
        )
        * cosmo["h"]
    )

    pi = np.array(
        [
            -1e12,
            -2.0 * chi_l,
            -chi_l - 1.0,
            0.0,
            chi_s - chi_l + 1.0,
            2.0 * chi_s,
            1e12,
        ]
    )

    pi_out, window = gm_lensing_window(
        cosmo,
        z_lens=[0.1, 0.2, 0.3],
        nz_lens=[0.0, 1.0, 0.0],
        z_source=[0.5, 0.6, 0.7],
        nz_source=[0.0, 1.0, 0.0],
        pi=pi,
        z_interp_max=0.7,
        n_z_interp=100,
    )

    np.testing.assert_array_equal(pi_out, pi)

    assert np.all(np.isfinite(window))
    assert window[3] > 0.0

    np.testing.assert_array_equal(
        window[[0, 1, 2, 4, 5, 6]],
        np.zeros(6),
    )


def test_gm_lensing_window_matches_direct_single_plane_window():
    """Tests that the GM window matches the direct CCL single-plane result."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    a_lens = 1.0 / 1.2
    a_source = 1.0 / 1.6

    chi_l, chi_s = (
        ccl.comoving_radial_distance(
            cosmo,
            np.array([a_lens, a_source]),
        )
        * cosmo["h"]
    )

    pi = np.linspace(
        -1.1 * chi_l,
        chi_s - chi_l + 100.0,
        21,
    )

    _, actual = gm_lensing_window(
        cosmo,
        z_lens=[0.1, 0.2, 0.3],
        nz_lens=[0.0, 1.0, 0.0],
        z_source=[0.5, 0.6, 0.7],
        nz_source=[0.0, 1.0, 0.0],
        pi=pi,
        z_interp_max=0.7,
        n_z_interp=10000,
    )

    chi_d = chi_l + pi
    valid = (chi_d > 0.0) & (chi_d < chi_s)

    a_displaced = ccl.scale_factor_of_chi(
        cosmo,
        chi_d[valid] / cosmo["h"],
    )

    sigma_reference = ccl.sigma_critical(
        cosmo,
        a_lens=a_lens,
        a_source=a_source,
    )

    sigma_displaced = ccl.sigma_critical(
        cosmo,
        a_lens=a_displaced,
        a_source=np.full_like(a_displaced, a_source),
    )

    expected = np.zeros_like(pi)
    expected[valid] = a_lens**2 * sigma_reference / (a_displaced**2 * sigma_displaced)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-8,
    )


def test_gm_lensing_window_automatic_grid_covers_physical_support():
    """Tests that the automatic grid covers the full physical window."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    pi, window = gm_lensing_window(
        cosmo,
        z_lens=[0.1, 0.2, 0.3],
        nz_lens=[1.0, 2.0, 1.0],
        z_source=[3.5, 4.0, 4.5],
        nz_source=[1.0, 2.0, 1.0],
        n_pi=100,
    )

    chi_lens = (
        ccl.comoving_radial_distance(
            cosmo,
            1.0 / (1.0 + np.array([0.1, 0.2, 0.3])),
        )
        * cosmo["h"]
    )

    chi_source = (
        ccl.comoving_radial_distance(
            cosmo,
            1.0 / (1.0 + np.array([3.5, 4.0, 4.5])),
        )
        * cosmo["h"]
    )

    expected_max = max(
        chi_lens[-1],
        chi_source[-1] - chi_lens[0],
    )

    assert pi[0] == pytest.approx(-expected_max)
    assert pi[-1] == pytest.approx(expected_max)
    assert pi.size == 200
    assert np.all(np.diff(pi) > 0.0)
    assert np.all(np.isfinite(window))
    assert np.all(window >= 0.0)
    assert window[0] == pytest.approx(0.0)
    assert window[-1] == pytest.approx(0.0)
    assert np.any(window[pi > 0.5 * expected_max] > 0.0)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (-10.0, 1.0),
        (-1.0, 10.0),
        (-10.0, 10.0),
    ],
)
def test_delta_pi_gm_factors_extends_automatic_window(
    monkeypatch,
    cosmo,
    lower,
    upper,
):
    """Tests that automatic windows are extended with zero contributions."""
    pi = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    window = np.array([0.0, 1.0, 2.0, 1.0, 0.0])

    monkeypatch.setattr(
        f"{MODULE}.gm_lensing_window",
        lambda *args, **kwargs: (pi, window),
    )

    monkeypatch.setattr(
        f"{MODULE}.pi_limits_from_lens_edges",
        lambda *args, **kwargs: (lower, upper),
    )

    gm, cross = delta_pi_gm_factors(
        cosmo,
        z_lens=[0.1, 0.2, 0.3],
        nz_lens=[0.0, 1.0, 0.0],
        z_source=[0.5, 0.6, 0.7],
        nz_source=[0.0, 1.0, 0.0],
        z_min=0.1,
        z_max=0.3,
        z_center=0.2,
    )

    expected_cross = 4.0 if lower == -10.0 and upper == 10.0 else 3.5

    assert gm == pytest.approx(6.0)
    assert cross == pytest.approx(expected_cross)


def test_delta_pi_gm_factors_rejects_insufficient_supplied_grid(
    monkeypatch,
    cosmo,
):
    """Tests that supplied windows must cover the requested integration limits."""
    monkeypatch.setattr(
        f"{MODULE}.pi_limits_from_lens_edges",
        lambda *args, **kwargs: (-3.0, 3.0),
    )

    with pytest.raises(ValueError, match="outside the data grid"):
        delta_pi_gm_factors(
            cosmo,
            z_lens=[0.1, 0.2, 0.3],
            nz_lens=[0.0, 1.0, 0.0],
            z_source=[0.5, 0.6, 0.7],
            nz_source=[0.0, 1.0, 0.0],
            z_min=0.1,
            z_max=0.3,
            z_center=0.2,
            pi=np.array([-2.0, 0.0, 2.0]),
            gm_window=np.array([0.0, 1.0, 0.0]),
        )


@pytest.mark.parametrize(
    ("center", "expected_cross"),
    [
        (0.05, 500.0),
        (0.6, 280.0),
    ],
)
def test_delta_pi_gm_factors_supports_centers_outside_edges(
    monkeypatch,
    cosmo,
    center,
    expected_cross,
):
    """Tests that GM factors integrate signed intervals outside zero."""
    patch_linear_comoving_distance(monkeypatch)

    pi = np.linspace(-600.0, 600.0, 13)
    window = 1.0 + pi / 1000.0

    gm, cross = delta_pi_gm_factors(
        cosmo,
        z_lens=[0.0, center, 0.8],
        nz_lens=[0.0, 1.0, 0.0],
        z_source=[0.8, 1.0, 1.2],
        nz_source=[0.0, 1.0, 0.0],
        z_min=0.1,
        z_max=0.5,
        z_center=center,
        pi=pi,
        gm_window=window,
    )

    assert gm == pytest.approx(np.trapezoid(window**2, pi))
    assert cross == pytest.approx(expected_cross)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_effective_transverse_distance_reference_units(h_ref):
    """Tests that transverse distances scale with the reference Hubble parameter."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()
    z = np.array([0.2, 0.4, 0.6])
    nz = np.array([0.5, 1.0, 0.5])

    reference = effective_transverse_comoving_distance(cosmo, z, nz, h_ref=1.0)
    actual = effective_transverse_comoving_distance(cosmo, z, nz, h_ref=h_ref)

    assert actual == pytest.approx(reference * h_ref, rel=1e-12)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_delta_pi_gg_reference_units(h_ref):
    """Tests that radial bin widths scale with the reference Hubble parameter."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()
    kwargs = {"z_min": 0.2, "z_max": 0.6}

    reference = delta_pi_gg_from_edges(cosmo, h_ref=1.0, **kwargs)
    actual = delta_pi_gg_from_edges(cosmo, h_ref=h_ref, **kwargs)

    assert actual == pytest.approx(reference * h_ref, rel=1e-12)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_pi_limits_reference_units(h_ref):
    """Tests that radial integration limits scale with reference units."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()
    kwargs = {"z_min": 0.2, "z_max": 0.6, "z_center": 0.4}

    reference = np.asarray(pi_limits_from_lens_edges(cosmo, h_ref=1.0, **kwargs))
    actual = pi_limits_from_lens_edges(cosmo, h_ref=h_ref, **kwargs)

    np.testing.assert_allclose(actual, reference * h_ref, rtol=1e-12)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_survey_volume_reference_units(h_ref):
    """Tests that survey volumes scale cubically with reference units."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()
    kwargs = {"z_min": 0.2, "z_max": 0.6, "area_deg2": 1000.0}

    reference = survey_volume_from_edges(cosmo, h_ref=1.0, **kwargs)
    actual = survey_volume_from_edges(cosmo, h_ref=h_ref, **kwargs)

    assert actual == pytest.approx(reference * h_ref**3, rel=1e-12)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_lens_number_density_reference_units(h_ref):
    """Tests that lens number densities scale inversely with reference volume."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()
    kwargs = {
        "z_min": 0.2,
        "z_max": 0.6,
        "area_deg2": 1000.0,
        "n_lens_arcmin2": 5.0,
    }

    reference = lens_number_density_3d_from_angular_density(cosmo, h_ref=1.0, **kwargs)
    actual = lens_number_density_3d_from_angular_density(cosmo, h_ref=h_ref, **kwargs)

    assert actual == pytest.approx(reference / h_ref**3, rel=1e-12)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_gm_lensing_window_reference_units(h_ref):
    """Tests that equivalent physical separations preserve the GM window."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM()

    kwargs = {
        "z_lens": np.array([0.2, 0.4, 0.6]),
        "nz_lens": np.array([0.2, 1.0, 0.2]),
        "z_source": np.array([0.5, 0.9, 1.5]),
        "nz_source": np.array([0.2, 1.0, 0.2]),
    }

    pi = np.linspace(-500.0, 500.0, 101)

    _, reference = gm_lensing_window(cosmo, pi=pi, h_ref=1.0, **kwargs)
    actual_pi, actual = gm_lensing_window(cosmo, pi=pi * h_ref, h_ref=h_ref, **kwargs)

    np.testing.assert_allclose(actual_pi, pi * h_ref)
    np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
