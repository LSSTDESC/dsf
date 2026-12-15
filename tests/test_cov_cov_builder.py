"""Unit tests for ``dsf.covariance.builder``."""

from types import SimpleNamespace

import numpy as np
import pyccl as ccl
import pytest
from binny.tomography.core import build_tomography
from scipy.integrate import trapezoid

from dsf.covariance.builder import Covariance
from dsf.hankel.transform import HankelTransform
from dsf.lensing.pair_weights import tomographic_source_moments
from dsf.utils.converters import arcmin2_per_steradian


def test_selected_pairs_returns_stored_pairs_as_integer_tuples():
    """Tests that stored bin pairs are returned as integer tuples."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 2), (1, 3)]

    assert builder.selected_pairs() == [(0, 2), (1, 3)]


def test_selected_pairs_casts_requested_pairs_to_integer_tuples():
    """Tests that requested bin pairs are cast to integer tuples."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 2), (1, 3)]

    actual = builder.selected_pairs([(0.0, 2.0), ("1", "3")])

    assert actual == [(0, 2), (1, 3)]


def test_selected_pairs_rejects_unselected_pairs():
    """Tests that requested pairs must belong to the selected tomography."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 4)]

    with pytest.raises(ValueError, match="not among the selected bin pairs"):
        builder.selected_pairs([(0, 0)])


def test_bin_value_returns_scalar_value_for_all_bins():
    """Tests that scalar bin values are returned unchanged."""
    assert Covariance.bin_value(1.5, 3, [3, 7]) == 1.5


def test_bin_value_selects_sequence_value_by_bin_index():
    """Tests that sequence bin values are selected by index."""
    assert Covariance.bin_value([1.0, 2.0, 3.0], 1, [0, 1, 2]) == 2.0


def test_bin_value_selects_mapping_value_by_bin_index():
    """Tests that mapping bin values are selected by index."""
    assert Covariance.bin_value({0: 1.0, 2: 3.0}, 2, [0, 2]) == 3.0


def test_block_diagonal_from_outputs_preserves_pair_order():
    """Tests that block-diagonal assembly preserves output pair order."""
    builder = object.__new__(Covariance)
    outputs = {
        (0, 2): {"cov": np.array([[1.0, 0.1], [0.1, 2.0]])},
        (1, 3): {"cov": np.array([[3.0]])},
    }

    pairs, covariance = builder.block_diagonal_from_outputs(outputs, "cov")

    assert pairs == [(0, 2), (1, 3)]
    np.testing.assert_allclose(
        covariance,
        np.array(
            [
                [1.0, 0.1, 0.0],
                [0.1, 2.0, 0.0],
                [0.0, 0.0, 3.0],
            ]
        ),
    )


def test_correlation_matrix_delegates_to_hankel():
    """Tests that correlation matrices are delegated to the Hankel object."""

    class DummyHankel:
        def correlation_matrix(self, covariance):
            return covariance + 1.0

    builder = object.__new__(Covariance)
    builder.hankel = DummyHankel()

    actual = builder.correlation_matrix(np.eye(2))

    np.testing.assert_allclose(actual, np.eye(2) + 1.0)


def test_diagonal_error_delegates_to_hankel():
    """Tests that diagonal errors are delegated to the Hankel object."""

    class DummyHankel:
        def diagonal_error(self, covariance):
            return np.sqrt(np.diag(covariance))

    builder = object.__new__(Covariance)
    builder.hankel = DummyHankel()

    actual = builder.diagonal_error(np.diag([4.0, 9.0]))

    np.testing.assert_allclose(actual, np.array([2.0, 3.0]))


def test_gm_block_diagonal_uses_gm_outputs():
    """Tests that gm block diagonal uses gm covariance outputs."""
    builder = object.__new__(Covariance)

    def gm_covariance_for_pairs(bin_pairs=None):
        return {
            (0, 2): {"cov_gm_gm": np.eye(2)},
            (1, 3): {"cov_gm_gm": 2.0 * np.eye(1)},
        }

    builder.gm_covariance_for_pairs = gm_covariance_for_pairs

    pairs, covariance = builder.gm_block_diagonal()

    assert pairs == [(0, 2), (1, 3)]
    np.testing.assert_allclose(covariance, np.diag([1.0, 1.0, 2.0]))


def test_gg_block_diagonal_uses_gg_outputs():
    """Tests that gg block diagonal uses gg covariance outputs."""
    builder = object.__new__(Covariance)

    def gg_covariance_for_pairs(bin_pairs=None):
        return {
            (0, 2): {"cov_gg_gg": np.eye(1)},
            (1, 3): {"cov_gg_gg": 3.0 * np.eye(2)},
        }

    builder.gg_covariance_for_pairs = gg_covariance_for_pairs

    pairs, covariance = builder.gg_block_diagonal()

    assert pairs == [(0, 2), (1, 3)]
    np.testing.assert_allclose(covariance, np.diag([1.0, 3.0, 3.0]))


def test_cross_block_diagonal_uses_cross_outputs():
    """Tests that cross block diagonal uses gm-gg covariance outputs."""
    builder = object.__new__(Covariance)

    def cross_covariance_for_pairs(bin_pairs=None):
        return {
            (0, 2): {"cov_gm_gg": np.array([[1.0]])},
            (1, 3): {"cov_gm_gg": np.array([[2.0, 0.1], [0.1, 3.0]])},
        }

    builder.cross_covariance_for_pairs = cross_covariance_for_pairs

    pairs, covariance = builder.cross_block_diagonal()

    assert pairs == [(0, 2), (1, 3)]
    np.testing.assert_allclose(
        covariance,
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.1],
                [0.0, 0.1, 3.0],
            ]
        ),
    )


def test_joint_block_diagonal_uses_joint_outputs():
    """Tests that joint block diagonal uses joint covariance outputs."""
    builder = object.__new__(Covariance)

    def covariance_for_pairs(bin_pairs=None):
        return {
            (0, 2): {"cov_joint": np.eye(2)},
            (1, 3): {"cov_joint": 4.0 * np.eye(1)},
        }

    builder.covariance_for_pairs = covariance_for_pairs

    pairs, covariance = builder.joint_block_diagonal()

    assert pairs == [(0, 2), (1, 3)]
    np.testing.assert_allclose(covariance, np.diag([1.0, 1.0, 4.0]))


def test_gm_covariance_for_pairs_uses_selected_pairs():
    """Tests that gm covariance is evaluated for selected pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 2), (1, 3)]

    def gm_covariance_for_pair(lens_bin, source_bin):
        return {"pair": (lens_bin, source_bin)}

    builder.gm_covariance_for_pair = gm_covariance_for_pair

    actual = builder.gm_covariance_for_pairs()

    assert actual == {
        (0, 2): {"pair": (0, 2)},
        (1, 3): {"pair": (1, 3)},
    }


def test_gg_covariance_for_pairs_uses_selected_pairs():
    """Tests that gg covariance is evaluated for selected pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 2), (1, 3)]

    def gg_covariance_for_pair(lens_bin, source_bin):
        return {"pair": (lens_bin, source_bin)}

    builder.gg_covariance_for_pair = gg_covariance_for_pair

    actual = builder.gg_covariance_for_pairs()

    assert actual == {
        (0, 2): {"pair": (0, 2)},
        (1, 3): {"pair": (1, 3)},
    }


def test_cross_covariance_for_pairs_uses_selected_pairs():
    """Tests that cross covariance is evaluated for selected pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 2), (1, 3)]

    def cross_covariance_for_pair(lens_bin, source_bin):
        return {"pair": (lens_bin, source_bin)}

    builder.cross_covariance_for_pair = cross_covariance_for_pair

    actual = builder.cross_covariance_for_pairs()

    assert actual == {
        (0, 2): {"pair": (0, 2)},
        (1, 3): {"pair": (1, 3)},
    }


def test_covariance_for_pairs_uses_selected_pairs():
    """Tests that full covariance is evaluated for selected pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 2), (1, 3)]

    def covariance_for_pair(lens_bin, source_bin):
        return {"pair": (lens_bin, source_bin)}

    builder.covariance_for_pair = covariance_for_pair

    actual = builder.covariance_for_pairs()

    assert actual == {
        (0, 2): {"pair": (0, 2)},
        (1, 3): {"pair": (1, 3)},
    }


def test_pair_ingredients_rejects_unselected_pair():
    """Tests that covariance ingredients reject unselected tomographic pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 4)]

    with pytest.raises(ValueError, match="not among the selected bin pairs"):
        builder.pair_ingredients(0, 0)


def test_covariance_for_pair_rejects_unselected_pair():
    """Tests that joint covariance rejects unselected tomographic pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 4)]

    with pytest.raises(ValueError, match="not among the selected bin pairs"):
        builder.covariance_for_pair(0, 0)


@pytest.mark.parametrize(
    "method_name",
    [
        "gm_covariance_for_pair",
        "gg_covariance_for_pair",
        "cross_covariance_for_pair",
    ],
)
def test_covariance_blocks_reject_unselected_pair(method_name):
    """Tests that individual covariance blocks reject unselected pairs."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 4)]

    method = getattr(builder, method_name)

    with pytest.raises(ValueError, match="not among the selected bin pairs"):
        method(0, 0)


def test_pair_ingredients_accepts_selected_pair(monkeypatch):
    """Tests that selected pairs use their original tomographic indices."""
    builder = object.__new__(Covariance)
    builder.bin_pairs = [(0, 4)]

    def lens_ingredients(index):
        assert index == 0
        raise RuntimeError("lens ingredients reached")

    monkeypatch.setattr(builder, "lens_ingredients", lens_ingredients)

    with pytest.raises(RuntimeError, match="lens ingredients reached"):
        builder.pair_ingredients(0, 4)


@pytest.fixture
def covariance_inputs():
    """Minimal inputs for constructing a covariance builder."""
    metadata = {
        "bins": {
            "bin_edges": [0.1, 0.3],
            "indices": [0],
            "truez_summary": {0: {"z_mean": 0.2}},
        },
    }
    result = SimpleNamespace(
        metadata=metadata,
        z=np.array([0.1, 0.3]),
        bins={0: np.array([5.0, 5.0])},
    )
    return {
        "cosmo": ccl.CosmologyVanillaLCDM(transfer_function="bbks"),
        "tomography": {
            "lens_result": result,
            "source_result": result,
            "lens_bin_centers": {0: 0.2},
            "bin_pairs": [(0, 0)],
            "lens_population_stats": {"comoving_density_per_bin": {0: 1e-4}},
            "source_population_stats": {"angular_density_per_bin": {0: 10.0}},
        },
        "rp_bin_edges": [1.0, 2.0],
        "area_deg2": 100.0,
        "sigma_e": 0.26,
    }


@pytest.fixture
def covariance_builder_inputs(covariance_inputs, monkeypatch):
    """Minimal constructor inputs that avoid computing a Hankel transform."""
    monkeypatch.setattr(Covariance, "hankel_transform", lambda self, config: None)
    return covariance_inputs


@pytest.mark.parametrize("supply_galaxy_spectra", [False, True])
def test_builder_selects_spectra_and_bias(
    covariance_builder_inputs,
    supply_galaxy_spectra,
):
    """Tests that default and custom spectra use the correct bias convention."""
    pk_gg, pk_gm = object(), object()
    spectra = {"pk_gg": pk_gg, "pk_gm": pk_gm} if supply_galaxy_spectra else {}
    bias = {} if supply_galaxy_spectra else {"galaxy_bias": 2.3}

    builder = Covariance(**covariance_builder_inputs, **spectra, **bias)

    assert builder.galaxy_bias == (None if supply_galaxy_spectra else 2.3)
    assert builder.pk_gg is (pk_gg if supply_galaxy_spectra else None)
    assert builder.pk_gm is (pk_gm if supply_galaxy_spectra else None)


def test_builder_rejects_supplied_spectra_with_galaxy_bias(covariance_builder_inputs):
    """Explicit galaxy spectra cannot also have a separate bias applied."""
    with pytest.raises(
        ValueError, match="galaxy_bias cannot be combined with custom power spectra"
    ):
        Covariance(
            **covariance_builder_inputs,
            pk_gg=object(),
            pk_gm=object(),
            galaxy_bias=2.3,
        )


@pytest.mark.parametrize("galaxy_bias", [1.0, 2.3])
def test_default_lens_spectra_match_nonlinear_matter_power(covariance_builder_inputs, galaxy_bias):
    """Tests that default spectra apply galaxy bias exactly once."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    inputs = dict(covariance_builder_inputs, cosmo=cosmo)
    lens_result = inputs["tomography"]["lens_result"]
    lens_result.bins = {0: np.array([5.0, 5.0])}

    k = np.array([0.05, 0.2, 1.0])
    builder = Covariance(**inputs, galaxy_bias=galaxy_bias, k=k)

    ingredients = builder.lens_ingredients(0)

    z = lens_result.z
    h = cosmo["h"]
    power_at_redshifts = np.array(
        [ccl.nonlin_matter_power(cosmo, k * h, 1.0 / (1.0 + redshift)) * h**3 for redshift in z]
    )
    expected_mm = np.trapezoid(
        power_at_redshifts * lens_result.bins[0][:, None],
        z,
        axis=0,
    )

    np.testing.assert_allclose(ingredients["pk_mm"], expected_mm, rtol=1e-12)
    np.testing.assert_allclose(ingredients["pk_gm"], galaxy_bias * expected_mm, rtol=1e-12)
    np.testing.assert_allclose(ingredients["pk_gg"], galaxy_bias**2 * expected_mm, rtol=1e-12)


def test_custom_lens_spectra_are_used_without_additional_galaxy_bias(
    covariance_builder_inputs,
):
    """Tests that custom galaxy spectra are used without additional bias."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    inputs = dict(covariance_builder_inputs, cosmo=cosmo)
    lens_result = inputs["tomography"]["lens_result"]
    lens_result.bins = {0: np.array([5.0, 5.0])}

    k = np.array([0.05, 0.2, 1.0])
    pk_mm = cosmo.get_nonlin_power()

    a_arr = np.linspace(0.5, 1.0, 10)
    lk_arr = np.linspace(np.log(0.01), np.log(10.0), 20)

    pk_gg = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=lk_arr,
        pk_arr=np.full((a_arr.size, lk_arr.size), 7.0),
        is_logp=False,
    )
    pk_gm = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=lk_arr,
        pk_arr=np.full((a_arr.size, lk_arr.size), 3.0),
        is_logp=False,
    )

    builder = Covariance(**inputs, pk_gg=pk_gg, pk_gm=pk_gm, k=k)
    ingredients = builder.lens_ingredients(0)

    z = lens_result.z
    h = cosmo["h"]
    lens_weights = lens_result.bins[0]
    weight_integral = np.trapezoid(lens_weights, z)

    expected_gg = np.full_like(k, 7.0 * h**3 * weight_integral)
    expected_gm = np.full_like(k, 3.0 * h**3 * weight_integral)

    power_at_redshifts = np.array(
        [pk_mm(k * h, 1.0 / (1.0 + redshift), cosmo=cosmo) * h**3 for redshift in z]
    )
    expected_mm = np.trapezoid(
        power_at_redshifts * lens_weights[:, None],
        z,
        axis=0,
    )

    assert builder.galaxy_bias is None
    np.testing.assert_allclose(ingredients["pk_gg"], expected_gg, rtol=1e-12)
    np.testing.assert_allclose(ingredients["pk_gm"], expected_gm, rtol=1e-12)
    np.testing.assert_allclose(ingredients["pk_mm"], expected_mm, rtol=1e-12)


@pytest.mark.parametrize("spectrum_name", ["pk_gg", "pk_gm"])
def test_builder_rejects_incomplete_custom_spectra(covariance_builder_inputs, spectrum_name):
    """Tests that custom galaxy spectra must be supplied together."""
    with pytest.raises(ValueError):
        Covariance(
            **covariance_builder_inputs,
            **{spectrum_name: object()},
        )


def test_custom_spectra_match_equivalent_galaxy_bias(covariance_builder_inputs):
    """Tests that equivalent custom spectra reproduce default galaxy bias."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    inputs = dict(covariance_builder_inputs, cosmo=cosmo)
    lens_result = inputs["tomography"]["lens_result"]
    lens_result.bins = {0: np.array([5.0, 5.0])}

    k = np.array([0.05, 0.2, 1.0])
    galaxy_bias = 2.3
    pk_mm = cosmo.get_nonlin_power()

    pk_gg = galaxy_bias**2 * pk_mm
    pk_gm = galaxy_bias * pk_mm

    default_builder = Covariance(**inputs, galaxy_bias=galaxy_bias, k=k)
    custom_builder = Covariance(**inputs, pk_gg=pk_gg, pk_gm=pk_gm, k=k)

    default = default_builder.lens_ingredients(0)
    custom = custom_builder.lens_ingredients(0)

    for spectrum in ("pk_gg", "pk_gm", "pk_mm"):
        np.testing.assert_allclose(custom[spectrum], default[spectrum], rtol=1e-12)


def test_custom_lens_spectra_preserve_scale_dependence(covariance_builder_inputs):
    """Tests that custom galaxy spectra retain their scale dependence."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    inputs = dict(covariance_builder_inputs, cosmo=cosmo)
    lens_result = inputs["tomography"]["lens_result"]
    lens_result.bins = {0: np.array([5.0, 5.0])}

    k = np.array([0.05, 0.2, 1.0])
    h = cosmo["h"]

    a_arr = np.linspace(0.5, 1.0, 10)
    k_arr = np.geomspace(0.01, 10.0, 20)
    lk_arr = np.log(k_arr)

    pk_gg_values = np.tile(7.0 * k_arr**2, (a_arr.size, 1))
    pk_gm_values = np.tile(3.0 * k_arr, (a_arr.size, 1))

    pk_gg = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=lk_arr,
        pk_arr=pk_gg_values,
        is_logp=False,
    )
    pk_gm = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=lk_arr,
        pk_arr=pk_gm_values,
        is_logp=False,
    )

    builder = Covariance(**inputs, pk_gg=pk_gg, pk_gm=pk_gm, k=k)
    ingredients = builder.lens_ingredients(0)

    z = lens_result.z
    lens_weights = lens_result.bins[0]
    weight_integral = np.trapezoid(lens_weights, z)

    expected_gg = pk_gg(k * h, 1.0, cosmo=cosmo) * h**3 * weight_integral
    expected_gm = pk_gm(k * h, 1.0, cosmo=cosmo) * h**3 * weight_integral

    np.testing.assert_allclose(ingredients["pk_gg"], expected_gg, rtol=1e-12)
    np.testing.assert_allclose(ingredients["pk_gm"], expected_gm, rtol=1e-12)


def test_custom_galaxy_spectra_change_lens_ingredients(covariance_builder_inputs):
    """Tests that changing custom P_gg leaves P_gm and P_mm unchanged."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    inputs = dict(covariance_builder_inputs, cosmo=cosmo)
    inputs["tomography"] = {
        **inputs["tomography"],
        "source_population_stats": {
            "angular_density_per_bin": {0: 10.0},
        },
    }
    lens_result = inputs["tomography"]["lens_result"]
    lens_result.bins = {0: np.array([5.0, 5.0])}

    k = np.geomspace(0.01, 10.0, 100)
    a_arr = np.linspace(0.5, 1.0, 10)
    lk_arr = np.linspace(np.log(0.001), np.log(100.0), 100)

    def make_pk(amplitude):
        return ccl.Pk2D(
            a_arr=a_arr,
            lk_arr=lk_arr,
            pk_arr=np.full((a_arr.size, lk_arr.size), amplitude),
            is_logp=False,
        )

    pk_gm = make_pk(3.0)

    builder_low = Covariance(**inputs, pk_gg=make_pk(5.0), pk_gm=pk_gm, k=k)
    builder_high = Covariance(**inputs, pk_gg=make_pk(10.0), pk_gm=pk_gm, k=k)

    low = builder_low.lens_ingredients(0)
    high = builder_high.lens_ingredients(0)

    np.testing.assert_allclose(low["pk_gm"], high["pk_gm"])
    np.testing.assert_allclose(low["pk_mm"], high["pk_mm"])
    assert not np.allclose(low["pk_gg"], high["pk_gg"])


def test_covariance_k_grid_covers_hankel_grid(covariance_inputs):
    """Tests that the covariance spectrum grid covers the Hankel matrix grid."""
    k = np.geomspace(1e-4, 30.0, 100)
    hankel = HankelTransform(
        backend="matrix_direct", k_min=0.9e-4, k_max=30.1, n_k=8, n_r=8, orders=(2,)
    )
    builder = Covariance(**covariance_inputs, k=k, hankel=hankel)

    assert builder.hankel is hankel
    np.testing.assert_array_equal(builder.k[1:-1], k)
    np.testing.assert_array_equal(builder.k[[0, -1]], hankel.backend.k[2][[0, -1]])


@pytest.mark.parametrize(
    ("config", "backend_name", "resolution"),
    [
        (None, "matrix_zeros", {"n_zeros": 28000, "n_zeros_step": 1000, "max_iterations": 1000}),
        ({"backend": "matrix_direct"}, "matrix_direct", {"n_r": 3000, "n_k": 3000}),
    ],
)
def test_covariance_matrix_defaults(covariance_inputs, config, backend_name, resolution):
    """The covariance factory retains the existing defaults for each matrix backend."""
    k = np.geomspace(0.05, 15.0, 64)
    builder = Covariance(**covariance_inputs, k=k, hankel=config)

    assert builder.hankel.backend_name == backend_name
    backend = builder.hankel.backend
    assert (backend.r_min, backend.r_max) == (0.6, 110.0)
    assert (backend.k_min, backend.k_max) == (k[0], k[-1])
    assert backend.available_orders() == (2,)
    assert backend.radial_weight_method == "voronoi"
    assert {name: getattr(backend, name) for name in resolution} == resolution


def test_covariance_matrix_overrides_match_prebuilt_transform(covariance_inputs):
    """Explicit matrix options and block orders yield the same grids and covariance."""
    k = np.geomspace(0.05, 15.0, 64)
    options = {
        "backend": "matrix_direct",
        "r_min": 0.5,
        "r_max": 4.0,
        "k_min": 0.025,
        "k_max": 20.0,
        "n_r": 16,
        "n_k": 32,
        "radial_weight_method": "gradient",
    }
    config = {**options, "orders": {"gg": 0, "cross": 0}}
    builder = Covariance(**covariance_inputs, k=k, hankel=config)
    expected = HankelTransform(**options, orders=(0, 2))

    assert builder.hankel.backend.available_orders() == (0, 2)
    assert builder.hankel.backend.radial_weight_method == "gradient"
    np.testing.assert_array_equal(builder.k[[0, -1]], expected.backend.k[2][[0, -1]])
    pk = np.exp(-(builder.k**2))
    for order in (0, 2):
        actual_projection = builder.hankel.projected_covariance(
            builder.k, pk, pk, order=order, r_bins=builder.rp_bin_edges
        )
        expected_projection = expected.projected_covariance(
            builder.k, pk, pk, order=order, r_bins=builder.rp_bin_edges
        )
        np.testing.assert_array_equal(actual_projection[0], expected_projection[0])
        np.testing.assert_array_equal(actual_projection[1], expected_projection[1])
    assert config == {**options, "orders": {"gg": 0, "cross": 0}}


@pytest.mark.parametrize("prebuilt", [False, True])
def test_covariance_levin_uses_supplied_grid(covariance_inputs, prebuilt):
    """Levin accepts solver options and uses the builder's sampling grid."""
    k = np.geomspace(0.005, 12.0, 64)
    config = {"backend": "levin", "rel_acc": 1e-6, "radial_weight_method": "gradient"}
    hankel = HankelTransform(**config) if prebuilt else config
    builder = Covariance(**covariance_inputs, k=k, hankel=hankel)

    if prebuilt:
        assert builder.hankel is hankel
    assert builder.hankel.backend_name == "levin"
    assert builder.hankel.backend.rel_acc == 1e-6
    assert builder.hankel.backend.radial_weight_method == "gradient"
    np.testing.assert_array_equal(builder.k, k)
    result = builder.gg_covariance_for_pair(
        0,
        0,
        ingredients={
            "pk_gg": np.exp(-(k**2)),
            "delta_pi_gg": 10.0,
            "shot_noise": 0.1,
            "volume": 1000.0,
        },
    )
    np.testing.assert_allclose(result["r_gg"], [np.sqrt(2.0)])
    covariance = result["cov_gg_gg"]
    assert covariance.shape == (1, 1)
    assert np.isfinite(covariance[0, 0]) and covariance[0, 0] > 0.0


def test_covariance_rejects_prebuilt_matrix_missing_order(covariance_inputs):
    """A prebuilt matrix transform must cover the requested covariance orders."""
    hankel = HankelTransform(backend="matrix_direct", n_k=8, n_r=8, orders=(0,))

    with pytest.raises(ValueError, match="Order 2 was not precomputed"):
        Covariance(**covariance_inputs, hankel=hankel)


def test_covariance_rejects_invalid_levin_option(covariance_inputs):
    """Constructor errors expose invalid backend options."""
    with pytest.raises(TypeError, match="rel_ac"):
        Covariance(**covariance_inputs, hankel={"backend": "levin", "rel_ac": 1e-6})


@pytest.mark.parametrize("density", [1e-4, 3e-4, 5e-4])
def test_lens_ingredients_use_comoving_density(covariance_builder_inputs, density):
    """Tests that lens shot noise uses the supplied comoving density."""
    inputs = covariance_builder_inputs
    inputs["tomography"]["lens_result"].bins = {0: np.array([5.0, 5.0])}
    inputs["tomography"]["lens_population_stats"] = {
        "comoving_density_per_bin": {0: density},
    }

    builder = Covariance(**inputs, k=np.array([0.05, 0.2, 1.0]))
    ingredients = builder.lens_ingredients(0)

    assert ingredients["n_lens_3d"] == pytest.approx(density)
    assert ingredients["shot_noise"] == pytest.approx(1.0 / density)
    expected_angular = density * ingredients["volume"] / (inputs["area_deg2"] * 3600.0)
    assert ingredients["n_lens_arcmin2"] == pytest.approx(expected_angular)


def test_lens_ingredients_convert_angular_density(
    covariance_builder_inputs,
):
    """Tests that angular lens density is converted using forecast volume."""
    inputs = covariance_builder_inputs
    inputs["tomography"]["lens_result"].bins = {0: np.array([5.0, 5.0])}
    inputs["tomography"]["lens_population_stats"] = {
        "angular_density_per_bin": {0: 2.0},
    }

    builder = Covariance(**inputs, k=np.array([0.05, 0.2, 1.0]))
    ingredients = builder.lens_ingredients(0)

    expected = 2.0 * inputs["area_deg2"] * 3600.0 / ingredients["volume"]

    assert ingredients["n_lens_arcmin2"] == pytest.approx(2.0)
    assert ingredients["n_lens_3d"] == pytest.approx(expected)
    assert ingredients["shot_noise"] == pytest.approx(1.0 / expected)


def test_lens_ingredients_prefer_comoving_density(
    covariance_builder_inputs,
):
    """Tests that explicit comoving density takes precedence."""
    inputs = covariance_builder_inputs
    inputs["tomography"]["lens_result"].bins = {0: np.array([5.0, 5.0])}
    inputs["tomography"]["lens_population_stats"] = {
        "comoving_density_per_bin": {0: 5e-4},
        "angular_density_per_bin": {0: 2.0},
    }

    builder = Covariance(**inputs, k=np.array([0.05, 0.2, 1.0]))
    ingredients = builder.lens_ingredients(0)

    expected_angular = 5e-4 * ingredients["volume"] / (inputs["area_deg2"] * 3600.0)
    assert ingredients["n_lens_3d"] == pytest.approx(5e-4)
    assert ingredients["n_lens_arcmin2"] == pytest.approx(expected_angular)
    assert ingredients["shot_noise"] == pytest.approx(2000.0)


def test_source_ingredients_use_angular_density(
    covariance_builder_inputs,
):
    """Tests that source ingredients use the resolved angular density."""
    inputs = covariance_builder_inputs
    inputs["tomography"]["source_result"].bins = {0: np.array([5.0, 5.0])}
    inputs["tomography"]["source_population_stats"] = {
        "angular_density_per_bin": {0: 12.5},
    }

    builder = Covariance(**inputs)
    ingredients = builder.source_ingredients(0)

    assert ingredients["n_eff_source_arcmin2"] == pytest.approx(12.5)


@pytest.mark.parametrize("role", ["lens", "source"])
def test_ingredients_reject_missing_density(covariance_builder_inputs, role):
    """Tests that missing population densities raise an explicit error."""
    inputs = covariance_builder_inputs
    inputs["tomography"][f"{role}_result"].bins = {0: np.array([5.0, 5.0])}
    inputs["tomography"][f"{role}_population_stats"] = {}

    builder = Covariance(**inputs)
    method = getattr(builder, f"{role}_ingredients")

    with pytest.raises(ValueError, match="number density available"):
        method(0)


@pytest.mark.parametrize(
    "value",
    [
        [1.5, 2.5],
        (1.5, 2.5),
        np.array([1.5, 2.5]),
        {3: 1.5, 7: 2.5},
    ],
)
def test_bin_value_supports_nonconsecutive_labels(value):
    """Tests that per-bin parameters preserve original bin labels."""
    assert Covariance.bin_value(value, 3, [3, 7]) == 1.5
    assert Covariance.bin_value(value, 7, [3, 7]) == 2.5


@pytest.mark.parametrize(
    "value",
    [
        [],
        [1.0],
        [1.0, 2.0, 3.0],
        [[1.0, 2.0]],
    ],
)
def test_bin_value_rejects_invalid_sequence_shape(value):
    """Tests that sequences contain exactly one value per bin."""
    with pytest.raises(ValueError, match="one parameter value per"):
        Covariance.bin_value(value, 3, [3, 7])


def test_bin_value_rejects_unknown_label():
    """Tests that unknown bin labels are rejected."""
    with pytest.raises(ValueError, match="Unknown bin index"):
        Covariance.bin_value(1.0, 5, [3, 7])


def test_bin_value_rejects_missing_mapping_value():
    """Tests that missing per-bin mapping values are rejected."""
    with pytest.raises(ValueError, match="No parameter value"):
        Covariance.bin_value({3: 1.0}, 7, [3, 7])


@pytest.mark.parametrize("use_mapping", [False, True])
def test_covariance_ingredients_are_invariant_under_bin_relabeling(
    covariance_builder_inputs,
    use_mapping,
):
    """Tests that changing bin labels preserves physical covariance ingredients."""
    builders = []

    for lens_labels, source_labels in [
        ([0, 1], [0, 1]),
        ([3, 7], [4, 9]),
    ]:
        lens_result = SimpleNamespace(
            z=np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
            bins={
                lens_labels[0]: np.array([0.0, 2.0, 1.0, 0.0, 0.0]),
                lens_labels[1]: np.array([0.0, 0.0, 1.0, 2.0, 0.0]),
            },
            metadata={
                "bins": {
                    "indices": lens_labels,
                    "bin_edges": [0.1, 0.3, 0.5],
                    "truez_summary": {
                        lens_labels[0]: {"z_mean": 7.0 / 30.0},
                        lens_labels[1]: {"z_mean": 11.0 / 30.0},
                    },
                },
            },
        )

        source_result = SimpleNamespace(
            metadata={
                "bins": {
                    "indices": source_labels,
                    "bin_edges": None,
                },
            },
            z=np.array([0.5, 0.8, 1.1, 1.4]),
            bins={
                source_labels[0]: np.array([0.0, 2.0, 1.0, 0.0]),
                source_labels[1]: np.array([0.0, 1.0, 2.0, 1.0]),
            },
        )

        bias = [1.5, 2.5]
        sigma_e = [0.24, 0.28]

        if use_mapping:
            bias = dict(zip(lens_labels, bias, strict=True))
            sigma_e = dict(zip(source_labels, sigma_e, strict=True))

        tomography = {
            "lens_result": lens_result,
            "source_result": source_result,
            "lens_bin_centers": {
                lens_labels[0]: 7.0 / 30.0,
                lens_labels[1]: 11.0 / 30.0,
            },
            "bin_pairs": list(zip(lens_labels, source_labels, strict=True)),
            "lens_population_stats": {
                "comoving_density_per_bin": {
                    lens_labels[0]: 3e-4,
                    lens_labels[1]: 5e-4,
                },
            },
            "source_population_stats": {
                "angular_density_per_bin": {
                    source_labels[0]: 8.0,
                    source_labels[1]: 12.0,
                },
            },
        }

        inputs = dict(
            covariance_builder_inputs,
            tomography=tomography,
            sigma_e=sigma_e,
        )

        builder = Covariance(
            **inputs,
            galaxy_bias=bias,
            k=np.array([0.05, 0.2, 1.0]),
        )

        builders.append(builder)

    reference, relabeled = builders

    for original, new in [(0, 3), (1, 7)]:
        expected = reference.lens_ingredients(original)
        actual = relabeled.lens_ingredients(new)

        assert actual.keys() == expected.keys()

        for key in expected:
            if expected[key] is None:
                assert actual[key] is None
            else:
                np.testing.assert_allclose(
                    actual[key],
                    expected[key],
                    rtol=1e-12,
                    atol=0.0,
                    err_msg=key,
                )

    for original, new in [(0, 4), (1, 9)]:
        expected = reference.source_ingredients(original)
        actual = relabeled.source_ingredients(new)

        assert actual.keys() == expected.keys()

        for key in expected:
            np.testing.assert_allclose(
                actual[key],
                expected[key],
                rtol=1e-12,
                atol=0.0,
                err_msg=key,
            )


@pytest.mark.parametrize(
    "edges",
    [
        None,
        [],
        [0.1],
        [0.1, 0.2, 0.3],
        [0.3, 0.1],
        [0.1, 0.1],
        [-0.1, 0.3],
        [0.1, np.nan],
        [0.1, np.inf],
        [[0.1, 0.3]],
    ],
)
def test_covariance_rejects_invalid_nominal_lens_edges(
    covariance_builder_inputs,
    edges,
):
    """Tests that covariance requires valid nominal lens-bin edges."""
    lens_result = covariance_builder_inputs["tomography"]["lens_result"]
    lens_result.metadata["bins"]["bin_edges"] = edges

    with pytest.raises(ValueError, match="bin_edges"):
        Covariance(**covariance_builder_inputs)


def test_covariance_accepts_missing_nominal_source_edges(
    covariance_builder_inputs,
):
    """Tests that covariance does not require nominal source-bin edges."""
    tomography = covariance_builder_inputs["tomography"]
    tomography["source_result"] = SimpleNamespace(
        z=np.array([0.5, 1.0, 1.5]),
        bins={0: np.array([0.0, 2.0, 0.0])},
        metadata={"bins": {"indices": [0], "bin_edges": None}},
    )

    builder = Covariance(**covariance_builder_inputs)

    assert builder.source_indices == [0]
    assert builder.source_ingredients(0)["sigma_e"] == pytest.approx(0.26)


def test_covariance_preserves_full_precision_lens_centers(
    covariance_builder_inputs,
):
    """Tests that covariance uses full-precision centers instead of rounded metadata."""
    inputs = covariance_builder_inputs
    tomography = inputs["tomography"]

    center = 0.213456789123

    tomography["lens_bin_centers"] = {0: center}
    tomography["lens_result"].metadata["bins"]["truez_summary"] = {
        0: {"z_mean": round(center, 4)},
    }

    builder = Covariance(
        **inputs,
        k=np.array([0.05, 0.2, 1.0]),
    )

    np.testing.assert_array_equal(builder.lens_centers, [center])

    expected_bias = 1.0 / ccl.growth_factor(
        inputs["cosmo"],
        1.0 / (1.0 + center),
    )

    np.testing.assert_allclose(
        builder.galaxy_bias,
        [expected_bias],
        rtol=1e-14,
        atol=0.0,
    )

    ingredients = builder.lens_ingredients(0)

    assert ingredients["z_center"] == center


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("density", [5.0, 10.0, 20.0])
def test_source_population_angular_provenance(covariance_builder_inputs, completed, density):
    """Tests that source angular density remains authoritative after completion."""
    from dsf.tomography.population import complete_population_stats

    inputs = covariance_builder_inputs
    inputs["tomography"]["source_result"].bins = {0: np.array([5.0, 5.0])}

    population = {"angular_density_per_bin": {0: density}}

    if completed:
        population = complete_population_stats(
            population,
            volume_per_bin={0: 1e8},
            area_deg2=3000.0,
            cosmo=ccl.CosmologyVanillaLCDM(),
            h_ref=1.0,
        )

    inputs["tomography"]["source_population_stats"] = population

    builder = Covariance(**inputs)

    assert builder.source_ingredients(0)["n_eff_source_arcmin2"] == pytest.approx(density)


@pytest.mark.parametrize("count", [1e6, 2e6, 5e6])
def test_source_population_from_counts(covariance_builder_inputs, count):
    """Tests that source counts are converted to angular number density."""
    inputs = covariance_builder_inputs
    inputs["tomography"]["source_result"].bins = {0: np.array([5.0, 5.0])}
    inputs["tomography"]["source_population_stats"] = {"total_count_per_bin": {0: count}}

    builder = Covariance(**inputs)

    expected = count / (inputs["area_deg2"] * 3600.0)

    assert builder.source_ingredients(0)["n_eff_source_arcmin2"] == pytest.approx(expected)


@pytest.mark.parametrize("n_eff", [2.0, 5.0, 10.0])
@pytest.mark.parametrize("completed", [False, True])
def test_explicit_effective_source_density(covariance_builder_inputs, n_eff, completed):
    """Tests that explicit effective density determines source shape noise."""
    from dsf.tomography.population import complete_population_stats

    inputs = covariance_builder_inputs

    population = {
        "angular_density_per_bin": {0: 10.0},
        "effective_angular_density_per_bin": {0: n_eff},
    }

    if completed:
        population = complete_population_stats(
            population,
            volume_per_bin={0: 1e8},
            area_deg2=1000.0,
            cosmo=ccl.CosmologyVanillaLCDM(),
            h_ref=1.0,
        )

    inputs["tomography"]["source_population_stats"] = population

    builder = Covariance(**inputs)

    assert builder.source_ingredients(0)["n_eff_source_arcmin2"] == pytest.approx(n_eff)


@pytest.mark.parametrize("n_eff", [0.0, -1.0, np.nan, np.inf])
def test_invalid_effective_source_density(covariance_builder_inputs, n_eff):
    """Tests that invalid effective source densities are rejected."""
    inputs = covariance_builder_inputs

    inputs["tomography"]["source_population_stats"] = {
        "angular_density_per_bin": {0: 10.0},
        "effective_angular_density_per_bin": {0: n_eff},
    }

    builder = Covariance(**inputs)

    with pytest.raises(ValueError):
        builder.source_ingredients(0)


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
@pytest.mark.parametrize("completed", [False, True])
def test_source_population_from_comoving_density(covariance_builder_inputs, h_ref, completed):
    """Tests that source comoving density gives consistent angular density."""
    from scipy.integrate import quad

    from dsf.tomography.population import complete_population_stats

    inputs = covariance_builder_inputs
    cosmo = inputs["cosmo"]
    area = inputs["area_deg2"]

    physical_density = 2e-4
    h_input = 0.7

    population = {
        "comoving_density_per_bin": {
            0: physical_density / h_input**3,
        },
        "h_input": h_input,
    }

    native_volume, _ = quad(
        cosmo.comoving_volume_element,
        1.0 / 1.3,
        1.0 / 1.1,
        epsrel=1e-9,
    )

    physical_volume = native_volume * area * (np.pi / 180.0) ** 2

    if completed:
        population = complete_population_stats(
            population,
            volume_per_bin={0: physical_volume * 0.6**3},
            area_deg2=area,
            cosmo=ccl.CosmologyVanillaLCDM(),
            h_ref=0.6,
        )

    inputs["tomography"]["source_population_stats"] = population
    inputs["h_ref"] = h_ref

    builder = Covariance(**inputs)

    expected = physical_density * physical_volume / (area * 3600.0)

    assert builder.source_ingredients(0)["n_eff_source_arcmin2"] == pytest.approx(
        expected, rel=1e-7
    )


@pytest.fixture
def pair_noise_builder_inputs(monkeypatch):
    """Returns theoretical lens and source populations for covariance tests."""
    monkeypatch.setattr(
        Covariance,
        "hankel_transform",
        lambda self, config: None,
    )

    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )

    zl = np.linspace(0.2, 0.8, 51)
    zs = np.linspace(0.1, 2.5, 241)

    lens = build_tomography(
        zl,
        np.exp(-zl),
        edges=[0.2, 0.8],
        method="specz",
        include_metadata=True,
    )

    source = build_tomography(
        zs,
        zs**2 * np.exp(-3.0 * zs),
        edges=[0.5, 1.0, 2.5],
        method="photoz",
        params={
            "scatter_scale": 0.1,
            "mean_offset": 0.0,
        },
        include_metadata=True,
    )

    return {
        "cosmo": cosmo,
        "tomography": {
            "lens_result": lens,
            "source_result": source,
            "lens_bin_centers": {0: 0.5},
            "bin_pairs": [(0, 0), (0, 1)],
            "lens_population_stats": {
                "comoving_density_per_bin": {0: 1e-4},
            },
            "source_population_stats": {
                "angular_density_per_bin": {0: 5.0, 1: 5.0},
            },
        },
        "rp_bin_edges": [1.0, 2.0, 5.0],
        "area_deg2": 1000.0,
        "sigma_e": 0.26,
        "k": np.geomspace(1e-3, 30.0, 128),
        "projection": {
            "pi": np.linspace(-3000.0, 3000.0, 601),
            "gm_window": np.exp(-0.5 * (np.linspace(-3000.0, 3000.0, 601) / 500.0) ** 2),
        },
    }


@pytest.mark.parametrize("source_bin", [0, 1])
def test_default_covariance_noise_normalization(
    pair_noise_builder_inputs,
    source_bin,
):
    """Tests that the default builder retains the legacy noise normalization."""
    builder = Covariance(**pair_noise_builder_inputs)
    ingredients = builder.pair_ingredients(0, source_bin)

    assert builder.pair_weighted_noise is False

    assert ingredients["shape_noise_amplitude"] == pytest.approx(
        ingredients["shape_noise"] * ingredients["sigma_crit_eff_squared"]
    )

    assert not builder._pair_noise_cache


@pytest.mark.parametrize("source_bin", [0, 1])
@pytest.mark.parametrize("perfect_redshifts", [False, True])
def test_covariance_pair_noise_normalization(
    pair_noise_builder_inputs,
    source_bin,
    perfect_redshifts,
):
    """Tests that covariance noise agrees with the theoretical pair normalization."""
    builder = Covariance(
        **pair_noise_builder_inputs,
        pair_weighted_noise=True,
        assume_perfect_redshifts=perfect_redshifts,
    )

    ingredients = builder.pair_ingredients(0, source_bin)

    zl = builder.z_lens
    nz = builder.lens_result.bins[0]

    moments = tomographic_source_moments(
        builder.cosmo,
        zl,
        builder.source_result,
        source_bin,
        h_ref=builder.h_ref,
        assume_perfect_redshifts=perfect_redshifts,
    )

    dm = (
        ccl.comoving_angular_distance(
            builder.cosmo,
            1.0 / (1.0 + zl),
        )
        * builder.h_ref
    )

    pair_weight = trapezoid(
        nz * moments["mean_squared_inverse"] / dm**2,
        x=zl,
    ) / trapezoid(nz, x=zl)

    n_source_sr = ingredients["n_eff_source_arcmin2"] * arcmin2_per_steradian()

    expected = ingredients["sigma_e"] ** 2 / (n_source_sr * pair_weight)

    assert np.isfinite(expected)
    assert expected > 0.0

    assert ingredients["shape_noise_amplitude"] == pytest.approx(
        expected,
        rel=1e-12,
    )


@pytest.mark.parametrize("source_bin", [0, 1])
def test_covariance_pair_noise_preserves_other_ingredients(
    pair_noise_builder_inputs,
    source_bin,
):
    """Tests that pair-weighted noise leaves other covariance ingredients unchanged."""
    legacy = Covariance(**pair_noise_builder_inputs)

    weighted = Covariance(
        **pair_noise_builder_inputs,
        pair_weighted_noise=True,
    )

    original = legacy.pair_ingredients(0, source_bin)
    modified = weighted.pair_ingredients(0, source_bin)

    assert original.keys() == modified.keys()

    for name in original:
        if name == "shape_noise_amplitude":
            continue

        np.testing.assert_equal(modified[name], original[name])


def test_covariance_pair_noise_responds_to_photoz(
    pair_noise_builder_inputs,
):
    """Tests that conditional photometric redshifts affect the noise amplitude."""
    photoz = Covariance(
        **pair_noise_builder_inputs,
        pair_weighted_noise=True,
    )

    perfect = Covariance(
        **pair_noise_builder_inputs,
        pair_weighted_noise=True,
        assume_perfect_redshifts=True,
    )

    for source_bin in (0, 1):
        actual = photoz.pair_ingredients(0, source_bin)
        exact = perfect.pair_ingredients(0, source_bin)

        assert not np.isclose(
            actual["shape_noise_amplitude"],
            exact["shape_noise_amplitude"],
            rtol=1e-4,
            atol=0.0,
        )


def test_covariance_pair_noise_cache(
    pair_noise_builder_inputs,
    monkeypatch,
):
    """Tests that repeated covariance calculations reuse pair noise amplitudes."""
    builder = Covariance(
        **pair_noise_builder_inputs,
        pair_weighted_noise=True,
    )

    first = builder.pair_ingredients(0, 0)

    def unexpected_moments(*args, **kwargs):
        """Rejects unnecessary recomputation of source moments."""
        raise AssertionError("Source moments were recomputed.")

    monkeypatch.setattr(
        "dsf.covariance.builder.tomographic_source_moments",
        unexpected_moments,
    )

    second = builder.pair_ingredients(0, 0)

    assert first["shape_noise_amplitude"] == second["shape_noise_amplitude"]

    assert builder._pair_noise_cache == {
        (0, 0): first["shape_noise_amplitude"],
    }


def test_covariance_analytical_defaults(covariance_builder_inputs):
    """Tests that analytical binning and noise are enabled by default."""
    builder = Covariance(**covariance_builder_inputs)

    assert builder.analytical_binning is True
    assert builder.analytical_noise is True
    assert builder.taper is False


@pytest.mark.parametrize("analytical_binning", [True, False])
@pytest.mark.parametrize("analytical_noise", [True, False])
def test_covariance_analytical_configuration(
    covariance_builder_inputs,
    monkeypatch,
    analytical_binning,
    analytical_noise,
):
    """Tests that analytical options are consumed by the covariance builder."""
    backend_config = {}

    def capture_config(self, config):
        backend_config.update(config)

    monkeypatch.setattr(
        Covariance,
        "hankel_transform",
        capture_config,
    )

    config = {
        "backend": "matrix_direct",
        "analytical_binning": analytical_binning,
        "analytical_noise": analytical_noise,
        "radial_weight_method": "gradient",
    }

    inputs = dict(covariance_builder_inputs)
    inputs["hankel"] = config

    builder = Covariance(**inputs)

    assert builder.analytical_binning is analytical_binning
    assert builder.analytical_noise is analytical_noise

    assert backend_config == {
        "backend": "matrix_direct",
        "radial_weight_method": "gradient",
    }

    assert config["analytical_binning"] is analytical_binning
    assert config["analytical_noise"] is analytical_noise
