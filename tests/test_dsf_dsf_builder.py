"""Unit tests for the DSF forecast builder."""

from types import SimpleNamespace

import numpy as np
import pytest

import dsf.forecast as forecast_module
from dsf.forecast import Forecast


def dummy_pk2d_func(*args, **kwargs):
    """Return dummy objects for each Pk2D spectrum."""
    return {
        "pk_deltasigma": {key: value for key, value in kwargs.items() if key != "cosmo"},
        "pk_gm": object(),
        "pk_gg": object(),
    }


def make_tomography():
    """Return deterministic tomography products for forecast-builder tests."""
    lens_result = SimpleNamespace(
        z=np.array([0.1, 0.2, 0.3, 0.4], dtype=float),
        bins={
            0: np.array([1.0, 2.0, 2.0, 1.0], dtype=float),
            1: np.array([0.5, 1.0, 1.0, 0.5], dtype=float),
        },
        metadata={
            "bins": {
                "bin_edges": np.array([0.1, 0.3, 0.5], dtype=float),
            },
        },
    )

    source_result = SimpleNamespace(
        z=np.array([0.4, 0.6, 0.8], dtype=float),
        bins={
            2: np.array([1.0, 1.0, 0.0], dtype=float),
            3: np.array([0.0, 1.0, 1.0], dtype=float),
            4: np.array([0.5, 1.0, 0.5], dtype=float),
        },
        metadata={},
    )

    return {
        "lens_result": lens_result,
        "source_result": source_result,
        "lens_population_stats": {"n_eff": 1.0},
        "source_population_stats": {"n_eff": 10.0},
        "bin_pairs": [(0, 2), (1, 3), (0, 4)],
        "lens_bin_centers": {0: 0.2, 1: 0.4},
        "source_bin_centers": {2: 0.5, 3: 0.7, 4: 0.9},
        "lens_shape_stats": {"ok": True},
        "source_shape_stats": {"ok": True},
    }


class DummyTomographyBuilder:
    """Minimal tomography-builder stand-in."""

    instances = []

    def __init__(self, **kwargs):
        """Store initialization keyword arguments."""
        self.kwargs = kwargs
        self.prepare_calls = []
        self.__class__.instances.append(self)

    def prepare_bins(self, *, cosmo=None, area_deg2=None, h_ref=None):
        """Return deterministic tomography products."""
        self.prepare_calls.append(
            {
                "cosmo": cosmo,
                "area_deg2": area_deg2,
                "h_ref": h_ref,
            }
        )
        return make_tomography()


class DummyDeltaSigmaCovarianceBuilder:
    """Minimal covariance-builder stand-in."""

    instances = []
    covariance_pairs = None

    def __init__(self, **kwargs):
        """Store initialization keyword arguments and gm calls."""
        self.kwargs = kwargs
        self.gm_calls = []
        self.__class__.instances.append(self)

    def gm_block_diagonal(self, bin_pairs):
        """Return a deterministic block-diagonal gm covariance."""
        self.gm_calls.append(list(bin_pairs))

        if self.__class__.covariance_pairs is None:
            cov_pairs = list(bin_pairs)
        else:
            cov_pairs = list(self.__class__.covariance_pairs)

        size = 3 * len(cov_pairs)
        return cov_pairs, np.eye(size, dtype=float)


class DummyDeltaSigmaCalculator:
    """Minimal Delta Sigma calculator stand-in."""

    instances = []

    def __init__(
        self,
        pk2d_func=None,
        *,
        model=None,
        pk2d=None,
        pk_gi=None,
        taper=False,
        taper_kwargs=None,
    ):
        """Store the supplied physical model or power-spectrum input."""
        self.model = model
        self.pk_gi = pk_gi
        self.pk2d_func = pk2d_func
        self.pk2d = pk2d
        self.taper = taper
        self.taper_kwargs = dict(taper_kwargs or {})
        self.calls = []
        self.stacked_calls = []
        self.__class__.instances.append(self)

    def delta_sigma_lens_bin(
        self,
        r,
        *,
        lens_dndz,
        cosmo,
        pk2d_kwargs,
        h_ref,
    ):
        """Return a deterministic Delta Sigma block for one lens bin."""
        self.calls.append(
            {
                "r": np.asarray(r, dtype=float).copy(),
                "lens_dndz": (
                    np.asarray(lens_dndz[0], dtype=float).copy(),
                    np.asarray(lens_dndz[1], dtype=float).copy(),
                ),
                "cosmo": cosmo,
                "h_ref": h_ref,
                "pk2d_kwargs": dict(pk2d_kwargs),
            }
        )

        lens_id = 1 if np.max(lens_dndz[1]) == 2.0 else 3
        amplitude = float(pk2d_kwargs.get("amplitude", 0.0))

        return np.full(np.size(r), lens_id + amplitude, dtype=float)

    def stacked_delta_sigma(
        self,
        r,
        tomography,
        cosmo,
        pk2d_kwargs=None,
        *,
        h_ref=None,
        reference_cosmo=None,
        spectra=None,
        **parameters,
    ):
        """Return stacked Delta Sigma profiles in tomography pair order."""
        self.stacked_calls.append(
            {
                "cosmo": cosmo,
                "reference_cosmo": reference_cosmo,
                "h_ref": h_ref,
                "tomography": tomography,
                "spectra": spectra,
                "parameters": dict(parameters),
            }
        )

        if self.model is not None:
            if spectra is None:
                spectra = self.model.tomographic_power_spectra(
                    cosmo=cosmo,
                    tomography=tomography,
                    h_ref=h_ref,
                    **parameters,
                )

            self.stacked_calls[-1]["evaluated_spectra"] = spectra
            pk2d_kwargs = spectra["pk_deltasigma"]

        elif self.pk2d is not None:
            pk2d_kwargs = self.pk2d
        else:
            pk2d_kwargs = self.pk2d_func(cosmo=cosmo, **(pk2d_kwargs or {}))

        lens_result = tomography["lens_result"]
        bin_pairs = tomography["bin_pairs"]

        lens_z = np.asarray(lens_result.z, dtype=float)

        unique_lens_bins = sorted({int(lens_bin) for lens_bin, _ in bin_pairs})
        block_by_lens_bin = {}

        for lens_bin in unique_lens_bins:
            block_by_lens_bin[lens_bin] = self.delta_sigma_lens_bin(
                r,
                lens_dndz=(lens_z, np.asarray(lens_result.bins[lens_bin], dtype=float)),
                cosmo=cosmo,
                pk2d_kwargs=pk2d_kwargs,
                h_ref=h_ref,
            )

        return np.concatenate([block_by_lens_bin[int(lens_bin)] for lens_bin, _ in bin_pairs])


@pytest.fixture
def patched_dependencies(monkeypatch):
    """Patch forecast-builder dependencies with deterministic dummies."""
    DummyTomographyBuilder.instances = []
    DummyDeltaSigmaCovarianceBuilder.instances = []
    DummyDeltaSigmaCovarianceBuilder.covariance_pairs = None
    DummyDeltaSigmaCalculator.instances = []

    monkeypatch.setattr(
        forecast_module,
        "Tomography",
        DummyTomographyBuilder,
    )
    monkeypatch.setattr(
        forecast_module,
        "Covariance",
        DummyDeltaSigmaCovarianceBuilder,
    )
    monkeypatch.setattr(
        forecast_module,
        "DataVector",
        DummyDeltaSigmaCalculator,
    )


def make_builder(**overrides):
    """Return a forecast builder with deterministic default inputs."""
    kwargs = {
        "cosmo": {"h": 0.7},
        "pk2d_func": dummy_pk2d_func,
        "theta0": np.array([1.0, 2.0], dtype=float),
        "parameter_names": ["alpha", "beta"],
        "r": np.array([7.0, 14.0, 21.0], dtype=float),
        "rp_bin_edges": np.array([5.0, 10.0, 17.0, 25.0], dtype=float),
        "area_deg2": 100.0,
        "verbose": False,
    }
    kwargs.update(overrides)
    return Forecast(**kwargs)


def test_forecast_accepts_configured_tomography(patched_dependencies):
    """Tests that Forecast uses the supplied tomography configuration."""
    from unittest.mock import Mock

    tomography = Mock()
    tomography.prepare_bins.return_value = make_tomography()

    builder = make_builder(tomography=tomography)

    assert builder.tomography is tomography
    tomography.prepare_bins.assert_not_called()

    forecast = builder.prepare()

    tomography.prepare_bins.assert_called_once()
    kwargs = tomography.prepare_bins.call_args.kwargs
    assert kwargs["h_ref"] == pytest.approx(kwargs["cosmo"]["h"])
    assert kwargs["area_deg2"] == builder.area_deg2
    assert kwargs["cosmo"] is forecast["context"]["cosmo"]
    assert forecast["bin_pairs"] == [(0, 2), (1, 3), (0, 4)]
    assert DummyTomographyBuilder.instances == []


def test_forecast_default_tomography(patched_dependencies):
    """Tests that Forecast uses the default tomography when none is supplied."""
    builder = make_builder()

    assert isinstance(builder.tomography, DummyTomographyBuilder)
    assert builder.tomography.kwargs == {}

    forecast = builder.prepare()

    assert forecast["bin_pairs"] == [(0, 2), (1, 3), (0, 4)]
    assert len(DummyTomographyBuilder.instances) == 1


def test_init_forwards_covariance_kwargs(patched_dependencies):
    """Tests that covariance settings are forwarded to the covariance builder."""
    builder = make_builder(
        covariance_kwargs={
            "k": np.array([0.01, 0.1, 1.0]),
            "hankel": {"taper": False},
        }
    )

    builder.prepare()

    kwargs = DummyDeltaSigmaCovarianceBuilder.instances[0].kwargs

    np.testing.assert_array_equal(kwargs["k"], [0.01, 0.1, 1.0])
    assert kwargs["hankel"] == {"taper": False}
    assert "nonlinear" not in kwargs


def test_prepare_builds_computed_covariance_and_stacked_data_vector(
    patched_dependencies,
):
    """Tests that prepare builds tomography, covariance, and the stacked data vector."""
    builder = make_builder()

    forecast = builder.prepare()

    expected_pairs = [(0, 2), (1, 3), (0, 4)]
    expected_data_vector = np.array(
        [
            1.0,
            1.0,
            1.0,
            3.0,
            3.0,
            3.0,
            1.0,
            1.0,
            1.0,
        ],
        dtype=float,
    )

    assert forecast["bin_pairs"] == expected_pairs
    assert forecast["cov_pairs"] == expected_pairs

    np.testing.assert_allclose(forecast["data_vector"], expected_data_vector)
    np.testing.assert_allclose(
        forecast["fiducial_data_vector"],
        expected_data_vector,
    )
    np.testing.assert_allclose(forecast["cov"], np.eye(9))

    cov_builder = DummyDeltaSigmaCovarianceBuilder.instances[0]
    assert cov_builder.gm_calls == [expected_pairs]

    calculator = DummyDeltaSigmaCalculator.instances[-1]
    assert len(calculator.calls) == 2

    lens_result = make_tomography()["lens_result"]

    for index in (0, 1):
        z, nz = calculator.calls[index]["lens_dndz"]
        np.testing.assert_array_equal(z, lens_result.z)
        np.testing.assert_array_equal(nz, lens_result.bins[index])

    np.testing.assert_allclose(calculator.calls[0]["r"], [7.0, 14.0, 21.0])

    np.testing.assert_allclose(calculator.calls[1]["r"], [7.0, 14.0, 21.0])


def test_prepare_reuses_supplied_covariance_without_computing_covariance(
    patched_dependencies,
):
    """Tests that prepare reuses a supplied covariance matrix."""
    builder = make_builder()
    supplied_covariance = 2.0 * np.eye(9, dtype=float)

    forecast = builder.prepare(covariance=supplied_covariance)

    np.testing.assert_allclose(forecast["cov"], supplied_covariance)
    assert forecast["cov_pairs"] == [(0, 2), (1, 3), (0, 4)]

    cov_builder = DummyDeltaSigmaCovarianceBuilder.instances[0]
    assert cov_builder.gm_calls == []


@pytest.mark.parametrize(
    ("bad_covariance", "message"),
    [
        (np.ones(9, dtype=float), "2D matrix"),
        (np.ones((8, 9), dtype=float), "square"),
        (
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, np.nan, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "non-finite",
        ),
    ],
)
def test_prepare_rejects_invalid_supplied_covariance(
    patched_dependencies,
    bad_covariance,
    message,
):
    """Tests that prepare rejects invalid supplied covariance matrices."""
    builder = make_builder()

    with pytest.raises(ValueError, match=message):
        builder.prepare(covariance=bad_covariance)


def test_prepare_rejects_covariance_pair_order_mismatch(patched_dependencies):
    """Tests that prepare rejects covariance pair ordering mismatches."""
    DummyDeltaSigmaCovarianceBuilder.covariance_pairs = [(0, 2), (0, 4), (1, 3)]

    builder = make_builder()

    with pytest.raises(RuntimeError, match="ordering does not match"):
        builder.prepare()


def test_forecast_uses_cached_products(patched_dependencies):
    """Tests that forecast returns cached products after the first preparation."""
    builder = make_builder()

    first = builder.forecast()
    second = builder.forecast()

    assert second is first
    assert len(DummyTomographyBuilder.instances) == 1
    assert len(DummyDeltaSigmaCovarianceBuilder.instances) == 1


def test_forecast_rejects_new_covariance_after_cache_exists(patched_dependencies):
    """Tests that forecast rejects a new covariance once products are cached."""
    builder = make_builder()
    builder.forecast()

    with pytest.raises(RuntimeError, match="already cached"):
        builder.forecast(covariance=np.eye(9, dtype=float))


def test_forecast_inputs_returns_model_theta0_and_covariance(patched_dependencies):
    """Tests that forecast_inputs returns the model, theta0, and covariance."""
    builder = make_builder()

    model, theta0, covariance = builder.forecast_inputs()

    assert model.__self__ is builder
    assert model.__func__ is Forecast.model
    np.testing.assert_allclose(theta0, [1.0, 2.0])
    np.testing.assert_allclose(covariance, np.eye(9))


def test_context_returns_shallow_copy_of_cached_context(patched_dependencies):
    """Tests that context returns a shallow copy of the cached context."""
    builder = make_builder()
    forecast = builder.prepare()

    context = builder.context()

    assert context is not forecast["context"]

    context["observable"] = "changed"

    assert forecast["context"]["observable"] == "delta_sigma"


def test_model_routes_physical_parameters(patched_dependencies):
    """Tests that model routes physical parameter overrides."""

    builder = make_builder(
        theta0=np.array([2.0], dtype=float),
        parameter_names=["amplitude"],
    )

    context = builder.prepare()["context"]
    data_vector = builder.model(np.array([5.0], dtype=float), context=context)

    expected = np.array(
        [
            6.0,
            6.0,
            6.0,
            8.0,
            8.0,
            8.0,
            6.0,
            6.0,
            6.0,
        ],
        dtype=float,
    )

    np.testing.assert_allclose(data_vector, expected)

    calculator = DummyDeltaSigmaCalculator.instances[-1]
    assert calculator.calls[-1]["pk2d_kwargs"] == {"amplitude": 5.0}


def test_init_does_not_evaluate_power_spectra(patched_dependencies):
    """Tests that initialization defers power-spectrum evaluation."""
    calls = []

    def pk2d_func(**kwargs):
        """Record power-spectrum evaluations."""
        calls.append(kwargs)
        return dummy_pk2d_func(**kwargs)

    builder = make_builder(pk2d_func=pk2d_func)

    assert calls == []

    builder.prepare()

    assert len(calls) == 1


def test_forecastkit_initializes_derivkit(patched_dependencies, monkeypatch):
    """Tests that forecastkit initializes DerivKit with the forecast inputs."""
    calls = []

    class DummyForecastKit:
        """Minimal DerivKit ForecastKit stand-in."""

        def __init__(self, function, theta0, cov):
            """Store the supplied forecast inputs."""
            calls.append((function, theta0, cov))

    monkeypatch.setattr(forecast_module, "ForecastKit", DummyForecastKit)

    builder = make_builder()
    fk = builder.forecastkit()

    assert isinstance(fk, DummyForecastKit)
    assert calls[0][0].__self__ is builder
    np.testing.assert_array_equal(calls[0][1], builder.theta0)
    np.testing.assert_array_equal(calls[0][2], np.eye(9))


def test_fisher_uses_derivkit_defaults(patched_dependencies, monkeypatch):
    """Tests that fisher delegates to DerivKit without additional arguments."""
    expected = np.array([[2.0, 0.5], [0.5, 3.0]])

    class DummyForecastKit:
        """Minimal DerivKit ForecastKit stand-in."""

        def __init__(self, function, theta0, cov):
            """Accept the forecast inputs."""

        def fisher(self):
            """Return a deterministic Fisher matrix."""
            return expected

    monkeypatch.setattr(forecast_module, "ForecastKit", DummyForecastKit)

    builder = make_builder()
    result = builder.fisher()

    np.testing.assert_array_equal(result, expected)


def test_dali_uses_derivkit_defaults(patched_dependencies, monkeypatch):
    """Tests that dali delegates to DerivKit without additional arguments."""
    expected = {"F": np.eye(2), "S": np.ones((2, 2, 2))}

    class DummyForecastKit:
        """Minimal DerivKit ForecastKit stand-in."""

        def __init__(self, function, theta0, cov):
            """Accept the forecast inputs."""

        def dali(self):
            """Return deterministic DALI tensors."""
            return expected

    monkeypatch.setattr(forecast_module, "ForecastKit", DummyForecastKit)

    builder = make_builder()
    result = builder.dali()

    assert result is expected


def test_model_inputs_maps_parameters_and_preserves_fixed_kwargs(patched_dependencies):
    """Tests automatic parameter mapping and fixed power-spectrum arguments."""
    builder = make_builder()
    builder.pk2d_kwargs = {"k_array": np.array([0.1, 1.0]), "log10Mmin_0": 0.0}
    builder.parameter_names = ["log10Mmin_0", "log10M1_0"]
    builder.theta0 = np.array([12.5, 13.5])

    result = builder._model_inputs(builder.theta0)

    assert result["cosmo"] is builder.cosmo
    np.testing.assert_array_equal(result["pk2d_kwargs"]["k_array"], [0.1, 1.0])
    assert result["pk2d_kwargs"]["log10Mmin_0"] == 12.5
    assert result["pk2d_kwargs"]["log10M1_0"] == 13.5


def test_forecast_preserves_fiducial_reference_h(patched_dependencies):
    """Tests that varying cosmology preserves the fiducial reference units."""

    import pyccl as ccl

    builder = make_builder(
        cosmo=ccl.Cosmology(
            Omega_c=0.25,
            Omega_b=0.05,
            h=0.6,
            n_s=0.96,
            sigma8=0.81,
            transfer_function="eisenstein_hu",
        ),
        theta0=np.array([0.7]),
        parameter_names=["h"],
    )

    forecast = builder.prepare()

    fiducial = DummyDeltaSigmaCalculator.instances[-1].stacked_calls[0]
    assert fiducial["cosmo"] is forecast["context"]["cosmo"]
    assert fiducial["reference_cosmo"] is forecast["context"]["cosmo"]

    assert forecast["context"]["h_ref"] == pytest.approx(0.7)
    assert forecast["context"]["cosmo"]["h"] == pytest.approx(0.7)

    cov_builder = DummyDeltaSigmaCovarianceBuilder.instances[0]
    assert cov_builder.kwargs["cosmo"]["h"] == pytest.approx(0.7)
    assert cov_builder.kwargs["h_ref"] == pytest.approx(0.7)

    tomography = DummyTomographyBuilder.instances[0]
    assert len(tomography.prepare_calls) == 1

    call = tomography.prepare_calls[0]
    assert call["cosmo"] is forecast["context"]["cosmo"]
    assert call["h_ref"] == pytest.approx(0.7)
    assert call["area_deg2"] == builder.area_deg2

    assert cov_builder.kwargs["tomography"] is forecast["tomography"]
    assert cov_builder.kwargs["cosmo"] is forecast["context"]["cosmo"]

    for h in (0.65, 0.75, 0.85):
        builder.model(np.array([h]))
        calculator = DummyDeltaSigmaCalculator.instances[-1]

        assert len(calculator.stacked_calls) == 1
        stacked_call = calculator.stacked_calls[0]
        assert stacked_call["reference_cosmo"] is forecast["context"]["cosmo"]
        assert stacked_call["cosmo"]["h"] == pytest.approx(h)
        assert stacked_call["h_ref"] == pytest.approx(0.7)
        assert stacked_call["tomography"] is forecast["tomography"]

        for call in calculator.calls:
            assert call["cosmo"]["h"] == pytest.approx(h)
            assert call["h_ref"] == pytest.approx(0.7)
            np.testing.assert_array_equal(call["r"], builder.r)

    assert len(tomography.prepare_calls) == 1
    assert len(DummyDeltaSigmaCovarianceBuilder.instances) == 1
    assert len(cov_builder.gm_calls) == 1
    assert builder.forecast() is forecast
    assert builder.context()["h_ref"] == pytest.approx(0.7)
    assert builder.cosmo["h"] == pytest.approx(0.6)


def test_forecast_accepts_configured_model(patched_dependencies):
    """Tests that Forecast evaluates the configured physical model."""
    from unittest.mock import Mock

    physical_model = Mock()
    physical_model.forecastable_parameters = frozenset({"amplitude"})
    physical_model.tomographic_power_spectra.side_effect = dummy_pk2d_func

    builder = make_builder(
        pk2d_func=None,
        model=physical_model,
        parameter_names=["amplitude"],
        theta0=np.array([2.0]),
        data_vector_kwargs={
            "taper": True,
            "taper_kwargs": {
                "large_k_lower": 1000.0,
                "large_k_upper": 10000.0,
            },
        },
    )

    assert builder.physical_model is physical_model
    physical_model.tomographic_power_spectra.assert_not_called()
    physical_model.validate_forecast_parameters.assert_called_once_with(
        {"amplitude"},
    )

    forecast = builder.prepare()

    calculator = forecast["calculator"]
    assert calculator.taper is True
    assert calculator.taper_kwargs == {
        "large_k_lower": 1000.0,
        "large_k_upper": 10000.0,
    }

    physical_model.tomographic_power_spectra.assert_called_once_with(
        cosmo=builder.cosmo,
        tomography=forecast["tomography"],
        h_ref=0.7,
        amplitude=2.0,
    )

    np.testing.assert_array_equal(
        forecast["data_vector"],
        np.repeat([3.0, 5.0, 3.0], 3),
    )

    result = builder.model(np.array([5.0]))

    varied_calculator = DummyDeltaSigmaCalculator.instances[-1]
    assert varied_calculator is not calculator
    assert varied_calculator.taper is True
    assert varied_calculator.taper_kwargs == calculator.taper_kwargs

    assert physical_model.tomographic_power_spectra.call_count == 2

    physical_model.tomographic_power_spectra.assert_called_with(
        cosmo=builder.cosmo,
        tomography=forecast["tomography"],
        h_ref=0.7,
        amplitude=5.0,
    )

    np.testing.assert_array_equal(
        result,
        np.repeat([6.0, 8.0, 6.0], 3),
    )


@pytest.mark.parametrize(
    "configuration",
    [
        {"model": None, "pk2d_func": None},
        {"model": object(), "pk2d_func": dummy_pk2d_func},
    ],
)
def test_forecast_rejects_ambiguous_model_inputs(patched_dependencies, configuration):
    """Tests that Forecast requires exactly one physical model input."""
    with pytest.raises(ValueError, match="Supply exactly one"):
        make_builder(**configuration)


@pytest.mark.parametrize("with_ia", [False, True])
def test_forecast_reuses_fiducial_model_spectra(patched_dependencies, with_ia):
    """Tests that fiducial preparation reuses a single spectrum evaluation."""
    from unittest.mock import Mock

    spectra = {
        "pk_deltasigma": {"amplitude": 2.0},
        "pk_gm": object(),
        "pk_gg": object(),
    }

    if with_ia:
        spectra["pk_gi"] = object()

    physical_model = Mock()
    physical_model.forecastable_parameters = frozenset({"amplitude"})
    physical_model.tomographic_power_spectra.return_value = spectra

    builder = make_builder(
        pk2d_func=None,
        model=physical_model,
        parameter_names=["amplitude"],
        theta0=np.array([2.0]),
    )

    forecast = builder.prepare()

    assert physical_model.tomographic_power_spectra.call_count == 1

    covariance_builder = forecast["covariance_builder"]
    calculator = forecast["calculator"]

    assert covariance_builder.kwargs["pk_gm"] is spectra["pk_gm"]
    assert covariance_builder.kwargs["pk_gg"] is spectra["pk_gg"]
    assert calculator.model is physical_model
    assert calculator.stacked_calls[0]["spectra"] is spectra
    assert calculator.stacked_calls[0]["evaluated_spectra"] is spectra
    assert calculator.stacked_calls[0]["parameters"] == {"amplitude": 2.0}


def test_forecast_routes_cosmological_and_hod_parameters(patched_dependencies):
    """Tests that cosmological and HOD parameters are routed separately."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )

    builder = make_builder(
        cosmo=cosmo,
        parameter_names=["Omega_m", "S8", "w0", "log10Mmin_0"],
        theta0=[0.32, 0.82, -0.9, 12.5],
    )

    result = builder._model_inputs(builder.theta0)

    actual_cosmo = result["cosmo"]

    assert actual_cosmo["Omega_m"] == pytest.approx(0.32)
    assert actual_cosmo["w0"] == pytest.approx(-0.9)

    s8 = actual_cosmo["sigma8"] * (actual_cosmo["Omega_m"] / 0.3) ** 0.5

    assert s8 == pytest.approx(0.82)
    assert result["pk2d_kwargs"] == {"log10Mmin_0": 12.5}
    assert actual_cosmo.to_dict()["transfer_function"] == "eisenstein_hu"


def test_forecast_reuses_cosmology_for_physical_parameters(patched_dependencies):
    """Tests that physical parameter variations reuse the reference cosmology."""
    builder = make_builder(
        parameter_names=["log10Mmin_0"],
        theta0=[12.5],
    )

    result = builder._model_inputs(np.array([13.0]))

    assert result["cosmo"] is builder.cosmo
    assert result["pk2d_kwargs"] == {"log10Mmin_0": 13.0}


@pytest.mark.parametrize(
    "names",
    [
        ["Omega_m", "Omega_c"],
        ["S8", "sigma8"],
        ["S8", "A_s"],
        ["sigma8", "A_s"],
    ],
)
def test_forecast_rejects_conflicting_cosmological_parameters(patched_dependencies, names):
    """Tests that conflicting cosmological parameterizations are rejected."""
    with pytest.raises(ValueError, match="cannot be varied together"):
        make_builder(
            parameter_names=names,
            theta0=[0.3, 0.8],
        )


def test_forecast_cosmology_evaluations_are_independent(patched_dependencies):
    """Tests that cosmological evaluations do not modify the reference cosmology."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )

    original = cosmo.to_dict()

    builder = make_builder(
        cosmo=cosmo,
        parameter_names=["Omega_m", "S8", "h", "m_nu"],
        theta0=[0.32, 0.82, 0.67, 0.06],
    )

    first = builder._model_inputs(builder.theta0)["cosmo"]

    builder._model_inputs(np.array([0.35, 0.85, 0.75, 0.15]))

    repeated = builder._model_inputs(builder.theta0)["cosmo"]

    assert first.to_dict() == repeated.to_dict()
    assert cosmo.to_dict() == original
    assert repeated["Omega_m"] == pytest.approx(0.32)


@pytest.mark.parametrize(
    "theta",
    [
        [1.0],
        [1.0, 2.0, 3.0],
        [1.0, np.nan],
        [1.0, np.inf],
        [[1.0, 2.0]],
    ],
)
def test_forecast_rejects_invalid_evaluation_vectors(patched_dependencies, theta):
    """Tests that invalid evaluation vectors are rejected."""
    builder = make_builder()

    with pytest.raises(ValueError):
        builder._model_inputs(np.asarray(theta))


@pytest.mark.parametrize(
    "parameter,configuration",
    [
        ("log10Mmin_0", {}),
        ("log10M1_0", {}),
        ("alpha_0", {}),
        ("Omega_m", {}),
        ("S8", {}),
        ("h", {}),
        ("f_c", {"baryons": {}}),
        ("A_IA", {"intrinsic_alignments": {}}),
        ("C1rhocrit", {"intrinsic_alignments": {}}),
        ("b_g", {"intrinsic_alignments": {}}),
    ],
)
def test_forecast_accepts_supported_parameters(patched_dependencies, parameter, configuration):
    """Tests that supported cosmological and physical parameters are accepted."""
    from dsf import Model

    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
        **configuration,
    )

    builder = make_builder(
        model=model,
        pk2d_func=None,
        parameter_names=[parameter],
        theta0=[1.0],
    )

    assert builder.parameter_names == (parameter,)


@pytest.mark.parametrize(
    "parameter",
    [
        "unknown",
        "f_c",
        "A_IA",
        "C1rhocrit",
        "b_g",
        "concentration",
        "mass_def",
        "ns_independent",
        "is_number_counts",
        "a_pivot",
        "a_bias",
        "k_array",
        "a_array",
    ],
)
def test_forecast_rejects_unsupported_model_parameters(patched_dependencies, parameter):
    """Tests that unknown, disabled, and configuration parameters are rejected."""
    from dsf import Model

    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
    )

    with pytest.raises(ValueError, match="non-forecastable"):
        make_builder(
            model=model,
            pk2d_func=None,
            parameter_names=[parameter],
            theta0=[1.0],
        )


@pytest.mark.parametrize("omega_k", [-0.1, -0.01, 0.0, 0.01, 0.1])
def test_forecast_accepts_curvature_parameter(patched_dependencies, omega_k):
    """Tests that Forecast routes spatial curvature to the cosmology."""
    import pyccl as ccl

    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )

    original = cosmo.to_dict()

    builder = make_builder(
        cosmo=cosmo,
        parameter_names=["Omega_k"],
        theta0=[0.0],
    )

    result = builder._model_inputs(np.array([omega_k]))

    assert result["cosmo"]["Omega_k"] == pytest.approx(omega_k)
    assert result["cosmo"]["h"] == pytest.approx(cosmo["h"])
    assert result["cosmo"]["sigma8"] == pytest.approx(cosmo["sigma8"])
    assert result["pk2d_kwargs"] == {}
    assert cosmo.to_dict() == original


def test_forecast_accepts_custom_model_parameters(patched_dependencies):
    """Tests that custom spectrum functions retain their parameter flexibility."""
    builder = make_builder(
        parameter_names=["custom_amplitude"],
        theta0=[1.0],
    )

    result = builder._model_inputs(np.array([2.0]))

    assert result["pk2d_kwargs"] == {"custom_amplitude": 2.0}


@pytest.mark.parametrize("parameters", [{}, {"alpha_0": 1.0}])
def test_forecast_rejects_redundant_model_configuration(patched_dependencies, parameters):
    """Tests that configured models reject redundant spectrum keyword arguments."""
    from dsf import Model

    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
    )

    with pytest.raises(ValueError, match="Configure fixed physical parameters"):
        make_builder(
            model=model,
            pk2d_func=None,
            pk2d_kwargs=parameters,
            parameter_names=["log10Mmin_0"],
            theta0=[12.5],
        )


def test_forecast_preserves_custom_fixed_parameters(patched_dependencies):
    """Tests that custom spectrum functions retain their fixed parameters."""
    builder = make_builder(
        pk2d_kwargs={"fixed_parameter": 3.0, "amplitude": 1.0},
        parameter_names=["amplitude"],
        theta0=[2.0],
    )

    result = builder._model_inputs(np.array([5.0]))

    assert result["pk2d_kwargs"] == {
        "fixed_parameter": 3.0,
        "amplitude": 5.0,
    }

    assert builder.pk2d_kwargs == {
        "fixed_parameter": 3.0,
        "amplitude": 1.0,
    }


@pytest.mark.parametrize("h", [0.65, 0.75, 0.85])
def test_forecast_preserves_model_reference_h(patched_dependencies, h):
    """Tests that physical model evaluations preserve fiducial reference units."""
    from unittest.mock import Mock

    import pyccl as ccl

    physical_model = Mock()
    physical_model.forecastable_parameters = frozenset({"log10Mmin_0"})
    physical_model.tomographic_power_spectra.side_effect = dummy_pk2d_func

    builder = make_builder(
        cosmo=ccl.Cosmology(
            Omega_c=0.25,
            Omega_b=0.05,
            h=0.6,
            n_s=0.96,
            sigma8=0.81,
            transfer_function="eisenstein_hu",
        ),
        pk2d_func=None,
        model=physical_model,
        theta0=[0.7, 12.5],
        parameter_names=["h", "log10Mmin_0"],
    )

    forecast = builder.prepare()

    fiducial = DummyDeltaSigmaCalculator.instances[-1].stacked_calls[0]
    assert fiducial["cosmo"] is forecast["context"]["cosmo"]
    assert fiducial["reference_cosmo"] is forecast["context"]["cosmo"]

    assert forecast["context"]["h_ref"] == pytest.approx(0.7)

    fiducial_call = physical_model.tomographic_power_spectra.call_args.kwargs

    assert fiducial_call["cosmo"]["h"] == pytest.approx(0.7)
    assert fiducial_call["h_ref"] == pytest.approx(0.7)
    assert fiducial_call["tomography"] is forecast["tomography"]
    assert fiducial_call["log10Mmin_0"] == pytest.approx(12.5)

    builder.model(np.array([h, 13.0]))

    assert physical_model.tomographic_power_spectra.call_count == 2

    varied_call = physical_model.tomographic_power_spectra.call_args.kwargs

    assert varied_call["cosmo"]["h"] == pytest.approx(h)
    assert varied_call["h_ref"] == pytest.approx(0.7)
    assert varied_call["tomography"] is forecast["tomography"]
    assert varied_call["log10Mmin_0"] == pytest.approx(13.0)

    assert builder.cosmo["h"] == pytest.approx(0.6)
    assert builder.context()["h_ref"] == pytest.approx(0.7)

    calculator = DummyDeltaSigmaCalculator.instances[-1]

    assert len(calculator.stacked_calls) == 1
    stacked_call = calculator.stacked_calls[0]
    assert stacked_call["reference_cosmo"] is forecast["context"]["cosmo"]
    assert stacked_call["cosmo"]["h"] == pytest.approx(h)
    assert stacked_call["h_ref"] == pytest.approx(0.7)
    assert stacked_call["tomography"] is forecast["tomography"]

    for call in calculator.calls:
        assert call["cosmo"]["h"] == pytest.approx(h)
        assert call["h_ref"] == pytest.approx(0.7)
        np.testing.assert_array_equal(call["r"], builder.r)


@pytest.mark.parametrize("h_ref", [None, 0.5, 0.7, 1.0])
def test_forecast_rejects_covariance_reference_h(patched_dependencies, h_ref):
    """Tests that Forecast controls the reference h automatically."""
    with pytest.raises(ValueError, match="determines h_ref automatically"):
        make_builder(covariance_kwargs={"h_ref": h_ref})


@pytest.mark.parametrize("parameter", ["h", "Omega_k", "sigma8"])
def test_forecast_rejects_ambiguous_parameters(patched_dependencies, parameter):
    """Tests that cosmological and model parameter collisions are rejected."""
    from unittest.mock import Mock

    physical_model = Mock()
    physical_model.forecastable_parameters = frozenset({parameter})

    with pytest.raises(
        ValueError,
        match="Ambiguous cosmological and model parameters",
    ):
        make_builder(
            model=physical_model,
            pk2d_func=None,
            parameter_names=[parameter],
            theta0=[1.0],
        )

    physical_model.power_spectra.assert_not_called()


@pytest.mark.parametrize(
    "parameter,fiducial,varied",
    [
        ("A_IA", 1.0, 2.0),
        ("C1rhocrit", 0.0134, 0.02),
        ("b_g", 1.5, 2.5),
    ],
)
def test_forecast_intrinsic_alignment_parameter_propagation(
    patched_dependencies,
    parameter,
    fiducial,
    varied,
):
    """Tests that IA parameter variations propagate to the theoretical data vector."""
    from unittest.mock import Mock

    gravitational = {"amplitude": 2.0}

    fiducial_spectra = {
        "pk_deltasigma": gravitational,
        "pk_gm": object(),
        "pk_gg": object(),
        "pk_gi": object(),
    }

    varied_spectra = {
        **fiducial_spectra,
        "pk_gi": object(),
    }

    physical_model = Mock()
    physical_model.forecastable_parameters = frozenset({parameter})
    physical_model.tomographic_power_spectra.side_effect = [
        fiducial_spectra,
        varied_spectra,
    ]

    builder = make_builder(
        pk2d_func=None,
        model=physical_model,
        parameter_names=[parameter],
        theta0=np.array([fiducial]),
    )

    forecast = builder.prepare()

    physical_model.tomographic_power_spectra.assert_called_once_with(
        cosmo=builder.cosmo,
        tomography=forecast["tomography"],
        h_ref=forecast["h_ref"],
        **{parameter: fiducial},
    )

    fiducial_call = forecast["calculator"].stacked_calls[0]
    assert fiducial_call["spectra"] is fiducial_spectra
    assert fiducial_call["parameters"] == {parameter: fiducial}

    builder.model(np.array([varied]))

    assert physical_model.tomographic_power_spectra.call_count == 2

    physical_model.tomographic_power_spectra.assert_called_with(
        cosmo=builder.cosmo,
        tomography=forecast["tomography"],
        h_ref=forecast["h_ref"],
        **{parameter: varied},
    )

    calculator = DummyDeltaSigmaCalculator.instances[-1]

    assert calculator.model is physical_model

    call = calculator.stacked_calls[-1]

    assert call["spectra"] is None
    assert call["evaluated_spectra"] is varied_spectra
    assert call["evaluated_spectra"]["pk_gi"] is varied_spectra["pk_gi"]
    assert call["evaluated_spectra"]["pk_deltasigma"] is gravitational
    assert call["parameters"] == {parameter: varied}

    assert call["cosmo"] is builder.cosmo
    assert call["reference_cosmo"] is forecast["cosmo"]
    assert call["h_ref"] == forecast["h_ref"]
    assert call["tomography"] is forecast["tomography"]


@pytest.mark.parametrize(
    "parameters",
    [
        ["A_IA_2", "A_IA_3"],
        ["alpha_lens_0", "alpha_lens_1"],
        ["A_IA_2", "alpha_lens_1"],
        ["A_IA", "alpha_lens"],
        ["A_IA_4", "log10Mmin_0"],
    ],
)
def test_forecast_forwards_tomographic_parameters(
    patched_dependencies,
    parameters,
):
    """Tests that Forecast delegates tomographic parameter overrides unchanged."""
    from unittest.mock import Mock

    physical_model = Mock()
    physical_model.forecastable_parameters = frozenset({"A_IA", "alpha_lens", "log10Mmin_0"})
    physical_model.tomographic_power_spectra.side_effect = dummy_pk2d_func

    fiducial = np.array([1.0, 2.0])
    varied = np.array([1.5, 2.5])

    builder = make_builder(
        pk2d_func=None,
        model=physical_model,
        parameter_names=parameters,
        theta0=fiducial,
    )

    physical_model.validate_forecast_parameters.assert_called_once_with(
        set(parameters),
    )

    forecast = builder.prepare()

    fiducial_parameters = dict(zip(parameters, fiducial, strict=True))

    physical_model.tomographic_power_spectra.assert_called_once_with(
        cosmo=forecast["cosmo"],
        tomography=forecast["tomography"],
        h_ref=forecast["h_ref"],
        **fiducial_parameters,
    )

    calculator = forecast["calculator"]
    assert calculator.model is physical_model

    fiducial_call = calculator.stacked_calls[0]

    assert fiducial_call["parameters"] == fiducial_parameters
    assert fiducial_call["spectra"] is not None

    result = builder.model(varied)

    varied_parameters = dict(zip(parameters, varied, strict=True))

    calculator = DummyDeltaSigmaCalculator.instances[-1]
    varied_call = calculator.stacked_calls[0]

    assert calculator.model is physical_model
    assert varied_call["parameters"] == varied_parameters
    assert varied_call["spectra"] is None
    assert varied_call["tomography"] is forecast["tomography"]
    assert varied_call["reference_cosmo"] is forecast["cosmo"]
    assert varied_call["h_ref"] == forecast["h_ref"]

    assert physical_model.tomographic_power_spectra.call_count == 2

    assert fiducial_call["parameters"] == fiducial_parameters
    assert result.shape == forecast["data_vector"].shape
    assert np.all(np.isfinite(result))

    assert len(DummyTomographyBuilder.instances) == 1
    assert len(DummyDeltaSigmaCovarianceBuilder.instances) == 1


@pytest.mark.parametrize(
    "r,edges,message",
    [
        ([7.0, 14.0], [5.0, 10.0, 17.0, 25.0], "len"),
        ([7.0, 14.0, 30.0], [5.0, 10.0, 17.0, 25.0], "corresponding"),
        ([4.0, 14.0, 21.0], [5.0, 10.0, 17.0, 25.0], "corresponding"),
        ([7.0, 11.0, 16.0], [5.0, 10.0, 17.0, 25.0], "corresponding"),
        ([7.0, 7.0, 21.0], [5.0, 10.0, 17.0, 25.0], "increasing"),
        ([0.0, 14.0, 21.0], [5.0, 10.0, 17.0, 25.0], "positive"),
        ([7.0, 14.0, 21.0], [5.0, 10.0, 10.0, 25.0], "increasing"),
        ([7.0, 14.0, 21.0], [0.0, 10.0, 17.0, 25.0], "positive"),
    ],
)
def test_forecast_rejects_invalid_radial_grids(
    patched_dependencies,
    r,
    edges,
    message,
):
    """Tests that Forecast rejects inconsistent or invalid radial grids."""
    with pytest.raises(ValueError, match=message):
        make_builder(r=r, rp_bin_edges=edges)


@pytest.mark.parametrize(
    "r,edges",
    [
        ([7.0], [5.0, 10.0]),
        ([5.0, 10.0, 17.0], [5.0, 10.0, 17.0, 25.0]),
        ([10.0, 17.0, 25.0], [5.0, 10.0, 17.0, 25.0]),
        ([7.0, 14.0, 21.0], [5.0, 10.0, 17.0, 25.0]),
    ],
)
def test_forecast_accepts_valid_radial_grids(
    patched_dependencies,
    r,
    edges,
):
    """Tests that Forecast accepts consistent representative radii and bin edges."""
    builder = make_builder(r=r, rp_bin_edges=edges)

    np.testing.assert_array_equal(builder.r, r)
    np.testing.assert_array_equal(builder.rp_bin_edges, edges)


@pytest.mark.parametrize("taper", [True, False])
def test_forecast_forwards_data_vector_kwargs(patched_dependencies, taper):
    """Tests that Forecast forwards projection settings to data vectors."""
    settings = {
        "large_k_lower": 1000.0,
        "large_k_upper": 10000.0,
    }

    builder = make_builder(
        data_vector_kwargs={
            "taper": taper,
            "taper_kwargs": settings,
        },
    )

    builder.prepare()

    calculator = DummyDeltaSigmaCalculator.instances[-1]

    assert calculator.taper is taper
    assert calculator.taper_kwargs == settings

    builder.model(builder.theta0 + 0.1)

    varied_calculator = DummyDeltaSigmaCalculator.instances[-1]

    assert varied_calculator is not calculator
    assert varied_calculator.taper is taper
    assert varied_calculator.taper_kwargs == settings


def test_forecast_preserves_default_projection_settings(patched_dependencies):
    """Tests that Forecast preserves the default projection configuration."""
    builder = make_builder()
    builder.prepare()

    calculator = DummyDeltaSigmaCalculator.instances[-1]

    assert calculator.taper is False
    assert calculator.taper_kwargs == {}


@pytest.mark.parametrize(
    "parameter",
    ["model", "pk2d", "pk_gi", "pk2d_func"],
)
def test_forecast_rejects_reserved_data_vector_kwargs(
    patched_dependencies,
    parameter,
):
    """Tests that numerical settings cannot override physical model inputs."""
    with pytest.raises(ValueError, match="Configure physical models"):
        make_builder(data_vector_kwargs={parameter: None})
