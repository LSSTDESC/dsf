"""Tests for the unified physical model configuration."""

import numpy as np
import pyccl as ccl
import pytest

import dsf
import dsf.modelling.model as model_module
from dsf import Model


@pytest.fixture
def grids():
    """Return valid power-spectrum grids."""
    return {
        "k_array": np.geomspace(1e-3, 30.0, 64),
        "a_array": np.linspace(0.3, 1.0, 16),
    }


def test_public_model():
    """Tests that Model is exposed through the public API."""
    from dsf.modelling import Model as ModellingModel

    assert dsf.Model is ModellingModel
    assert "Model" in dsf.__all__


@pytest.mark.parametrize(
    "configuration",
    [
        {"galaxy_parameters": {"unknown": 1.0}},
        {"baryons": {"unknown": 1.0}},
        {"intrinsic_alignments": {"unknown": 1.0}},
    ],
)
def test_unknown_configuration(grids, configuration):
    """Tests that unknown configuration parameters are rejected."""
    with pytest.raises(ValueError, match="Unknown"):
        Model(**grids, **configuration)


@pytest.mark.parametrize(
    "parameters",
    [
        {"unknown": 1.0},
        {"f_c": 0.8},
        {"A_IA": 1.0},
    ],
)
def test_invalid_overrides(grids, parameters):
    """Tests that unknown or disabled parameter overrides are rejected."""
    model = Model(**grids)

    with pytest.raises(ValueError, match="Unknown or disabled"):
        model.power_spectra(object(), **parameters)


def test_configuration_copies(grids):
    """Tests that Model copies its input grids and parameter mappings."""
    galaxy_parameters = {"log10Mmin_0": 12.5}
    baryons = {"f_c": 0.8}
    ia = {"A_IA": 1.0}

    model = Model(
        **grids,
        galaxy_parameters=galaxy_parameters,
        baryons=baryons,
        intrinsic_alignments=ia,
    )

    k_original = grids["k_array"].copy()
    a_original = grids["a_array"].copy()

    grids["k_array"][:] = 0.0
    grids["a_array"][:] = 0.0

    galaxy_parameters["log10Mmin_0"] = 15.0
    baryons["f_c"] = 2.0
    ia["A_IA"] = 5.0

    np.testing.assert_array_equal(model.k_array, k_original)
    np.testing.assert_array_equal(model.a_array, a_original)

    assert model.galaxy_parameters == {"log10Mmin_0": 12.5}
    assert model.baryons == {"f_c": 0.8}
    assert model.intrinsic_alignments == {"A_IA": 1.0}


def test_hod_forecastable_parameters(grids):
    """Tests that continuous HOD parameters are available for forecasts."""
    model = Model(**grids)

    assert {
        "log10Mmin_0",
        "log10Mmin_p",
        "log10M1_0",
        "siglnM_0",
        "alpha_0",
        "fc_0",
        "bg_0",
        "bmax_0",
    } <= model.forecastable_parameters


def test_configuration_parameters_are_not_forecastable(grids):
    """Tests that configuration options are excluded from forecast parameters."""
    model = Model(
        **grids,
        baryons={},
        intrinsic_alignments={},
    )

    assert model.forecastable_parameters.isdisjoint(
        {
            "concentration",
            "mass_def",
            "ns_independent",
            "is_number_counts",
            "a_pivot",
            "a_bias",
            "k_array",
            "a_array",
        }
    )


@pytest.mark.parametrize(
    "baryons,ia,expected",
    [
        (None, None, set()),
        ({}, None, {"f_c"}),
        (None, {}, {"A_IA", "C1rhocrit", "b_g"}),
        ({}, {}, {"f_c", "A_IA", "C1rhocrit", "b_g"}),
    ],
)
def test_systematics_forecastable_parameters(grids, baryons, ia, expected):
    """Tests that only enabled systematics expose forecast parameters."""
    baseline = Model(**grids)

    model = Model(
        **grids,
        baryons=baryons,
        intrinsic_alignments=ia,
    )

    assert (model.forecastable_parameters - baseline.forecastable_parameters) == expected


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_model_converts_wavenumbers(monkeypatch, grids, h_ref):
    """Tests that Model converts wavenumbers to native CCL units."""
    monkeypatch.setattr(
        model_module,
        "build_halo_components",
        lambda *, galaxy_parameters, **halo: galaxy_parameters,
    )
    monkeypatch.setattr(
        model_module,
        "halo_power_spectra",
        lambda cosmo, **kwargs: kwargs,
    )

    model = Model(**grids)
    result = model.power_spectra({"h": 0.7}, h_ref=h_ref)

    np.testing.assert_allclose(
        result["k_array"],
        h_ref * grids["k_array"],
    )
    np.testing.assert_array_equal(
        result["a_array"],
        grids["a_array"],
    )
    np.testing.assert_array_equal(
        model.k_array,
        grids["k_array"],
    )


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_model_converts_hod_masses(monkeypatch, grids, h_ref):
    """Tests that Model converts logarithmic HOD mass intercepts."""
    monkeypatch.setattr(
        model_module,
        "build_halo_components",
        lambda *, galaxy_parameters, **halo: galaxy_parameters,
    )
    monkeypatch.setattr(
        model_module,
        "halo_power_spectra",
        lambda cosmo, **kwargs: kwargs,
    )

    galaxy_parameters = {
        "log10Mmin_0": 12.5,
        "log10M0_0": 10.0,
        "log10M1_0": 13.5,
        "log10Mmin_p": 0.2,
        "log10M0_p": 0.3,
        "log10M1_p": 0.4,
        "siglnM_0": 0.5,
        "alpha_0": 1.1,
    }

    model = Model(**grids, galaxy_parameters=galaxy_parameters)
    result = model.power_spectra({"h": 0.7}, h_ref=h_ref)

    mass_names = {
        "log10Mmin_0",
        "log10M0_0",
        "log10M1_0",
    }

    for name, value in galaxy_parameters.items():
        expected = value - np.log10(h_ref) if name in mass_names else value
        assert result[name] == pytest.approx(expected)

    assert model.galaxy_parameters == galaxy_parameters


def test_model_preserves_native_hod_defaults(monkeypatch, grids):
    """Tests that omitted HOD masses retain native CCL defaults."""
    monkeypatch.setattr(
        model_module,
        "build_halo_components",
        lambda *, galaxy_parameters, **halo: galaxy_parameters,
    )
    monkeypatch.setattr(
        model_module,
        "halo_power_spectra",
        lambda cosmo, **kwargs: kwargs,
    )

    model = Model(**grids)
    result = model.power_spectra({"h": 0.67})

    assert "log10Mmin_0" not in result
    assert "log10M0_0" not in result
    assert "log10M1_0" not in result


@pytest.mark.parametrize("h", [0.5, 0.67, 0.8])
def test_model_uses_cosmology_h_by_default(monkeypatch, grids, h):
    """Tests that Model uses the cosmology's h by default."""
    monkeypatch.setattr(
        model_module,
        "build_halo_components",
        lambda *, galaxy_parameters, **halo: galaxy_parameters,
    )
    monkeypatch.setattr(
        model_module,
        "halo_power_spectra",
        lambda cosmo, **kwargs: kwargs,
    )

    model = Model(**grids, galaxy_parameters={"log10Mmin_0": 12.5})
    result = model.power_spectra({"h": h})

    np.testing.assert_allclose(
        result["k_array"],
        h * grids["k_array"],
    )
    assert result["log10Mmin_0"] == pytest.approx(12.5 - np.log10(h))


def test_model_mass_override_uses_reference_units(monkeypatch, grids):
    """Tests that overridden masses use the fixed reference units."""
    monkeypatch.setattr(
        model_module,
        "build_halo_components",
        lambda *, galaxy_parameters, **halo: galaxy_parameters,
    )
    monkeypatch.setattr(
        model_module,
        "halo_power_spectra",
        lambda cosmo, **kwargs: kwargs,
    )

    model = Model(**grids, galaxy_parameters={"log10Mmin_0": 12.5})

    result = model.power_spectra(
        {"h": 0.8},
        h_ref=0.67,
        log10Mmin_0=13.0,
    )

    assert result["log10Mmin_0"] == pytest.approx(13.0 - np.log10(0.67))
    assert model.galaxy_parameters["log10Mmin_0"] == 12.5


@pytest.mark.parametrize("h_ref", [0.0, -0.1, np.nan, np.inf])
def test_model_rejects_invalid_reference_h(grids, h_ref):
    """Tests that Model rejects invalid reference Hubble parameters."""
    model = Model(**grids)

    with pytest.raises(ValueError, match="h"):
        model.power_spectra({"h": 0.7}, h_ref=h_ref)


@pytest.mark.parametrize("mass", [np.nan, np.inf, -np.inf])
def test_model_rejects_non_finite_mass(grids, mass):
    """Tests that Model rejects non-finite logarithmic masses."""
    model = Model(**grids, galaxy_parameters={"log10Mmin_0": mass})

    with pytest.raises(ValueError, match="log10Mmin_0"):
        model.power_spectra({"h": 0.7})


@pytest.fixture
def physical_cosmo():
    """Return a cosmology for physical model consistency tests."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )


@pytest.mark.parametrize(
    "baryons,ia",
    [
        ({"f_c": 1.0}, None),
        (None, {"A_IA": 0.0}),
        ({"f_c": 1.0}, {"A_IA": 0.0}),
    ],
)
def test_neutral_systematics(grids, physical_cosmo, baryons, ia):
    """Tests that neutral systematics preserve all baseline spectra."""
    baseline = Model(**grids)
    modified = Model(
        **grids,
        baryons=baryons,
        intrinsic_alignments=ia,
    )

    expected = baseline.power_spectra(physical_cosmo)
    actual = modified.power_spectra(physical_cosmo)

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    assert actual.keys() == expected.keys()

    for name in expected:
        np.testing.assert_allclose(
            actual[name](k, a, cosmo=physical_cosmo),
            expected[name](k, a, cosmo=physical_cosmo),
            rtol=1e-10,
            atol=0.0,
        )


@pytest.mark.parametrize("f_c", [0.8, 1.2])
def test_baryonic_response(grids, physical_cosmo, f_c):
    """Tests that baryonic parameter variation changes halo spectra."""
    model = Model(**grids, baryons={"f_c": 1.0})

    baseline = model.power_spectra(physical_cosmo)
    modified = model.power_spectra(physical_cosmo, f_c=f_c)

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    for name in baseline:
        expected = baseline[name](k, a, cosmo=physical_cosmo)
        actual = modified[name](k, a, cosmo=physical_cosmo)

        assert np.all(np.isfinite(actual))
        assert np.linalg.norm(actual - expected) > 0.0

    assert model.baryons == {"f_c": 1.0}


def test_parameter_variation_and_recovery(grids, physical_cosmo):
    """Tests that repeated parameter variation preserves the fiducial model."""
    model = Model(
        **grids,
        galaxy_parameters={"log10Mmin_0": 12.5},
    )

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    baseline = model.power_spectra(physical_cosmo)

    for mass in [12.3, 12.7, 12.5, 13.0, 12.5]:
        spectra = model.power_spectra(
            physical_cosmo,
            log10Mmin_0=mass,
        )

        for name in baseline:
            expected = baseline[name](k, a, cosmo=physical_cosmo)
            actual = spectra[name](k, a, cosmo=physical_cosmo)

            assert np.all(np.isfinite(actual))

            if mass == 12.5:
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-10,
                    atol=0.0,
                )
            else:
                assert np.linalg.norm(actual - expected) > 0.0

    assert model.galaxy_parameters == {"log10Mmin_0": 12.5}


@pytest.mark.parametrize("omega_k", [-0.1, -0.05, 0.0, 0.05, 0.1])
def test_configurable_halo_curvature(grids, omega_k):
    """Tests that a compatible halo prescription supports curved cosmologies."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=omega_k,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    model = Model(
        **grids,
        halo={"mass_def": "200m"},
        galaxy_parameters={"log10Mmin_0": 12.5},
    )

    spectra = model.power_spectra(cosmo)

    for spectrum in spectra.values():
        values = spectrum(
            cosmo["h"] * grids["k_array"],
            grids["a_array"],
            cosmo=cosmo,
        )

        assert np.all(np.isfinite(values))


def test_native_halo_components(grids, physical_cosmo):
    """Tests that Model accepts externally constructed halo components."""
    from dsf.modelling.halo import (
        build_halo_components,
        halo_power_spectra,
    )

    components = build_halo_components(mass_def="200m")
    model = Model(**grids, **components)

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    expected = halo_power_spectra(
        physical_cosmo,
        k_array=k,
        a_array=a,
        **components,
    )

    actual = model.power_spectra(physical_cosmo)

    for name in expected:
        np.testing.assert_allclose(
            actual[name](k, a, cosmo=physical_cosmo),
            expected[name](k, a, cosmo=physical_cosmo),
            rtol=1e-10,
            atol=0.0,
        )


def test_alternative_galaxy_profile(grids, physical_cosmo):
    """Tests that Model supports alternative galaxy profile constructors."""
    model = Model(
        **grids,
        halo={"mass_def": "200m"},
        galaxy_profile_class=ccl.halos.HaloProfileNFW,
        galaxy_2pt_class=ccl.halos.Profile2pt,
        galaxy_2pt_parameters={"r_corr": 0.2},
    )

    spectra = model.power_spectra(physical_cosmo)

    assert model.forecastable_parameters == frozenset()
    assert set(spectra) == {"pk_deltasigma", "pk_gm", "pk_gg"}

    for spectrum in spectra.values():
        values = spectrum(
            physical_cosmo["h"] * grids["k_array"],
            grids["a_array"],
            cosmo=physical_cosmo,
        )

        assert np.all(np.isfinite(values))


def test_custom_profile_requires_two_point_class(grids):
    """Tests that custom profiles require a compatible two-point prescription."""
    with pytest.raises(ValueError, match="galaxy_2pt_class"):
        Model(
            **grids,
            galaxy_profile_class=ccl.halos.HaloProfileNFW,
        )


def test_explicit_forecast_parameters(grids):
    """Tests that galaxy forecast parameters can be explicitly selected."""
    model = Model(
        **grids,
        forecast_parameters={"log10Mmin_0", "alpha_0"},
    )

    assert model.forecastable_parameters == frozenset({"log10Mmin_0", "alpha_0"})


@pytest.mark.parametrize(
    "configuration",
    [
        {"forecast_parameters": {"unknown"}},
        {"log_mass_parameters": {"unknown"}},
    ],
)
def test_invalid_profile_parameter_configuration(grids, configuration):
    """Tests that unknown profile parameter declarations are rejected."""
    with pytest.raises(ValueError, match="Unknown"):
        Model(**grids, **configuration)


def test_native_profile_mass_units(monkeypatch, grids):
    """Tests that explicit native mass units disable logarithmic conversion."""
    monkeypatch.setattr(
        model_module,
        "build_halo_components",
        lambda *, galaxy_parameters, **halo: galaxy_parameters,
    )
    monkeypatch.setattr(
        model_module,
        "halo_power_spectra",
        lambda cosmo, **kwargs: kwargs,
    )

    model = Model(
        **grids,
        galaxy_parameters={"log10Mmin_0": 12.5},
        log_mass_parameters=set(),
    )

    result = model.power_spectra({"h": 0.67})

    assert result["log10Mmin_0"] == pytest.approx(12.5)


class CustomGalaxyProfile(ccl.halos.HaloProfileHOD):
    """Native HOD profile used to exercise custom model configuration."""


def test_custom_profile_parameter_variation(grids, physical_cosmo):
    """Tests that custom profile parameters vary without mutating the model."""
    model = Model(
        **grids,
        halo={"mass_def": "200m"},
        galaxy_profile_class=CustomGalaxyProfile,
        galaxy_2pt_class=ccl.halos.Profile2ptHOD,
        galaxy_parameters={"log10Mmin_0": 12.5},
        forecast_parameters={"log10Mmin_0"},
    )

    assert model.forecastable_parameters == frozenset({"log10Mmin_0"})

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    baseline = model.power_spectra(physical_cosmo)

    for mass in [12.3, 12.7, 13.0, 12.5]:
        spectra = model.power_spectra(
            physical_cosmo,
            log10Mmin_0=mass,
        )

        for name in baseline:
            expected = baseline[name](k, a, cosmo=physical_cosmo)
            actual = spectra[name](k, a, cosmo=physical_cosmo)

            assert np.all(np.isfinite(actual))

            if mass == 12.5:
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-10,
                    atol=0.0,
                )
            else:
                response = np.linalg.norm(actual - expected) / np.linalg.norm(expected)

                assert response > 1e-8

    assert model.galaxy_parameters == {"log10Mmin_0": 12.5}


def test_custom_profile_preserves_native_mass_units(grids, physical_cosmo):
    """Tests that custom profiles retain native constructor mass units."""
    from dsf.modelling.halo import (
        build_halo_components,
        halo_power_spectra,
    )

    model = Model(
        **grids,
        galaxy_profile_class=CustomGalaxyProfile,
        galaxy_2pt_class=ccl.halos.Profile2ptHOD,
        galaxy_parameters={"log10Mmin_0": 12.5},
    )

    h_ref = 0.8
    k = h_ref * grids["k_array"]
    a = grids["a_array"]

    components = build_halo_components(
        galaxy_parameters={"log10Mmin_0": 12.5},
    )

    expected = halo_power_spectra(
        physical_cosmo,
        k_array=k,
        a_array=a,
        **components,
    )

    actual = model.power_spectra(
        physical_cosmo,
        h_ref=h_ref,
    )

    for name in expected:
        np.testing.assert_allclose(
            actual[name](k, a, cosmo=physical_cosmo),
            expected[name](k, a, cosmo=physical_cosmo),
            rtol=1e-10,
            atol=0.0,
        )


class AmbiguousGalaxyProfile(ccl.halos.HaloProfileHOD):
    """Profile with a parameter shared by the baryonic configuration."""

    def __init__(self, *, mass_def, concentration, f_c=1.0):
        super().__init__(
            mass_def=mass_def,
            concentration=concentration,
            fc_0=f_c,
        )


def test_ambiguous_model_parameters(grids):
    """Tests that ambiguous galaxy and systematics parameters are rejected."""
    with pytest.raises(ValueError, match="Ambiguous model parameters"):
        Model(
            **grids,
            galaxy_profile_class=AmbiguousGalaxyProfile,
            galaxy_2pt_class=ccl.halos.Profile2ptHOD,
            baryons={"f_c": 1.0},
        )
