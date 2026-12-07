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


@pytest.mark.parametrize("A_IA", [-1.0, 0.5, 1.0, 2.0])
def test_intrinsic_alignments_preserve_gravitational_spectra(
    grids,
    physical_cosmo,
    A_IA,
):
    """Tests that intrinsic alignments preserve gravitational spectra."""
    baseline = Model(**grids)
    modified = Model(
        **grids,
        intrinsic_alignments={
            "A_IA": A_IA,
            "b_g": 1.5,
        },
    )

    expected = baseline.power_spectra(physical_cosmo)
    actual = modified.power_spectra(physical_cosmo)

    assert set(actual) == set(expected) | {"pk_gi"}

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    for name in expected:
        np.testing.assert_allclose(
            actual[name](k, a, cosmo=physical_cosmo),
            expected[name](k, a, cosmo=physical_cosmo),
            rtol=1e-10,
            atol=0.0,
        )

    pk_gi = actual["pk_gi"](k, a, cosmo=physical_cosmo)

    assert np.all(np.isfinite(pk_gi))
    assert np.all(np.sign(pk_gi) == -np.sign(A_IA))


def test_intrinsic_alignment_amplitude_response(grids, physical_cosmo):
    """Tests that the galaxy-intrinsic spectrum scales with IA amplitude."""
    model = Model(
        **grids,
        intrinsic_alignments={
            "A_IA": 1.0,
            "b_g": 1.5,
        },
    )

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    baseline = model.power_spectra(physical_cosmo)
    reference = baseline["pk_gi"](k, a, cosmo=physical_cosmo)

    for amplitude in (-2.0, -1.0, 0.5, 2.0):
        spectra = model.power_spectra(
            physical_cosmo,
            A_IA=amplitude,
        )

        np.testing.assert_allclose(
            spectra["pk_gi"](k, a, cosmo=physical_cosmo),
            amplitude * reference,
            rtol=1e-10,
            atol=0.0,
        )

    assert model.intrinsic_alignments["A_IA"] == 1.0


def test_intrinsic_alignment_uses_evolving_halo_bias(grids, physical_cosmo):
    """Tests that intrinsic alignments use the evolving HOD galaxy bias."""
    model = Model(
        **grids,
        intrinsic_alignments={"A_IA": 1.0},
    )

    spectra = model.power_spectra(physical_cosmo)

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    pk_gi = spectra["pk_gi"](k, a, cosmo=physical_cosmo)
    pk_mm = physical_cosmo.get_nonlin_power()(
        k,
        a,
        cosmo=physical_cosmo,
    )

    growth = physical_cosmo.growth_factor(a)
    amplitude = 0.0134 * physical_cosmo["Omega_m"] / growth

    bias = -pk_gi / (amplitude[:, None] * pk_mm)

    assert np.all(np.isfinite(bias))
    assert np.all(bias > 0.0)

    np.testing.assert_allclose(
        bias,
        np.broadcast_to(bias[:, :1], bias.shape),
        rtol=1e-10,
        atol=0.0,
    )

    assert not np.allclose(bias[:, 0], bias[0, 0])


def test_intrinsic_alignment_explicit_bias_overrides_hod(grids, physical_cosmo):
    """Tests that explicit galaxy bias overrides the evolving HOD bias."""
    model = Model(
        **grids,
        intrinsic_alignments={"A_IA": 1.0},
    )

    spectra = model.power_spectra(
        physical_cosmo,
        b_g=2.0,
    )

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    pk_mm = physical_cosmo.get_nonlin_power()(
        k,
        a,
        cosmo=physical_cosmo,
    )

    growth = physical_cosmo.growth_factor(a)
    amplitude = 0.0134 * physical_cosmo["Omega_m"] / growth

    expected = -2.0 * amplitude[:, None] * pk_mm

    np.testing.assert_allclose(
        spectra["pk_gi"](k, a, cosmo=physical_cosmo),
        expected,
        rtol=1e-10,
        atol=0.0,
    )

    assert model.intrinsic_alignments == {"A_IA": 1.0}


@pytest.mark.parametrize(
    "alpha_lens",
    [
        1.0,
        1.5,
        [1.2, 1.5],
        ([0.0, 2.0], [1.0, 2.0]),
        {0: 1.2, 1: 1.5},
        {
            0: ([0.0, 2.0], [1.0, 2.0]),
            1: ([0.0, 2.0], [1.5, 2.5]),
        },
    ],
)
def test_model_magnification_configuration(grids, alpha_lens):
    """Tests that lens magnification supports tomographic slope configurations."""
    model = Model(
        **grids,
        magnification={"alpha_lens": alpha_lens},
    )

    assert model.magnification["alpha_lens"] == alpha_lens
    assert "alpha_lens" in model.forecastable_parameters


def test_model_magnification_disabled(grids):
    """Tests that lens magnification is disabled by default."""
    model = Model(**grids)

    assert model.magnification is None
    assert "alpha_lens" not in model.forecastable_parameters


def test_model_magnification_empty_configuration(grids):
    """Tests that magnification can be enabled with its default configuration."""
    model = Model(**grids, magnification={})

    assert model.magnification == {}
    assert "alpha_lens" in model.forecastable_parameters


def test_model_magnification_unknown_parameter(grids):
    """Tests that unknown magnification configuration parameters are rejected."""
    with pytest.raises(ValueError, match="Unknown magnification"):
        Model(
            **grids,
            magnification={"unknown": 1.0},
        )


def test_model_magnification_preserves_power_spectra(grids, physical_cosmo):
    """Tests that lens magnification does not modify the underlying power spectra."""
    baseline = Model(**grids).power_spectra(physical_cosmo)

    magnified = Model(
        **grids,
        magnification={"alpha_lens": 1.5},
    ).power_spectra(physical_cosmo)

    assert baseline.keys() == magnified.keys()

    k = np.geomspace(1e-3, 10.0, 32)
    a = np.array([0.6, 0.8, 1.0])

    for name in baseline:
        np.testing.assert_allclose(
            magnified[name](k, a),
            baseline[name](k, a),
            rtol=1e-12,
            atol=0.0,
        )


@pytest.mark.parametrize(
    "names",
    [
        {"A_IA"},
        {"alpha_lens"},
        {"A_IA_0", "A_IA_2"},
        {"alpha_lens_0", "alpha_lens_3"},
        {"A_IA_2", "alpha_lens_0", "log10Mmin_0"},
        set(),
    ],
)
def test_model_accepts_tomographic_forecast_parameters(names):
    """Tests that valid tomographic forecast parameter names are accepted."""
    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
        intrinsic_alignments={},
        magnification={},
    )

    model.validate_forecast_parameters(names)


@pytest.mark.parametrize(
    "names",
    [
        {"A_IA", "A_IA_0"},
        {"alpha_lens", "alpha_lens_0"},
        {"A_IA_-1"},
        {"A_IA_01"},
        {"A_IA_x"},
        {"alpha_lens_"},
        {"alpha_lens_1.5"},
        {"C1rhocrit_0"},
        {"b_g_0"},
        {"unknown"},
    ],
)
def test_model_rejects_invalid_tomographic_forecast_parameters(names):
    """Tests that invalid tomographic forecast parameter names are rejected."""
    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
        intrinsic_alignments={},
        magnification={},
    )

    with pytest.raises(ValueError):
        model.validate_forecast_parameters(names)


@pytest.mark.parametrize(
    "name",
    ["A_IA", "A_IA_0", "alpha_lens", "alpha_lens_0"],
)
def test_model_rejects_disabled_tomographic_forecast_parameters(name):
    """Tests that disabled systematics cannot be varied in forecasts."""
    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
    )

    with pytest.raises(ValueError, match="non-forecastable"):
        model.validate_forecast_parameters({name})


@pytest.mark.parametrize(
    "configuration",
    [
        1.0,
        [1.0, 1.0],
        np.array([1.0, 1.0]),
        {2: 1.0, 4: 1.0},
    ],
)
def test_model_resolves_partial_tomographic_overrides(configuration):
    """Tests that partial overrides preserve unvaried tomographic parameters."""
    from types import SimpleNamespace

    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
        intrinsic_alignments={"A_IA": configuration},
        magnification={"alpha_lens": [1.5, 2.0]},
    )

    tomography = {
        "lens_result": SimpleNamespace(bin_indices=[0, 3]),
        "source_result": SimpleNamespace(bin_indices=[2, 4]),
    }

    resolved = model.resolve_parameters(
        tomography,
        A_IA_4=2.5,
        alpha_lens_0=3.0,
        log10Mmin_0=12.5,
    )

    assert resolved == {
        "A_IA": {2: 1.0, 4: 2.5},
        "alpha_lens": {0: 3.0, 3: 2.0},
        "log10Mmin_0": 12.5,
    }

    repeated = model.resolve_parameters(
        tomography,
        A_IA_2=-1.0,
        alpha_lens_3=4.0,
    )

    assert repeated == {
        "A_IA": {2: -1.0, 4: 1.0},
        "alpha_lens": {0: 1.5, 3: 4.0},
    }

    assert resolved["A_IA"] == {2: 1.0, 4: 2.5}
    assert resolved["alpha_lens"] == {0: 3.0, 3: 2.0}


def test_model_preserves_unvaried_redshift_evolution():
    """Tests that per-bin overrides preserve evolution in unvaried bins."""
    from types import SimpleNamespace

    z = np.array([0.0, 0.5, 1.0])
    amplitude = np.array([1.0, 2.0, 3.0])

    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
        intrinsic_alignments={"A_IA": (z, amplitude)},
    )

    tomography = {
        "source_result": SimpleNamespace(bin_indices=[2, 4]),
    }

    resolved = model.resolve_parameters(tomography, A_IA_4=5.0)

    assert resolved["A_IA"][4] == 5.0

    np.testing.assert_array_equal(resolved["A_IA"][2][0], z)
    np.testing.assert_array_equal(resolved["A_IA"][2][1], amplitude)

    np.testing.assert_array_equal(model.intrinsic_alignments["A_IA"][0], z)
    np.testing.assert_array_equal(model.intrinsic_alignments["A_IA"][1], amplitude)


@pytest.mark.parametrize(
    "parameters",
    [
        {"A_IA_0": 1.0},
        {"A_IA_3": 1.0},
        {"alpha_lens_2": 2.0},
        {"alpha_lens_4": 2.0},
        {"A_IA_02": 1.0},
        {"A_IA_x": 1.0},
        {"A_IA_2": np.nan},
        {"alpha_lens_0": np.inf},
        {"A_IA": 1.0, "A_IA_2": 2.0},
        {"alpha_lens": 1.0, "alpha_lens_3": 2.0},
    ],
)
def test_model_rejects_invalid_tomographic_overrides(parameters):
    """Tests that invalid tomographic parameter overrides are rejected."""
    from types import SimpleNamespace

    model = Model(
        k_array=np.geomspace(1e-3, 30.0, 64),
        a_array=np.linspace(0.3, 1.0, 16),
        intrinsic_alignments={},
        magnification={},
    )

    tomography = {
        "lens_result": SimpleNamespace(bin_indices=[0, 3]),
        "source_result": SimpleNamespace(bin_indices=[2, 4]),
    }

    with pytest.raises(ValueError):
        model.resolve_parameters(tomography, **parameters)


@pytest.mark.parametrize("concentration", ["Duffy08", "Diemer15"])
@pytest.mark.parametrize("f_c", [0.5, 2.0])
def test_baryonic_nla_consistency(grids, physical_cosmo, concentration, f_c):
    """Tests that concentration rescaling preserves the NLA spectrum."""
    model = Model(
        **grids,
        halo={"concentration": concentration},
        galaxy_parameters={"log10Mmin_0": 12.5},
        baryons={"f_c": 1.0},
        intrinsic_alignments={"A_IA": 1.0},
    )

    baseline = model.power_spectra(physical_cosmo)
    modified = model.power_spectra(physical_cosmo, f_c=f_c)

    k = physical_cosmo["h"] * grids["k_array"]
    a = grids["a_array"]

    for name in ("pk_gm", "pk_gg", "pk_deltasigma"):
        expected = baseline[name](k, a, cosmo=physical_cosmo)
        actual = modified[name](k, a, cosmo=physical_cosmo)

        assert np.all(np.isfinite(actual))
        assert not np.allclose(actual, expected, rtol=1e-8, atol=0.0)

    np.testing.assert_allclose(
        modified["pk_gi"](k, a, cosmo=physical_cosmo),
        baseline["pk_gi"](k, a, cosmo=physical_cosmo),
        rtol=1e-8,
        atol=0.0,
    )

    assert model.baryons == {"f_c": 1.0}
