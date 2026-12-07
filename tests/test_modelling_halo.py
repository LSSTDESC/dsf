"""Tests for generic halo-model calculations."""

import numpy as np
import pyccl as ccl
import pytest

from dsf.modelling.halo import (
    build_halo_components,
    halo_galaxy_bias,
    halo_power_spectra,
)


@pytest.fixture
def cosmo():
    """Return a fiducial CCL cosmology."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )


@pytest.fixture
def grids():
    """Return valid native CCL grids."""
    return {
        "k_array": np.geomspace(1e-3, 10.0, 32),
        "a_array": np.linspace(0.5, 1.0, 10),
    }


@pytest.fixture
def components():
    """Return fresh halo-model components."""
    return build_halo_components(
        galaxy_parameters={"log10Mmin_0": 12.5},
    )


def test_fresh_components():
    """Tests that halo construction creates independent components."""
    first = build_halo_components()
    second = build_halo_components()

    for name in first:
        assert first[name] is not second[name]


@pytest.mark.parametrize("mass_def", ["200c", "200m"])
def test_configurable_mass_definition(mass_def):
    """Tests that the configured mass definition reaches the components."""
    components = build_halo_components(mass_def=mass_def)

    for name in ("hmc", "matter_profile", "galaxy_profile"):
        assert components[name].mass_def.name == mass_def


def test_hod_parameter_forwarding():
    """Tests that HOD parameters reach the native galaxy profile."""
    components = build_halo_components(
        galaxy_parameters={
            "log10Mmin_0": 12.5,
            "siglnM_0": 0.4,
        },
    )

    profile = components["galaxy_profile"]

    assert profile.log10Mmin_0 == pytest.approx(12.5)
    assert profile.siglnM_0 == pytest.approx(0.4)


@pytest.mark.parametrize("p_of_k_a", [None, "linear", "nonlinear"])
def test_halo_power_spectra_delegation(monkeypatch, cosmo, grids, components, p_of_k_a):
    """Tests that halo spectra use the supplied native CCL components."""
    calls = []

    def fake_halomod(cosmo, hmc, prof, **kwargs):
        calls.append((cosmo, hmc, prof, kwargs))
        return float(len(calls))

    monkeypatch.setattr(ccl.halos, "halomod_Pk2D", fake_halomod)

    result = halo_power_spectra(
        cosmo,
        **grids,
        **components,
        p_of_k_a=p_of_k_a,
    )

    assert len(calls) == 2

    for actual_cosmo, hmc, profile, kwargs in calls:
        assert actual_cosmo is cosmo
        assert hmc is components["hmc"]
        assert profile is components["galaxy_profile"]
        assert kwargs["p_of_k_a"] == p_of_k_a

        np.testing.assert_array_equal(
            kwargs["lk_arr"],
            np.log(grids["k_array"]),
        )
        np.testing.assert_array_equal(
            kwargs["a_arr"],
            grids["a_array"],
        )

    assert calls[0][3]["prof2"] is components["matter_profile"]
    assert calls[1][3]["prof_2pt"] is components["galaxy_2pt"]

    rho_m = cosmo.rho_x(1.0, "matter", is_comoving=True)

    assert result == {
        "pk_deltasigma": rho_m,
        "pk_gm": 1.0,
        "pk_gg": 2.0,
    }


def test_physical_halo_spectra(cosmo, grids, components):
    """Tests that halo spectra are finite and correctly density weighted."""
    spectra = halo_power_spectra(
        cosmo,
        **grids,
        **components,
    )

    assert set(spectra) == {"pk_deltasigma", "pk_gm", "pk_gg"}

    values = {
        name: spectrum(
            grids["k_array"],
            grids["a_array"],
            cosmo=cosmo,
        )
        for name, spectrum in spectra.items()
    }

    for value in values.values():
        assert np.all(np.isfinite(value))

    rho_m = cosmo.rho_x(1.0, "matter", is_comoving=True)

    np.testing.assert_allclose(
        values["pk_deltasigma"],
        rho_m * values["pk_gm"],
        rtol=1e-10,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "k_array",
    [
        np.array([0.0, 1.0]),
        np.array([-1.0, 1.0]),
        np.array([1.0, 0.1]),
        np.array([1.0, 1.0]),
        np.array([1.0, np.nan]),
        np.array([1.0]),
    ],
)
def test_invalid_wavenumbers(cosmo, grids, components, k_array):
    """Tests that invalid halo wavenumber grids are rejected."""
    with pytest.raises(ValueError):
        halo_power_spectra(
            cosmo,
            k_array=k_array,
            a_array=grids["a_array"],
            **components,
        )


@pytest.mark.parametrize(
    "a_array",
    [
        np.array([0.0, 1.0]),
        np.array([0.5, 1.1]),
        np.array([1.0, 0.5]),
        np.array([0.5, 0.5]),
        np.array([0.5, np.nan]),
        np.array([0.5]),
    ],
)
def test_invalid_scale_factor_grids(cosmo, grids, components, a_array):
    """Tests that invalid halo scale-factor grids are rejected."""
    with pytest.raises(ValueError):
        halo_power_spectra(
            cosmo,
            k_array=grids["k_array"],
            a_array=a_array,
            **components,
        )


@pytest.mark.parametrize("a", [0.5, 0.7, 1.0])
@pytest.mark.parametrize("ns_independent", [False, True])
def test_galaxy_bias_normalization(cosmo, a, ns_independent):
    """Tests that galaxy bias uses native CCL profile normalization."""
    components = build_halo_components(
        galaxy_parameters={
            "log10Mmin_0": 12.5,
            "ns_independent": ns_independent,
        },
    )

    hmc = components["hmc"]
    profile = components["galaxy_profile"]

    expected = hmc.I_1_1(cosmo, 1e-5, a, profile) / profile.get_normalization(cosmo, a, hmc=hmc)

    actual = halo_galaxy_bias(
        cosmo,
        a=a,
        hmc=hmc,
        galaxy_profile=profile,
    )

    assert actual == pytest.approx(expected)
    assert np.isfinite(actual)


@pytest.mark.parametrize("a", [0.0, -0.1, 1.1, np.nan, np.inf])
def test_invalid_bias_scale_factor(cosmo, components, a):
    """Tests that galaxy bias rejects invalid scale factors."""
    with pytest.raises(ValueError):
        halo_galaxy_bias(
            cosmo,
            a=a,
            hmc=components["hmc"],
            galaxy_profile=components["galaxy_profile"],
        )


@pytest.mark.parametrize("normalization", [0.0, -1.0, np.nan, np.inf])
def test_invalid_bias_normalization(cosmo, monkeypatch, normalization):
    """Tests that galaxy bias rejects invalid profile normalization."""
    components = build_halo_components()
    profile = components["galaxy_profile"]

    def fake_normalization(*args, **kwargs):
        return normalization

    monkeypatch.setattr(
        type(profile),
        "get_normalization",
        fake_normalization,
    )

    with pytest.raises(ValueError, match="normalization"):
        halo_galaxy_bias(
            cosmo,
            a=0.8,
            hmc=components["hmc"],
            galaxy_profile=profile,
        )


@pytest.mark.parametrize("concentration", ["Duffy08", "Diemer15"])
@pytest.mark.parametrize("f_c", [0.5, 1.0, 2.0])
def test_shared_halo_concentration(concentration, f_c):
    """Tests that matter and galaxy profiles share the rescaled concentration."""
    components = build_halo_components(
        concentration=concentration,
        f_c=f_c,
    )

    assert (
        components["matter_profile"].concentration
        is components["galaxy_profile"].concentration
    )


@pytest.mark.parametrize("a", [0.3, 0.7, 1.0])
@pytest.mark.parametrize("ns_independent", [False, True])
@pytest.mark.parametrize("concentration", ["Duffy08", "Diemer15"])
@pytest.mark.parametrize("f_c", [0.5, 2.0])
def test_galaxy_bias_concentration_independence(
    cosmo, a, ns_independent, concentration, f_c
):
    """Tests that large-scale galaxy bias is insensitive to concentration."""
    galaxy_parameters = {
        "log10Mmin_0": 12.5,
        "ns_independent": ns_independent,
    }

    baseline = build_halo_components(
        galaxy_parameters=galaxy_parameters,
    )

    modified = build_halo_components(
        concentration=concentration,
        f_c=f_c,
        galaxy_parameters=galaxy_parameters,
    )

    expected = halo_galaxy_bias(
        cosmo,
        a=a,
        hmc=baseline["hmc"],
        galaxy_profile=baseline["galaxy_profile"],
    )

    actual = halo_galaxy_bias(
        cosmo,
        a=a,
        hmc=modified["hmc"],
        galaxy_profile=modified["galaxy_profile"],
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-8, atol=0.0
    )
