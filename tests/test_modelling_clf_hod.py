"""Tests for the Cacciato CLF halo occupation profile."""

import numpy as np
import pyccl as ccl
import pytest
from lfkit.lf import conditional_number_density
from lfkit.lf.models.cacciato import (
    cacciato_central_clf,
    cacciato_satellite_clf,
)

from dsf.modelling.clf_hod import HaloProfileCacciato


@pytest.fixture
def cosmo():
    """Return a fiducial CCL cosmology."""
    return ccl.CosmologyVanillaLCDM()


@pytest.fixture
def profile(cosmo):
    """Return a Cacciato halo occupation profile."""
    return HaloProfileCacciato(
        mass_def=ccl.halos.MassDef200c,
        concentration=ccl.halos.ConcentrationDuffy08(
            mass_def=ccl.halos.MassDef200c,
        ),
        m_bright=-24.0,
        m_faint=-19.0,
        h_ref=cosmo["h"],
    )


def test_central_occupation(profile):
    """Tests that central occupations agree with LFKit."""
    masses = np.geomspace(1e10, 1e15, 100)

    expected = conditional_number_density(
        masses,
        conditional_lf=cacciato_central_clf,
        m_bright=-24.0,
        m_faint=-19.0,
    )

    actual = profile._Nc(masses / profile.h_ref, 0.8)

    np.testing.assert_allclose(actual, expected)
    assert np.all(actual >= 0)
    assert np.all(actual <= 1 + 1e-10)


def test_satellite_occupation(profile):
    """Tests that satellite occupations agree with LFKit."""
    masses = np.geomspace(1e10, 1e15, 100)

    expected = conditional_number_density(
        masses,
        conditional_lf=cacciato_satellite_clf,
        m_bright=-24.0,
        m_faint=-19.0,
    )

    actual = profile._Ns(masses / profile.h_ref, 0.8)

    np.testing.assert_allclose(actual, expected)
    assert np.all(actual >= 0)


def test_fourier_profile(cosmo, profile):
    """Tests that the Fourier profile is finite and correctly shaped."""
    masses = np.geomspace(1e10, 1e15, 20)
    k = np.geomspace(1e-4, 1e2, 100)

    result = profile.fourier(cosmo, k, masses, 0.8)

    assert result.shape == (20, 100)
    assert np.isfinite(result).all()


def test_fourier_large_scale_limit(cosmo, profile):
    """Tests that the large-scale profile equals the total occupation."""
    masses = np.geomspace(1e10, 1e15, 20)
    a = 0.8

    expected = profile._Nc(masses, a) + profile._Ns(masses, a)
    actual = profile.fourier(cosmo, 1e-4, masses, a)

    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_pair_moment(cosmo, profile):
    """Tests that CCL returns the independent Poisson pair moment."""
    masses = np.geomspace(1e10, 1e15, 20)
    a = 0.8

    nc = profile._Nc(masses, a)
    ns = profile._Ns(masses, a)

    expected = 2 * nc * ns + ns**2

    actual = ccl.halos.Profile2ptHOD().fourier_2pt(
        cosmo,
        1e-4,
        masses,
        a,
        profile,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "scalar_mass, scalar_k, expected_shape",
    [
        (True, True, ()),
        (True, False, (10,)),
        (False, True, (5,)),
        (False, False, (5, 10)),
    ],
)
def test_fourier_shapes(cosmo, profile, scalar_mass, scalar_k, expected_shape):
    """Tests that scalar and array inputs follow CCL shape conventions."""
    masses = 1e12 if scalar_mass else np.geomspace(1e11, 1e14, 5)
    k = 0.1 if scalar_k else np.geomspace(1e-3, 1e1, 10)

    result = profile.fourier(cosmo, k, masses, 0.8)

    assert np.shape(result) == expected_shape


def test_profile_equality(profile):
    """Tests that profile equality distinguishes CLF parameters."""
    kwargs = {
        "mass_def": profile.mass_def,
        "concentration": profile.concentration,
        "m_bright": profile.m_bright,
        "m_faint": profile.m_faint,
        "h_ref": profile.h_ref,
    }

    identical = HaloProfileCacciato(**kwargs)
    different = HaloProfileCacciato(**kwargs, sigma_c=0.2)

    assert profile == identical
    assert profile != different


@pytest.mark.parametrize("h_ref", [0.0, -0.7, np.nan, np.inf])
def test_invalid_h_ref(profile, h_ref):
    """Tests that invalid reference Hubble parameters are rejected."""
    with pytest.raises(ValueError, match="h_ref"):
        HaloProfileCacciato(
            mass_def=profile.mass_def,
            concentration=profile.concentration,
            m_bright=-24.0,
            m_faint=-19.0,
            h_ref=h_ref,
        )


def test_invalid_magnitude_interval(profile):
    """Tests that reversed magnitude intervals are rejected."""
    with pytest.raises(ValueError, match="m_bright"):
        HaloProfileCacciato(
            mass_def=profile.mass_def,
            concentration=profile.concentration,
            m_bright=-19.0,
            m_faint=-24.0,
            h_ref=profile.h_ref,
        )


def test_number_density(cosmo, profile):
    """Tests that CCL returns a finite positive galaxy number density."""
    hmc = ccl.halos.HMCalculator(
        mass_def=profile.mass_def,
        mass_function="Tinker10",
        halo_bias="Tinker10",
    )

    density = profile.get_normalization(cosmo, 0.8, hmc=hmc)

    assert np.isfinite(density)
    assert density > 0

    masses = np.geomspace(1e10, 1e15, 20)
    assert profile.is_number_counts
    assert np.all(profile._Nc(masses, 0.8) >= 0)


@pytest.fixture
def clf_model():
    """Return a DSF model configured with the Cacciato profile."""
    from dsf import Model

    return Model(
        k_array=np.geomspace(1e-4, 1e2, 64),
        a_array=np.linspace(0.5, 1.0, 8),
        galaxy_profile_class=HaloProfileCacciato,
        galaxy_2pt_class=ccl.halos.Profile2ptHOD,
        galaxy_parameters={
            "m_bright": -24.0,
            "m_faint": -19.0,
        },
        forecast_parameters={
            "log_m1",
            "log_l0",
            "gamma1",
            "gamma2",
            "sigma_c",
            "alpha_s",
            "b0",
            "b1",
            "b2",
        },
    )


def test_clf_model_power_spectra(cosmo, clf_model):
    """Tests that the Cacciato model produces physical power spectra."""
    spectra = clf_model.power_spectra(cosmo)

    assert set(spectra) == {
        "pk_deltasigma",
        "pk_gm",
        "pk_gg",
    }

    k = clf_model.k_array * cosmo["h"]

    for pk in spectra.values():
        values = pk(k, 0.8, cosmo)

        assert values.shape == k.shape
        assert np.isfinite(values).all()
        assert np.all(values > 0)


def test_clf_model_density_weighting(cosmo, clf_model):
    """Tests that the galaxy-matter spectrum is correctly density weighted."""
    spectra = clf_model.power_spectra(cosmo)

    rho_m = cosmo.rho_x(1.0, "matter", is_comoving=True)

    a_gm, lk_gm, p_gm = spectra["pk_gm"].get_spline_arrays()
    a_ds, lk_ds, p_ds = spectra["pk_deltasigma"].get_spline_arrays()

    np.testing.assert_array_equal(a_gm, a_ds)
    np.testing.assert_array_equal(lk_gm, lk_ds)

    np.testing.assert_allclose(
        p_ds,
        rho_m * p_gm,
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "parameter, value",
    [
        ("log_m1", 11.4),
        ("log_l0", 10.1),
        ("gamma1", 3.3),
        ("gamma2", 0.3),
        ("sigma_c", 0.2),
        ("alpha_s", -1.1),
        ("b0", -1.1),
        ("b1", 1.6),
        ("b2", -0.2),
    ],
)
def test_clf_model_parameter_response(cosmo, clf_model, parameter, value):
    """Tests that CLF parameter variations modify the power spectra."""
    original = clf_model.galaxy_parameters.copy()

    fiducial = clf_model.power_spectra(cosmo)
    shifted = clf_model.power_spectra(
        cosmo,
        **{parameter: value},
    )

    k = clf_model.k_array * cosmo["h"]

    for name in ("pk_gm", "pk_gg"):
        fid = fiducial[name](k, 0.8, cosmo)
        varied = shifted[name](k, 0.8, cosmo)

        assert np.isfinite(varied).all()
        assert not np.allclose(fid, varied, rtol=1e-8, atol=0)

    assert clf_model.galaxy_parameters == original


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_clf_model_reference_units(cosmo, clf_model, h_ref):
    """Tests that reference units agree with direct halo construction."""
    from dsf.modelling.halo import (
        build_halo_components,
        halo_power_spectra,
    )

    actual = clf_model.power_spectra(
        cosmo,
        h_ref=h_ref,
        log_m1=11.4,
    )

    components = build_halo_components(
        galaxy_profile_class=HaloProfileCacciato,
        galaxy_2pt_class=ccl.halos.Profile2ptHOD,
        galaxy_parameters={
            "m_bright": -24.0,
            "m_faint": -19.0,
            "h_ref": h_ref,
            "log_m1": 11.4,
        },
    )

    k = clf_model.k_array * h_ref

    expected = halo_power_spectra(
        cosmo,
        k_array=k,
        a_array=clf_model.a_array,
        **components,
    )

    for name in expected:
        np.testing.assert_allclose(
            actual[name](k, 0.8, cosmo),
            expected[name](k, 0.8, cosmo),
            rtol=1e-10,
        )


def test_clf_model_default_reference_h(cosmo, clf_model):
    """Tests that the default reference h equals the cosmology h."""
    implicit = clf_model.power_spectra(cosmo)

    explicit = clf_model.power_spectra(
        cosmo,
        h_ref=cosmo["h"],
    )

    k = clf_model.k_array * cosmo["h"]

    for name in implicit:
        np.testing.assert_allclose(
            implicit[name](k, 0.8, cosmo),
            explicit[name](k, 0.8, cosmo),
            rtol=1e-10,
        )
