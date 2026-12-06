"""Scientific benchmarks for custom power-spectrum forecasts."""

import numpy as np
import pyccl as ccl
import pytest

from dsf import DataVector, Forecast, Tomography


def custom_power_spectra(*, cosmo, galaxy_bias):
    """Construct native CCL power spectra for a linear galaxy-bias model."""
    pk_mm = cosmo.get_nonlin_power()

    pk_gm = galaxy_bias * pk_mm
    pk_gg = galaxy_bias**2 * pk_mm

    rho_m = ccl.physical_constants.RHO_CRITICAL * cosmo["h"] ** 2 * cosmo["Omega_m"]

    return {
        "pk_deltasigma": rho_m * pk_gm,
        "pk_gm": pk_gm,
        "pk_gg": pk_gg,
    }


@pytest.fixture(scope="module")
def custom_forecast():
    """Construct a forecast using custom native CCL power spectra."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    edges = np.geomspace(2.0, 20.0, 6)
    radii = np.sqrt(edges[:-1] * edges[1:])

    return Forecast(
        cosmo=cosmo,
        pk2d_func=custom_power_spectra,
        theta0=[0.7, 1.5],
        parameter_names=["h", "galaxy_bias"],
        tomography=Tomography(),
        r=radii,
        rp_bin_edges=edges,
        area_deg2=1000.0,
        sigma_e=0.26,
        covariance_kwargs={
            "k": np.geomspace(1e-3, 30.0, 5000),
            "hankel": {
                "r_min": 0.5,
                "r_max": 25.0,
                "k_min": 0.01,
                "k_max": 30.0,
                "n_zeros": 5000,
                "taper": False,
            },
        },
        verbose=False,
    )


@pytest.mark.parametrize("galaxy_bias", [0.5, 1.0, 2.0, 3.0])
def test_custom_forecast_bias_scaling(custom_forecast, galaxy_bias):
    """Tests that the custom forecast preserves analytical linear bias scaling."""
    result = custom_forecast.forecast()

    actual = custom_forecast.model([0.7, galaxy_bias])
    expected = result["data_vector"] * galaxy_bias / 1.5

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-8,
        atol=0.0,
    )


@pytest.mark.parametrize("h", [0.65, 0.7, 0.75])
def test_custom_forecast_reference_h(custom_forecast, h):
    """Tests that custom spectra preserve fiducial reference units."""
    result = custom_forecast.forecast()

    covariance = result["cov"].copy()
    fiducial = result["data_vector"].copy()

    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=h,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    spectra = custom_power_spectra(
        cosmo=cosmo,
        galaxy_bias=1.5,
    )

    expected = DataVector(
        pk2d=spectra["pk_deltasigma"],
    ).stacked_delta_sigma(
        r=custom_forecast.r,
        tomography=result["tomography"],
        cosmo=cosmo,
        reference_cosmo=result["cosmo"],
        h_ref=0.7,
    )

    actual = custom_forecast.model([h, 1.5])

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-8,
        atol=0.0,
    )

    np.testing.assert_array_equal(result["cov"], covariance)
    np.testing.assert_array_equal(result["data_vector"], fiducial)

    assert custom_forecast.context()["h_ref"] == pytest.approx(0.7)
    assert custom_forecast.cosmo["h"] == pytest.approx(0.67)
