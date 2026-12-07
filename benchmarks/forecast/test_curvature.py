"""Scientific benchmarks for spatial curvature forecasts."""

import numpy as np
import pyccl as ccl
import pytest

from dsf import DataVector, Forecast, Model, Tomography


@pytest.fixture(scope="module")
def curvature_forecast():
    """Construct a physical HOD forecast with spatial curvature."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=0.0,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    model = Model(
        halo={"mass_def": "200m"},
        k_array=np.geomspace(1e-4, 50.0, 128),
        a_array=np.linspace(0.25, 1.0, 20),
        galaxy_parameters={
            "log10Mmin_0": 12.5,
            "log10M0_0": 11.5,
            "log10M1_0": 13.5,
        },
    )

    edges = np.geomspace(2.0, 20.0, 6)
    radii = np.sqrt(edges[:-1] * edges[1:])

    builder = Forecast(
        cosmo=cosmo,
        model=model,
        theta0=[0.0, 0.7, 12.5],
        parameter_names=["Omega_k", "h", "log10Mmin_0"],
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

    builder.prepare()

    return builder, model


@pytest.mark.parametrize(
    "omega_k",
    [-0.05, -0.01, 0.0, 0.01, 0.05],
)
def test_physical_curvature_response(curvature_forecast, omega_k):
    """Tests that curvature forecasts agree with standalone physical predictions."""
    builder, model = curvature_forecast
    result = builder.forecast()

    fiducial = result["data_vector"].copy()
    covariance = result["cov"].copy()
    original_cosmo = builder.cosmo.to_dict()

    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=omega_k,
        h=0.7,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    spectra = model.power_spectra(
        cosmo=cosmo,
        h_ref=0.7,
        log10Mmin_0=12.5,
    )

    expected = DataVector(
        pk2d=spectra["pk_deltasigma"],
    ).stacked_delta_sigma(
        r=builder.r,
        tomography=result["tomography"],
        cosmo=cosmo,
        reference_cosmo=result["cosmo"],
        h_ref=0.7,
    )

    actual = builder.model([omega_k, 0.7, 12.5])

    assert np.all(np.isfinite(actual))

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-8,
        atol=0.0,
    )

    relative_response = np.linalg.norm(actual - fiducial) / np.linalg.norm(fiducial)

    print(f"Omega_k={omega_k:+.3f}: relative response={relative_response:.8e}")

    if omega_k == 0.0:
        np.testing.assert_allclose(
            actual,
            fiducial,
            rtol=1e-8,
            atol=0.0,
        )
    else:
        assert relative_response > 1e-8

    np.testing.assert_array_equal(result["cov"], covariance)
    np.testing.assert_array_equal(result["data_vector"], fiducial)

    assert builder.context()["h_ref"] == pytest.approx(0.7)
    assert builder.cosmo.to_dict() == original_cosmo
    assert builder.forecast() is result
