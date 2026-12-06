"""End-to-end scientific consistency benchmarks for DSF forecasts."""

import numpy as np
import pyccl as ccl
import pytest

from dsf import Covariance, DataVector, Forecast, Model, Tomography


class CustomGalaxyProfile(ccl.halos.HaloProfileHOD):
    """Native HOD profile exercising the custom constructor pathway."""


@pytest.fixture(
    scope="module",
    params=["default", "multiple_bins", "custom_profile"],
)
def forecast_builder(request):
    """Construct a physical HOD forecast with real DSF components."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    profile_configuration = {}

    if request.param == "custom_profile":
        profile_configuration = {
            "galaxy_profile_class": CustomGalaxyProfile,
            "galaxy_2pt_class": ccl.halos.Profile2ptHOD,
            "forecast_parameters": {"log10Mmin_0"},
            "log_mass_parameters": {
                "log10Mmin_0",
                "log10M0_0",
                "log10M1_0",
            },
        }

    model = Model(
        **profile_configuration,
        k_array=np.geomspace(1e-4, 50.0, 128),
        a_array=np.linspace(0.25, 1.0, 20),
        galaxy_parameters={
            "log10Mmin_0": 12.5,
            "log10M0_0": 11.5,
            "log10M1_0": 13.5,
        },
    )

    if request.param in {"default", "custom_profile"}:
        tomography = Tomography()
    else:
        tomography = Tomography(
            lens={
                "survey": "lsst",
                "role": "lens",
                "year": "1",
                "fraction_mode": "selected",
                "overrides": {"bins": {"n_bins": 2}},
            },
            source={
                "survey": "lsst",
                "role": "source",
                "year": "1",
                "fraction_mode": "selected",
                "overrides": {"bins": {"n_bins": 3}},
            },
            overlap_threshold=1.0,
            source_behind_lens=True,
        )

        assert len(tomography.prepare_bins()["bin_pairs"]) > 1

    edges = np.geomspace(2.0, 20.0, 6)
    radii = np.sqrt(edges[:-1] * edges[1:])

    return Forecast(
        cosmo=cosmo,
        model=model,
        tomography=tomography,
        theta0=[0.7, 12.5],
        parameter_names=["h", "log10Mmin_0"],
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


@pytest.fixture(scope="module")
def prepared_forecast(forecast_builder):
    """Prepare the shared fiducial forecast products."""
    return forecast_builder.prepare()


def test_fiducial_forecast_consistency(
    forecast_builder,
    prepared_forecast,
):
    """Tests that fiducial forecast products are finite and consistently ordered."""
    result = prepared_forecast

    pairs = result["bin_pairs"]
    vector = result["data_vector"]
    covariance = result["cov"]

    size = len(pairs) * forecast_builder.r.size

    assert len(pairs) > 0
    assert result["cov_pairs"] == pairs
    assert vector.shape == (size,)
    assert covariance.shape == (size, size)

    assert np.all(np.isfinite(vector))
    assert np.all(np.isfinite(covariance))
    assert np.all(np.diag(covariance) > 0.0)

    np.testing.assert_allclose(
        covariance,
        covariance.T,
        rtol=1e-10,
        atol=0.0,
    )

    assert np.min(np.linalg.eigvalsh(covariance)) > 0.0

    assert result["h_ref"] == pytest.approx(0.7)
    assert result["cosmo"]["h"] == pytest.approx(0.7)

    print(f"Selected bin pairs: {pairs}")
    print(f"Data vector shape: {vector.shape}")
    print(f"Covariance shape: {covariance.shape}")
    print(f"Covariance condition number: {np.linalg.cond(covariance):.6e}")


def test_forecast_matches_standalone_components(
    forecast_builder,
    prepared_forecast,
):
    """Tests that Forecast agrees with standalone DSF calculations."""
    result = prepared_forecast
    builder = forecast_builder

    cosmo = result["cosmo"]
    h_ref = result["h_ref"]

    tomography = builder.tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=builder.area_deg2,
        h_ref=h_ref,
    )

    spectra = builder.physical_model.power_spectra(
        cosmo=cosmo,
        h_ref=h_ref,
        log10Mmin_0=12.5,
    )

    vector = DataVector(
        pk2d=spectra["pk_deltasigma"],
    ).stacked_delta_sigma(
        r=builder.r,
        tomography=tomography,
        cosmo=cosmo,
        h_ref=h_ref,
    )

    covariance_builder = Covariance(
        cosmo=cosmo,
        tomography=tomography,
        rp_bin_edges=builder.rp_bin_edges,
        area_deg2=builder.area_deg2,
        sigma_e=builder.sigma_e,
        h_ref=h_ref,
        pk_gg=spectra["pk_gg"],
        pk_gm=spectra["pk_gm"],
        **builder.covariance_kwargs,
    )

    pairs, covariance = covariance_builder.gm_block_diagonal(
        bin_pairs=tomography["bin_pairs"],
    )

    assert list(pairs) == result["bin_pairs"]

    np.testing.assert_allclose(
        vector,
        result["data_vector"],
        rtol=1e-8,
        atol=0.0,
    )

    np.testing.assert_allclose(
        covariance,
        result["cov"],
        rtol=1e-8,
        atol=0.0,
    )

    for sample in ("lens", "source"):
        key = f"{sample}_population_stats"

        actual = result[key]
        expected = tomography[key]

        for quantity in (
            "volume_per_bin",
            "total_count_per_bin",
            "angular_density_per_bin",
            "comoving_density_per_bin",
        ):
            assert actual[quantity] == pytest.approx(
                expected[quantity],
                rel=1e-8,
            )


def test_forecast_parameter_evaluation(
    forecast_builder,
    prepared_forecast,
):
    """Tests that parameter evaluations preserve the fiducial forecast context."""
    builder = forecast_builder
    result = prepared_forecast

    fiducial = result["data_vector"].copy()
    covariance = result["cov"].copy()

    evaluations = [
        [0.65, 12.5],
        [0.75, 12.5],
        [0.7, 12.3],
        [0.7, 12.7],
    ]

    for h, mass in evaluations:
        theta = np.array([h, mass])

        actual = builder.model(theta)

        cosmo = ccl.Cosmology(
            Omega_c=0.25,
            Omega_b=0.05,
            h=h,
            n_s=0.96,
            sigma8=0.81,
            transfer_function="eisenstein_hu",
            matter_power_spectrum="halofit",
        )

        spectra = builder.physical_model.power_spectra(
            cosmo=cosmo,
            h_ref=0.7,
            log10Mmin_0=mass,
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

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-8,
            atol=0.0,
        )

        assert np.all(np.isfinite(actual))
        assert not np.allclose(actual, fiducial, rtol=1e-5, atol=0.0)

        print(
            f"h={h:.2f}, log10Mmin_0={mass:.2f}: "
            f"relative response="
            f"{np.linalg.norm(actual - fiducial) / np.linalg.norm(fiducial):.6e}"
        )

    recovered = builder.model(builder.theta0)

    np.testing.assert_allclose(
        recovered,
        fiducial,
        rtol=1e-8,
        atol=0.0,
    )

    np.testing.assert_array_equal(result["cov"], covariance)
    np.testing.assert_array_equal(result["data_vector"], fiducial)

    assert builder.forecast() is result
    assert builder.context()["h_ref"] == pytest.approx(0.7)
    assert builder.cosmo["h"] == pytest.approx(0.67)
    assert builder.physical_model.galaxy_parameters["log10Mmin_0"] == 12.5


def test_derivkit_integration(forecast_builder, prepared_forecast):
    """Tests that DSF forecast products support Fisher and DALI calculations."""
    if len(prepared_forecast["bin_pairs"]) != 1:
        pytest.skip("Single-pair integration benchmark.")

    vector = prepared_forecast["data_vector"].copy()
    covariance = prepared_forecast["cov"].copy()

    kit = forecast_builder.forecastkit()
    n_parameters = forecast_builder.theta0.size

    fisher = kit.fisher(
        method="finite",
        stepsize=1e-2,
        num_points=3,
    )

    dali = kit.dali(
        method="finite",
        forecast_order=2,
        stepsize=1e-2,
        num_points=3,
    )

    assert fisher.shape == (n_parameters, n_parameters)
    assert np.all(np.isfinite(fisher))

    np.testing.assert_allclose(fisher, fisher.T)

    assert set(dali) == {1, 2}
    assert dali[1][0].shape == (n_parameters,) * 2
    assert dali[2][0].shape == (n_parameters,) * 3
    assert dali[2][1].shape == (n_parameters,) * 4

    for multiplet in dali.values():
        for tensor in multiplet:
            assert np.all(np.isfinite(tensor))

    np.testing.assert_array_equal(prepared_forecast["data_vector"], vector)
    np.testing.assert_array_equal(prepared_forecast["cov"], covariance)


def test_combined_systematics_forecast():
    """Tests that Forecast connects physical systematics and Gaussian covariance."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    model = Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
        intrinsic_alignments={"A_IA": 1.0},
        magnification={"alpha_lens": 2.0},
    )

    zl = np.linspace(0.2, 0.8, 51)
    zs = np.linspace(0.1, 2.5, 241)

    tomography = Tomography(
        lens={
            "z": zl,
            "nz": np.exp(-zl),
            "config": {
                "kind": "specz",
                "bins": {
                    "scheme": "equipopulated",
                    "n_bins": 1,
                },
                "sample_properties": {
                    "number_density": {
                        "n_gal_comoving_h3_mpc3": 3e-4,
                    },
                },
            },
        },
        source={
            "z": zs,
            "nz": zs**2 * np.exp(-3.0 * zs),
            "config": {
                "kind": "photoz",
                "bins": {
                    "scheme": "equipopulated",
                    "n_bins": 2,
                },
                "uncertainties": {
                    "scatter_scale": 0.1,
                    "mean_offset": 0.0,
                },
                "sample_properties": {
                    "number_density": {
                        "n_gal_arcmin2": 20.0,
                        "fraction_mode": "parent",
                    },
                },
            },
        },
        overlap_threshold=1.0,
        source_behind_lens=True,
    )

    edges = np.geomspace(2.0, 20.0, 6)
    radii = np.sqrt(edges[:-1] * edges[1:])

    builder = Forecast(
        cosmo=cosmo,
        model=model,
        tomography=tomography,
        theta0=[1.0, 2.0],
        parameter_names=["A_IA", "alpha_lens"],
        r=radii,
        rp_bin_edges=edges,
        area_deg2=1000.0,
        sigma_e=0.26,
        covariance_kwargs={
            "pair_weighted_noise": True,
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

    result = builder.prepare()

    fiducial = result["data_vector"].copy()
    covariance = result["cov"].copy()

    assert len(result["bin_pairs"]) > 0
    assert result["bin_pairs"] == result["cov_pairs"]

    size = len(result["bin_pairs"]) * radii.size

    assert fiducial.shape == (size,)
    assert covariance.shape == (size, size)
    assert np.all(np.isfinite(fiducial))
    assert np.all(np.isfinite(covariance))

    np.testing.assert_allclose(covariance, covariance.T, rtol=1e-10, atol=0.0)
    assert np.min(np.linalg.eigvalsh(covariance)) > 0.0

    no_ia = builder.model([0.0, 2.0])
    no_mag = builder.model([1.0, 1.0])
    baseline = builder.model([0.0, 1.0])

    for vector in (no_ia, no_mag, baseline):
        assert vector.shape == fiducial.shape
        assert np.all(np.isfinite(vector))

    assert not np.allclose(fiducial, no_ia)
    assert not np.allclose(fiducial, no_mag)

    np.testing.assert_allclose(
        builder.model(builder.theta0),
        fiducial,
        rtol=1e-10,
        atol=0.0,
    )

    np.testing.assert_array_equal(result["data_vector"], fiducial)
    np.testing.assert_array_equal(result["cov"], covariance)

    print(f"\nSelected bin pairs: {result['bin_pairs']}")
    print(f"Data vector shape: {fiducial.shape}")
    print(f"Covariance shape: {covariance.shape}")

    for name, vector in (
        ("IA", no_ia),
        ("Magnification", no_mag),
        ("Combined systematics", baseline),
    ):
        response = np.linalg.norm(fiducial - vector) / np.linalg.norm(baseline)
        print(f"{name}: relative response={response:.6e}")
