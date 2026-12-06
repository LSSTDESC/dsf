"""Scientific benchmarks for covariance reference-h consistency."""

import numpy as np
import pyccl as ccl
import pytest

from dsf import Covariance, Tomography


@pytest.fixture(scope="module")
def cosmo():
    """Return a fixed physical cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )


@pytest.fixture(scope="module")
def tomography():
    """Return tomography with fixed angular number densities."""
    prepared = Tomography().prepare_bins()

    prepared["lens_population_stats"] = {
        "angular_density_per_bin": {index: 0.1 for index in prepared["lens_result"].bins}
    }

    return prepared


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_covariance_lens_ingredient_scaling(cosmo, tomography, h_ref):
    """Tests that lens ingredients transform consistently with reference h."""
    k = np.geomspace(1e-3, 10.0, 128)
    edges = np.geomspace(1.0, 30.0, 6)

    reference = Covariance(
        cosmo=cosmo,
        tomography=tomography,
        rp_bin_edges=edges,
        area_deg2=1000.0,
        sigma_e=0.26,
        k=k,
        h_ref=1.0,
    )

    actual = Covariance(
        cosmo=cosmo,
        tomography=tomography,
        rp_bin_edges=edges * h_ref,
        area_deg2=1000.0,
        sigma_e=0.26,
        k=k / h_ref,
        h_ref=h_ref,
    )

    lens_index = tomography["bin_pairs"][0][0]

    ref = reference.lens_ingredients(lens_index)
    result = actual.lens_ingredients(lens_index)

    powers = {
        "volume": 3,
        "pk_mm": 3,
        "pk_gg": 3,
        "pk_gm": 3,
        "shot_noise": 3,
        "dm_eff": 1,
        "delta_pi_gg": 1,
    }

    for key, exponent in powers.items():
        np.testing.assert_allclose(
            result[key],
            ref[key] * h_ref**exponent,
            rtol=1e-7,
            atol=0.0,
            err_msg=f"Inconsistent reference-h scaling for {key}",
        )

    assert actual.rho_crit == pytest.approx(reference.rho_crit / h_ref**2)


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_covariance_pair_ingredient_scaling(cosmo, tomography, h_ref):
    """Tests that pair ingredients transform consistently with reference h."""
    k = np.geomspace(1e-3, 10.0, 128)
    edges = np.geomspace(1.0, 30.0, 6)

    pi = np.linspace(-5000.0, 5000.0, 4001)
    window = np.exp(-0.5 * (pi / 500.0) ** 2)

    reference = Covariance(
        cosmo=cosmo,
        tomography=tomography,
        rp_bin_edges=edges,
        area_deg2=1000.0,
        sigma_e=0.26,
        k=k,
        h_ref=1.0,
        projection={
            "pi": pi,
            "gm_window": window,
        },
    )

    actual = Covariance(
        cosmo=cosmo,
        tomography=tomography,
        rp_bin_edges=edges * h_ref,
        area_deg2=1000.0,
        sigma_e=0.26,
        k=k / h_ref,
        h_ref=h_ref,
        projection={
            "pi": pi * h_ref,
            "gm_window": window,
        },
    )

    lens_index, source_index = tomography["bin_pairs"][0]

    ref = reference.pair_ingredients(lens_index, source_index)
    result = actual.pair_ingredients(lens_index, source_index)

    powers = {
        "volume": 3,
        "pk_mm": 3,
        "pk_gg": 3,
        "pk_gm": 3,
        "shot_noise": 3,
        "shape_noise": 2,
        "delta_pi_gg": 1,
        "delta_pi_gm_squared_window": 1,
        "delta_pi_gm_gg": 1,
        "sigma_crit_squared_average": -2,
    }

    for key, exponent in powers.items():
        np.testing.assert_allclose(
            result[key],
            ref[key] * h_ref**exponent,
            rtol=1e-7,
            atol=0.0,
            err_msg=f"Inconsistent reference-h scaling for {key}",
        )


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8])
def test_assembled_covariance_reference_h(cosmo, tomography, h_ref):
    """Tests that assembled covariance matrices preserve physical reference-h units."""
    k = np.geomspace(1e-3, 30.0, 5000)
    edges = np.geomspace(1.0, 20.0, 6)

    pi = np.linspace(-5000.0, 5000.0, 4001)
    window = np.exp(-0.5 * (pi / 500.0) ** 2)

    builders = []

    for scale in (1.0, h_ref):
        builder = Covariance(
            cosmo=cosmo,
            tomography=tomography,
            rp_bin_edges=edges * scale,
            area_deg2=1000.0,
            sigma_e=0.26,
            k=k / scale,
            h_ref=scale,
            projection={
                "pi": pi * scale,
                "gm_window": window,
            },
            hankel={
                "r_min": 0.5 * scale,
                "r_max": 25.0 * scale,
                "k_min": 0.01 / scale,
                "k_max": 30.0 / scale,
                "n_zeros": 5000,
                "taper": False,
            },
        )
        builders.append(builder)

    reference, actual = builders

    pairs = [tomography["bin_pairs"][0]]

    for method in (
        "gm_block_diagonal",
        "gg_block_diagonal",
        "cross_block_diagonal",
        "joint_block_diagonal",
    ):
        reference_pairs, reference_cov = getattr(reference, method)(pairs)
        actual_pairs, actual_cov = getattr(actual, method)(pairs)

        assert reference_pairs == actual_pairs

        expected = reference_cov / h_ref**2

        assert np.all(np.isfinite(actual_cov))

        amplitude = np.max(np.abs(expected))
        assert amplitude > 0.0

        residual = np.max(np.abs(actual_cov - expected)) / amplitude

        print(f"\nh_ref={h_ref}, {method}: normalized absolute error={residual:.6e}")

        np.testing.assert_allclose(
            actual_cov,
            expected,
            rtol=1e-7,
            atol=1e-9 * amplitude,
            err_msg=f"Inconsistent reference-h scaling for {method}",
        )


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_comoving_population_noise_scaling(cosmo, tomography, h_ref):
    """Tests that comoving population inputs preserve physical noise units."""
    lens_index, source_index = tomography["bin_pairs"][0]

    prepared = dict(tomography)

    prepared["lens_population_stats"] = {
        "comoving_density_per_bin": {lens_index: 5e-4},
        "h_input": 0.7,
    }

    prepared["source_population_stats"] = {
        "comoving_density_per_bin": {source_index: 2e-3},
        "h_input": 0.7,
    }

    k = np.geomspace(1e-3, 30.0, 5000)
    edges = np.geomspace(1.0, 20.0, 6)
    pi = np.linspace(-5000.0, 5000.0, 4001)
    window = np.exp(-0.5 * (pi / 500.0) ** 2)

    results = []

    for scale in (1.0, h_ref):
        builder = Covariance(
            cosmo=cosmo,
            tomography=prepared,
            rp_bin_edges=edges * scale,
            area_deg2=1000.0,
            sigma_e=0.26,
            h_ref=scale,
            k=k / scale,
            projection={
                "pi": pi * scale,
                "gm_window": window,
            },
            hankel={
                "r_min": 0.5 * scale,
                "r_max": 25.0 * scale,
                "k_min": 0.01 / scale,
                "k_max": 30.0 / scale,
                "n_zeros": 5000,
                "taper": False,
            },
        )

        results.append(
            (
                builder.lens_ingredients(lens_index),
                builder.source_ingredients(source_index),
                builder.pair_ingredients(lens_index, source_index),
            )
        )

    reference, actual = results

    assert actual[0]["shot_noise"] == pytest.approx(
        reference[0]["shot_noise"] * h_ref**3,
        rel=1e-7,
    )

    assert actual[0]["n_lens_3d"] == pytest.approx(
        reference[0]["n_lens_3d"] / h_ref**3,
        rel=1e-7,
    )

    assert actual[0]["n_lens_arcmin2"] == pytest.approx(
        reference[0]["n_lens_arcmin2"],
        rel=1e-7,
    )

    assert actual[1]["n_eff_source_arcmin2"] == pytest.approx(
        reference[1]["n_eff_source_arcmin2"],
        rel=1e-7,
    )

    assert actual[2]["shape_noise"] == pytest.approx(
        reference[2]["shape_noise"] * h_ref**2,
        rel=1e-7,
    )
