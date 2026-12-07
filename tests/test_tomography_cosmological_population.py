"""Tests for cosmological tomographic population statistics."""

import numpy as np
import pyccl as ccl
import pytest
from scipy.integrate import quad

from dsf import Tomography


@pytest.fixture(scope="module")
def cosmo():
    """Return a fiducial cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )


@pytest.fixture(scope="module")
def tomography():
    """Return the default survey tomography."""
    return Tomography()


def test_supplied_population_preserved(cosmo, tomography):
    """Tests that cosmological completion preserves supplied densities."""
    original = tomography.prepare_bins()
    prepared = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=1000.0,
    )

    assert prepared["lens_population_stats"]["comoving_density_per_bin"] == pytest.approx(
        original["lens_population_stats"]["comoving_density_per_bin"]
    )

    assert prepared["source_population_stats"]["angular_density_per_bin"] == pytest.approx(
        original["source_population_stats"]["angular_density_per_bin"]
    )

    assert prepared["bin_pairs"] == original["bin_pairs"]


@pytest.mark.parametrize("omega_k", [-0.1, -0.01, 0.0, 0.01, 0.1])
def test_theoretical_population_volumes(tomography, omega_k):
    """Tests that tomographic volumes agree with native CCL geometry."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=omega_k,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
    )

    area = 1000.0
    h_ref = 0.7

    prepared = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=area,
        h_ref=h_ref,
    )

    for role in ("lens", "source"):
        result = prepared[f"{role}_result"]
        population = prepared[f"{role}_population_stats"]
        edges = result.metadata["bins"]["bin_edges"]

        for position, index in enumerate(sorted(result.bins)):
            z_min = edges[position]
            z_max = edges[position + 1]

            native_volume, _ = quad(
                cosmo.comoving_volume_element,
                1.0 / (1.0 + z_max),
                1.0 / (1.0 + z_min),
                epsrel=1e-9,
            )

            expected = native_volume * area * (np.pi / 180.0) ** 2 * h_ref**3

            volume = population["volume_per_bin"][index]
            count = population["total_count_per_bin"][index]
            angular = population["angular_density_per_bin"][index]
            comoving = population["comoving_density_per_bin"][index]

            assert volume == pytest.approx(expected, rel=1e-7)
            assert count == pytest.approx(angular * area * 3600.0)
            assert count == pytest.approx(comoving * volume)


@pytest.mark.parametrize("scale", [0.5, 2.0, 10.0])
def test_tomographic_area_scaling(cosmo, tomography, scale):
    """Tests that survey area scales volumes and counts consistently."""
    reference = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=1000.0,
    )

    actual = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=1000.0 * scale,
    )

    for role in ("lens", "source"):
        ref = reference[f"{role}_population_stats"]
        pop = actual[f"{role}_population_stats"]

        for index in ref["volume_per_bin"]:
            for key in ("volume_per_bin", "total_count_per_bin"):
                assert pop[key][index] == pytest.approx(ref[key][index] * scale)

            for key in (
                "angular_density_per_bin",
                "comoving_density_per_bin",
            ):
                assert pop[key][index] == pytest.approx(ref[key][index])


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_tomographic_reference_h_scaling(cosmo, tomography, h_ref):
    """Tests that volumes and derived source densities scale with reference h."""
    reference = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=1000.0,
        h_ref=1.0,
    )

    actual = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=1000.0,
        h_ref=h_ref,
    )

    for role in ("lens", "source"):
        ref = reference[f"{role}_population_stats"]
        pop = actual[f"{role}_population_stats"]

        for index in ref["volume_per_bin"]:
            assert pop["volume_per_bin"][index] == pytest.approx(
                ref["volume_per_bin"][index] * h_ref**3
            )

            assert pop["total_count_per_bin"][index] == pytest.approx(
                ref["total_count_per_bin"][index]
            )

            assert pop["comoving_density_per_bin"][index] == pytest.approx(
                ref["comoving_density_per_bin"][index] / h_ref**3
            )

            assert pop["angular_density_per_bin"][index] == pytest.approx(
                ref["angular_density_per_bin"][index]
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"area_deg2": 1000.0},
        {"h_ref": 0.7},
    ],
)
def test_population_requires_cosmology(tomography, kwargs):
    """Tests that cosmological population inputs require a cosmology."""
    with pytest.raises(ValueError):
        tomography.prepare_bins(**kwargs)


def test_population_requires_area(cosmo, tomography):
    """Tests that theoretical population calculations require survey area."""
    with pytest.raises(ValueError):
        tomography.prepare_bins(cosmo=cosmo)


@pytest.mark.parametrize(
    "population",
    [
        {"angular_density_per_bin": {0: 10.0}},
        {"comoving_density_per_bin": {0: 5e-4}},
        {"total_count_per_bin": {0: 10000.0}},
    ],
)
def test_population_recompletion(population):
    """Tests that repeated population completion preserves original inputs."""
    from dsf.tomography.population import complete_population_stats

    first = complete_population_stats(
        population,
        volume_per_bin={0: 1e8},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    actual = complete_population_stats(
        first,
        volume_per_bin={0: 3e8},
        area_deg2=2000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    expected = complete_population_stats(
        population,
        volume_per_bin={0: 3e8},
        area_deg2=2000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert actual == expected
    assert actual["input_population_stats"] == population


@pytest.mark.parametrize("area_deg2", [500.0, 1000.0, 2000.0])
def test_covariance_population_consistency(cosmo, tomography, area_deg2):
    """Tests that covariance uses consistent original population inputs."""
    from dsf import Covariance

    raw = tomography.prepare_bins()

    completed = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=3000.0,
        h_ref=0.8,
    )

    expected = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=area_deg2,
        h_ref=0.7,
    )

    for prepared in (raw, completed):
        builder = Covariance(
            cosmo=cosmo,
            tomography=prepared,
            rp_bin_edges=np.geomspace(1.0, 20.0, 6),
            area_deg2=area_deg2,
            sigma_e=0.26,
            h_ref=0.7,
            k=np.geomspace(1e-3, 30.0, 128),
            hankel={
                "r_min": 0.5,
                "r_max": 25.0,
                "k_min": 0.01,
                "k_max": 30.0,
                "n_zeros": 5000,
            },
        )

        population = expected["lens_population_stats"]

        for index in prepared["lens_result"].bins:
            ingredients = builder.lens_ingredients(index)

            volume = population["volume_per_bin"][index]
            density = population["comoving_density_per_bin"][index]
            angular = population["angular_density_per_bin"][index]

            assert ingredients["volume"] == pytest.approx(volume)
            assert ingredients["n_lens_3d"] == pytest.approx(density)
            assert ingredients["n_lens_arcmin2"] == pytest.approx(angular)
            assert ingredients["shot_noise"] == pytest.approx(1.0 / density)


@pytest.mark.parametrize("h_input", [0.5, 0.67, 0.8])
@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_population_density_reference_h(h_input, h_ref):
    """Tests that reference-h conversion preserves physical galaxy counts."""
    from dsf.tomography.population import complete_population_stats

    physical_volume = 1e9
    physical_density = 2e-4
    area = 1000.0

    population = {
        "comoving_density_per_bin": {
            0: physical_density / h_input**3,
        },
        "h_input": h_input,
    }

    actual = complete_population_stats(
        population,
        volume_per_bin={0: physical_volume * h_ref**3},
        area_deg2=area,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=h_ref,
    )

    expected_count = physical_density * physical_volume

    assert actual["total_count_per_bin"][0] == pytest.approx(expected_count)
    assert actual["comoving_density_per_bin"][0] == pytest.approx(physical_density / h_ref**3)
    assert actual["angular_density_per_bin"][0] == pytest.approx(expected_count / (area * 3600.0))


@pytest.mark.parametrize("h_ref", [0.5, 0.67, 0.8, 1.0])
def test_population_recompletion_reference_h(h_ref):
    """Tests that repeated completion does not convert densities twice."""
    from dsf.tomography.population import complete_population_stats

    population = {
        "comoving_density_per_bin": {0: 5e-4},
        "h_input": 0.7,
    }

    first = complete_population_stats(
        population,
        volume_per_bin={0: 1e9 * 0.6**3},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=0.6,
    )

    actual = complete_population_stats(
        first,
        volume_per_bin={0: 1e9 * h_ref**3},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=h_ref,
    )

    expected = complete_population_stats(
        population,
        volume_per_bin={0: 1e9 * h_ref**3},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=h_ref,
    )

    assert actual == expected


@pytest.mark.parametrize("h_input", [0.5, 0.67, 0.8])
def test_population_preserves_resolved_input_h(h_input):
    """Tests that resolved input h survives repeated population completion."""
    from dsf.tomography.population import complete_population_stats

    population = {
        "comoving_density_per_bin": {0: 5e-4},
    }

    first = complete_population_stats(
        population,
        volume_per_bin={0: 1e9 * 0.7**3},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=0.7,
        h_input=h_input,
    )

    actual = complete_population_stats(
        first,
        volume_per_bin={0: 1e9 * 0.8**3},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=0.8,
        h_input=0.9,
    )

    assert actual["h_input"] == pytest.approx(h_input)

    assert actual["total_count_per_bin"][0] == pytest.approx(first["total_count_per_bin"][0])

    assert actual["comoving_density_per_bin"][0] == pytest.approx(5e-4 * (h_input / 0.8) ** 3)


def test_population_preserves_parent_and_selected_density():
    """Tests that parent and selected angular densities remain distinct."""
    from dsf.tomography.population import complete_population_stats

    population = {
        "comoving_density_per_bin": {0: 5e-4, 1: 3e-4},
        "angular_density_total": 100.0,
    }

    actual = complete_population_stats(
        population,
        volume_per_bin={0: 1e8, 1: 2e8},
        area_deg2=1000.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    expected = (5e-4 * 1e8 + 3e-4 * 2e8) / (1000.0 * 3600.0)

    assert actual["angular_density_selected"] == pytest.approx(expected)
    assert actual["angular_density_selected"] == pytest.approx(
        sum(actual["angular_density_per_bin"].values())
    )
    assert actual["angular_density_total"] == pytest.approx(100.0)


@pytest.mark.parametrize("h_input", [0.5, 0.7, 0.8])
def test_tomography_population_metadata(cosmo, h_input):
    """Tests that tomography preserves explicit population metadata."""
    tomography = Tomography()

    tomography.lens["overrides"] = {
        "sample_properties": {
            "number_density": {
                "n_gal_comoving_h3_mpc3": 5e-4,
                "h_input": h_input,
            },
        },
    }

    tomography.source["overrides"] = {
        "sample_properties": {
            "number_density": {
                "n_gal_arcmin2": 10.0,
                "n_eff_arcmin2": 8.0,
            },
        },
    }

    raw = tomography.prepare_bins()

    completed = tomography.prepare_bins(
        cosmo=cosmo,
        area_deg2=1000.0,
        h_ref=0.7,
    )

    for prepared in (raw, completed):
        lens = prepared["lens_population_stats"]
        source = prepared["source_population_stats"]

        assert lens["h_input"] == pytest.approx(h_input)

        assert sum(source["angular_density_per_bin"].values()) == pytest.approx(10.0)

        assert sum(source["effective_angular_density_per_bin"].values()) == pytest.approx(8.0)

        for index, density in source["angular_density_per_bin"].items():
            assert source["effective_angular_density_per_bin"][index] == pytest.approx(
                0.8 * density
            )

    for density in completed["lens_population_stats"]["comoving_density_per_bin"].values():
        assert density == pytest.approx(5e-4 * (h_input / 0.7) ** 3)
