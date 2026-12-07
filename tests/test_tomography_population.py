"""Tests for tomographic population statistics."""

import pyccl as ccl
import pytest

from dsf.tomography.population import complete_population_stats


@pytest.mark.parametrize(
    "population",
    [
        {"angular_density_per_bin": {0: 2.0}},
        {"comoving_density_per_bin": {0: 0.002}},
        {"total_count_per_bin": {0: 7200.0}},
    ],
)
def test_population_input_routes(population):
    """Tests that equivalent population inputs give equivalent statistics."""
    result = complete_population_stats(
        population,
        volume_per_bin={0: 3.6e6},
        area_deg2=1.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert result["total_count_per_bin"][0] == pytest.approx(7200.0)
    assert result["angular_density_per_bin"][0] == pytest.approx(2.0)
    assert result["comoving_density_per_bin"][0] == pytest.approx(0.002)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_fixed_angular_density(scale):
    """Tests that fixed angular density preserves galaxy counts."""
    result = complete_population_stats(
        {"angular_density_per_bin": {0: 2.0}},
        volume_per_bin={0: 3.6e6 * scale},
        area_deg2=1.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert result["total_count_per_bin"][0] == pytest.approx(7200.0)
    assert result["comoving_density_per_bin"][0] == pytest.approx(0.002 / scale)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_fixed_comoving_density(scale):
    """Tests that fixed comoving density preserves physical number density."""
    result = complete_population_stats(
        {"comoving_density_per_bin": {0: 0.002}},
        volume_per_bin={0: 3.6e6 * scale},
        area_deg2=1.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert result["comoving_density_per_bin"][0] == pytest.approx(0.002)
    assert result["total_count_per_bin"][0] == pytest.approx(7200.0 * scale)


def test_reference_volume_preserved():
    """Tests that tabulated reference volumes remain identifiable."""
    population = {
        "total_count_per_bin": {0: 7200.0},
        "volume_per_bin": {0: 3.6e6},
        "comoving_density_per_bin": {0: 0.002},
    }

    result = complete_population_stats(
        population,
        volume_per_bin={0: 7.2e6},
        area_deg2=1.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert result["reference_volume_per_bin"] == {0: 3.6e6}
    assert result["volume_per_bin"] == {0: 7.2e6}
    assert result["comoving_density_per_bin"][0] == pytest.approx(0.002)
    assert result["total_count_per_bin"][0] == pytest.approx(14400.0)
    assert result["reference_count_per_bin"] == {0: 7200.0}
    assert population["volume_per_bin"] == {0: 3.6e6}


@pytest.mark.parametrize("area", [0.0, -1.0, float("nan")])
def test_invalid_population_area(area):
    """Tests that invalid survey areas are rejected."""
    with pytest.raises(ValueError):
        complete_population_stats(
            {},
            volume_per_bin={0: 1.0},
            area_deg2=area,
            cosmo=ccl.CosmologyVanillaLCDM(),
            h_ref=1.0,
        )


@pytest.mark.parametrize("volume", [0.0, -1.0, float("nan")])
def test_invalid_population_volume(volume):
    """Tests that invalid theoretical volumes are rejected."""
    with pytest.raises(ValueError):
        complete_population_stats(
            {},
            volume_per_bin={0: volume},
            area_deg2=1.0,
            cosmo=ccl.CosmologyVanillaLCDM(),
            h_ref=1.0,
        )


def test_parent_angular_density_preserved():
    """Tests that selected bins do not redefine the parent angular density."""
    result = complete_population_stats(
        {
            "fraction_mode": "parent",
            "fractions": {0: 0.2, 1: 0.3},
            "angular_density_total": 10.0,
            "angular_density_per_bin": {0: 2.0, 1: 3.0},
        },
        volume_per_bin={0: 3.6e6, 1: 3.6e6},
        area_deg2=1.0,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert result["angular_density_total"] == 10.0
    assert sum(result["angular_density_per_bin"].values()) == pytest.approx(5.0)


@pytest.mark.parametrize("area", [100.0, 1000.0, 10000.0])
def test_population_area_scaling(area):
    """Tests that changing survey area preserves number densities."""
    result = complete_population_stats(
        {"angular_density_per_bin": {0: 2.0}},
        volume_per_bin={0: 3.6e6 * area},
        area_deg2=area,
        cosmo=ccl.CosmologyVanillaLCDM(),
        h_ref=1.0,
    )

    assert result["angular_density_per_bin"][0] == pytest.approx(2.0)
    assert result["comoving_density_per_bin"][0] == pytest.approx(0.002)
    assert result["total_count_per_bin"][0] == pytest.approx(7200.0 * area)


def test_population_defaults_to_cosmology_h():
    """Tests that the reference Hubble parameter defaults to cosmology h."""
    cosmo = ccl.CosmologyVanillaLCDM()

    result = complete_population_stats(
        {"comoving_density_per_bin": {0: 0.002}},
        cosmo=cosmo,
        volume_per_bin={0: 3.6e6},
        area_deg2=1.0,
    )

    assert result["h_ref"] == pytest.approx(cosmo["h"])
    assert result["h_input"] == pytest.approx(cosmo["h"])
    assert result["total_count_per_bin"][0] == pytest.approx(7200.0)


def test_population_explicit_h_ref_override():
    """Tests that an explicit reference h overrides cosmology h."""
    cosmo = ccl.CosmologyVanillaLCDM()

    result = complete_population_stats(
        {"comoving_density_per_bin": {0: 0.002}},
        cosmo=cosmo,
        volume_per_bin={0: 3.6e6},
        area_deg2=1.0,
        h_ref=0.8,
    )

    assert result["h_ref"] == pytest.approx(0.8)
    assert result["h_input"] == pytest.approx(0.8)
    assert result["total_count_per_bin"][0] == pytest.approx(7200.0)


@pytest.mark.parametrize("h", [0.6, 0.7, 0.8])
def test_population_fixed_reference_h(h):
    """Tests that varying cosmology h preserves the reference units."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=h,
        sigma8=0.8,
        n_s=0.96,
    )

    h_ref = 0.7
    physical_density = 1e-4
    physical_volume = 1e8

    result = complete_population_stats(
        {
            "comoving_density_per_bin": {
                0: physical_density / h**3,
            },
        },
        cosmo=cosmo,
        volume_per_bin={0: physical_volume * h_ref**3},
        area_deg2=1000.0,
        h_ref=h_ref,
        h_input=h,
    )

    assert result["h_ref"] == pytest.approx(h_ref)
    assert result["h_input"] == pytest.approx(h)
    assert result["total_count_per_bin"][0] == pytest.approx(physical_density * physical_volume)
    assert result["comoving_density_per_bin"][0] == pytest.approx(physical_density / h_ref**3)


@pytest.mark.parametrize(
    "h_ref",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_population_h_ref(h_ref):
    """Tests that invalid reference Hubble parameters are rejected."""
    with pytest.raises(ValueError):
        complete_population_stats(
            {},
            cosmo=ccl.CosmologyVanillaLCDM(),
            volume_per_bin={0: 1.0},
            area_deg2=1.0,
            h_ref=h_ref,
        )
