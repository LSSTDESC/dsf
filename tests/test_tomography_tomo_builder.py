"""Unit tests for ``dsf.tomography.builder``."""

from types import SimpleNamespace

import numpy as np
import pytest

from dsf.tomography import builder as tomography_module
from dsf.tomography.builder import Tomography


def make_result(
    *,
    z,
    bins,
    number_density=None,
    metadata=None,
):
    """Return a lightweight Binny-compatible tomography result."""
    sample_properties = {}

    if number_density is not None:
        sample_properties["number_density"] = number_density

    return SimpleNamespace(
        z=np.asarray(z, dtype=float),
        bins={key: np.asarray(value, dtype=float) for key, value in bins.items()},
        spec={"sample_properties": sample_properties},
        metadata={} if metadata is None else metadata,
    )


def test_tomography_builder_stores_configuration():
    """Tests that the tomography builder stores user configuration."""
    lens = {
        "survey": "desi",
        "sample": "lrg",
        "year": "2025",
        "scenario": "lens-scenario",
        "role": "foreground",
        "overrides": {"lens": True},
    }
    source = {
        "survey": "lsst",
        "sample": "gold",
        "year": "1",
        "scenario": "source-scenario",
        "role": "background",
        "overrides": {"source": True},
    }

    builder = Tomography(
        lens=lens,
        source=source,
        overlap_threshold=0.25,
        source_behind_lens=False,
    )

    assert builder.lens == lens
    assert builder.source == source
    assert builder.overlap_threshold == 0.25
    assert builder.source_behind_lens is False


def test_sample_passes_expected_arguments_to_binny(monkeypatch):
    """Tests that one sample is built with the expected Binny arguments."""
    calls = []
    result = make_result(
        z=np.array([0.0, 0.5, 1.0]),
        bins={0: np.array([1.0, 0.0, 0.0])},
    )

    def fake_build_survey_tomography(survey, **kwargs):
        calls.append({"survey": survey, **kwargs})
        return result

    monkeypatch.setattr(
        tomography_module,
        "build_survey_tomography",
        fake_build_survey_tomography,
    )

    sample_result = Tomography._build_sample(
        {
            "survey": "desi",
            "role": "lens",
            "sample": "lrg",
            "year": "1",
            "scenario": "baseline",
            "overrides": {"sample": 2},
        }
    )

    assert sample_result is result
    assert calls == [
        {
            "survey": "desi",
            "role": "lens",
            "year": "1",
            "scenario": "baseline",
            "sample": "lrg",
            "overrides": {"sample": 2},
            "include_tomo_metadata": True,
        }
    ]


def test_default_tomography_configuration():
    """Tests that default lens and source configurations are correct."""
    builder = Tomography()

    assert builder.lens == {"survey": "desi", "sample": "lrg"}
    assert builder.source == {
        "survey": "lsst",
        "year": "1",
        "role": "source",
        "fraction_mode": "selected",
    }
    assert builder.overlap_threshold == 0.10
    assert builder.source_behind_lens is True


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_overlap_threshold(threshold):
    """Tests that invalid overlap thresholds are rejected."""
    with pytest.raises(ValueError, match="overlap_threshold"):
        Tomography(overlap_threshold=threshold)


def test_pair_selection_overlap_threshold(monkeypatch):
    """Tests that pair selection delegates overlap filtering to Binny."""
    calls = []
    lens = object()
    source = object()

    class DummyFilter:
        def select(self, spec):
            calls.append(("select", spec))
            return self

        def values(self):
            calls.append(("values",))
            return [(0, 1)]

    def fake_make_bin_combo_filter(tomo, other):
        calls.append(("factory", tomo, other))
        return DummyFilter()

    monkeypatch.setattr(
        tomography_module,
        "make_bin_combo_filter",
        fake_make_bin_combo_filter,
    )

    builder = Tomography(
        overlap_threshold=0.25,
        source_behind_lens=False,
    )

    pairs = builder._selected_pairs(lens, source)

    assert pairs == [(0, 1)]
    assert calls == [
        ("factory", lens, source),
        (
            "select",
            {
                "topology": {"name": "pairs_cartesian"},
                "filters": [
                    {
                        "name": "overlap_fraction",
                        "threshold": 0.25,
                        "compare": "le",
                    }
                ],
            },
        ),
        ("values",),
    ]


def test_pair_selection_source_ordering(monkeypatch):
    """Tests that source ordering is included when requested."""
    specs = []

    class DummyFilter:
        def select(self, spec):
            specs.append(spec)
            return self

        def values(self):
            return [(0, 1)]

    monkeypatch.setattr(
        tomography_module,
        "make_bin_combo_filter",
        lambda tomo, other: DummyFilter(),
    )

    builder = Tomography(source_behind_lens=True)
    pairs = builder._selected_pairs(object(), object())

    assert pairs == [(0, 1)]
    assert specs == [
        {
            "topology": {"name": "pairs_cartesian"},
            "filters": [
                {
                    "name": "overlap_fraction",
                    "threshold": 0.10,
                    "compare": "le",
                },
                {
                    "name": "score_relation",
                    "score": "mean",
                    "relation": "gt",
                },
            ],
        }
    ]


def test_prepare_bins_no_pairs(monkeypatch):
    """Tests that empty lens-source pair selection raises an error."""
    result = make_result(
        z=np.array([0.0, 0.5, 1.0]),
        bins={0: np.array([0.0, 1.0, 0.0])},
    )

    monkeypatch.setattr(
        Tomography,
        "_build_sample",
        classmethod(lambda cls, config: result),
    )
    monkeypatch.setattr(
        Tomography,
        "_selected_pairs",
        lambda self, lens, source: [],
    )

    with pytest.raises(RuntimeError, match="No lens-source bin pairs"):
        Tomography().prepare_bins()


def test_prepare_bins_output_structure(monkeypatch):
    """Tests that prepared tomography contains the expected products."""
    result = make_result(
        z=np.array([0.0, 0.5, 1.0]),
        bins={0: np.array([0.0, 1.0, 0.0])},
        number_density={"n_gal_arcmin2": 1.0, "fraction_mode": "parent"},
        metadata={"bins": {"frac_per_bin": {0: 1.0}}},
    )

    monkeypatch.setattr(
        Tomography,
        "_build_sample",
        classmethod(lambda cls, config: result),
    )
    monkeypatch.setattr(
        Tomography,
        "_selected_pairs",
        lambda self, lens, source: [(0, 0)],
    )

    prepared = Tomography().prepare_bins()

    assert prepared["bin_pairs"] == [(0, 0)]
    assert prepared["lens_result"] is result
    assert prepared["source_result"] is result
    assert prepared["lens_bin_centers"] == {0: 0.5}
    assert prepared["source_bin_centers"] == {0: 0.5}
    assert prepared["lens_population_stats"]["fractions"] == {0: 1.0}
    assert prepared["source_population_stats"]["angular_density_total"] == 1.0
    assert prepared["lens_population_stats"]["angular_density_per_bin"] == {0: 1.0}
    assert prepared["source_population_stats"]["angular_density_per_bin"] == {0: 1.0}
    assert prepared["lens_metadata"] is result.metadata
    assert prepared["source_metadata"] is result.metadata


@pytest.mark.parametrize(
    "fractions",
    [
        {0: 0.6, 1: 0.4},
        {0: 0.3, 1: 0.4},
        {0: 0.7, 1: 0.6},
    ],
)
def test_predefined_tomography_preserves_population_fractions(monkeypatch, fractions):
    """Tests that predefined bins preserve normalization and population fractions."""
    calls = []
    z = np.array([0.0, 0.5, 1.0])
    bins = {
        0: np.array([0.0, 1.0, 0.0]),
        1: np.array([0.0, 0.0, 1.0]),
    }
    original_build = tomography_module.build_predefined_tomography

    def fake_build_predefined_tomography(**kwargs):
        calls.append(kwargs)
        return original_build(**kwargs)

    monkeypatch.setattr(
        tomography_module,
        "build_predefined_tomography",
        fake_build_predefined_tomography,
    )

    sample = Tomography._build_sample(
        {
            "z": z,
            "bins": bins,
            "config": {
                "normalize_bins": False,
                "sample_properties": {
                    "number_density": {"n_gal_arcmin2": 10.0},
                },
                "population_fractions": fractions,
            },
        }
    )

    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0]["z"], z)
    assert calls[0]["normalize_bins"] is False

    for key in bins:
        np.testing.assert_array_equal(calls[0]["bins"][key], bins[key])
        np.testing.assert_array_equal(sample.bins[key], bins[key])

    assert sample.metadata["bins"]["frac_per_bin"] == fractions
    assert sample.spec["sample_properties"]["number_density"] == {"n_gal_arcmin2": 10.0}


def test_parent_nz_delegates_to_binny_spec(monkeypatch):
    """Tests that parent redshift distributions use the functional Binny API."""
    calls = []
    z = np.array([0.0, 0.5, 1.0])
    nz = np.array([0.0, 2.0, 0.0])
    spec = {
        "kind": "edges",
        "bins": {"edges": [0.0, 0.5, 1.0]},
    }
    result = make_result(z=z, bins={0: nz})

    def fake_build_tomography_from_spec(**kwargs):
        calls.append(kwargs)
        return result

    monkeypatch.setattr(
        tomography_module,
        "build_tomography_from_spec",
        fake_build_tomography_from_spec,
    )

    sample = Tomography._build_sample({"z": z, "nz": nz, "config": spec})

    assert sample is result
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0]["z"], z)
    np.testing.assert_array_equal(calls[0]["nz"], nz)
    assert calls[0]["tomo_spec"] == spec
    assert calls[0]["include_tomo_metadata"] is True


def test_default_tomography_with_real_binny():
    """Tests that real Binny survey presets produce valid tomography inputs."""
    prepared = Tomography().prepare_bins()

    lens = prepared["lens_result"]
    source = prepared["source_result"]

    assert lens.bins
    assert source.bins
    assert prepared["bin_pairs"]

    for result in (lens, source):
        assert np.all(np.isfinite(result.z))
        assert np.all(np.diff(result.z) > 0)

        for nz in result.bins.values():
            assert len(nz) == len(result.z)
            assert np.all(np.isfinite(nz))
            assert np.all(nz >= 0.0)
            assert np.trapezoid(nz, result.z) == pytest.approx(1.0, abs=1e-3)

    for lens_bin, source_bin in prepared["bin_pairs"]:
        assert lens_bin in lens.bins
        assert source_bin in source.bins


def test_default_population_densities():
    """Tests that default tomography preserves physical number densities."""
    prepared = Tomography().prepare_bins()

    lens = prepared["lens_population_stats"]
    source = prepared["source_population_stats"]

    assert lens["comoving_density_per_bin"] == {0: 5e-4}
    assert source["fraction_mode"] == "selected"
    assert source["angular_density_total"] == pytest.approx(10.0)
    assert sum(source["angular_density_per_bin"].values()) == pytest.approx(10.0)


def test_rebinned_comoving_population():
    """Tests that constant comoving density is preserved when rebinning."""
    prepared = Tomography(
        lens={
            "survey": "desi",
            "sample": "lrg",
            "overrides": {"bins": {"edges": [0.4, 0.6, 0.8, 1.0]}},
        },
    ).prepare_bins()

    assert prepared["lens_population_stats"]["comoving_density_per_bin"] == {
        0: 5e-4,
        1: 5e-4,
        2: 5e-4,
    }


@pytest.mark.parametrize("normalize_bins", [False, True])
def test_predefined_tomography_preserves_geometry(normalize_bins):
    """Tests that predefined tomography retains metadata and nominal edges."""
    z = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

    bins = {
        3: np.array([0.0, 2.0, 1.0, 0.5, 0.0]),
        7: np.array([0.0, 0.5, 1.0, 2.0, 0.5]),
    }

    edges = [0.4, 0.9, 1.4]
    fractions = {3: 0.4, 7: 0.5}

    result = Tomography._build_sample(
        {
            "z": z,
            "bins": bins,
            "config": {
                "normalize_bins": normalize_bins,
                "bin_edges": edges,
                "population_fractions": fractions,
                "sample_properties": {
                    "number_density": {
                        "n_gal_comoving_h3_mpc3": 3e-4,
                    },
                },
            },
        }
    )

    metadata = result.metadata["bins"]

    assert list(result.bins) == [3, 7]
    assert list(metadata["indices"]) == [3, 7]
    assert metadata["frac_per_bin"] == fractions

    np.testing.assert_allclose(metadata["bin_edges"], edges)

    for index, nz in bins.items():
        norm = np.trapezoid(nz, z)

        expected = nz / norm if normalize_bins else nz

        np.testing.assert_allclose(result.bins[index], expected)

        expected_mean = np.trapezoid(z * nz, z) / norm

        assert metadata["truez_summary"][index]["z_mean"] == pytest.approx(expected_mean)


@pytest.mark.parametrize(
    "edges",
    [
        [],
        [0.0, 1.0],
        [0.0, 0.5, 1.0, 1.5],
        [0.0, 1.0, 0.5],
        [0.0, 0.5, 0.5],
        [-0.1, 0.5, 1.0],
        [0.0, np.nan, 1.0],
        [0.0, 0.5, np.inf],
        [[0.0, 0.5, 1.0]],
    ],
)
def test_predefined_tomography_rejects_invalid_edges(edges):
    """Tests that invalid nominal bin edges are rejected."""
    with pytest.raises(ValueError, match="bin_edges"):
        Tomography._build_sample(
            {
                "z": [0.0, 0.5, 1.0],
                "bins": {
                    0: [1.0, 2.0, 0.0],
                    1: [0.0, 1.0, 2.0],
                },
                "config": {
                    "bin_edges": edges,
                    "population_fractions": {0: 0.5, 1: 0.5},
                    "sample_properties": {
                        "number_density": {
                            "n_gal_comoving_h3_mpc3": 3e-4,
                        },
                    },
                },
            }
        )


def test_predefined_tomography_allows_missing_edges():
    """Tests that predefined tomography does not require nominal edges."""
    result = Tomography._build_sample(
        {
            "z": [0.0, 0.5, 1.0],
            "bins": {0: [0.0, 1.0, 0.0]},
            "config": {
                "population_fractions": {0: 1.0},
                "sample_properties": {
                    "number_density": {
                        "n_gal_arcmin2": 10.0,
                        "fraction_mode": "parent",
                    },
                },
            },
        }
    )

    assert result.metadata["bins"]["bin_edges"] is None
    assert result.metadata["bins"]["truez_summary"]
