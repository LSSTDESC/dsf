"""Tests for the public DSF API."""

from importlib.metadata import version

import binny.binning
import binny.nz
import numpy as np
import pyccl as ccl

import dsf
from dsf.utils.converters import comoving_distance_h


def test_nz_model_reexport():
    """Tests that DSF exposes the original Binny redshift model function."""
    assert dsf.nz_model is binny.nz.nz_model


def test_available_models_reexport():
    """Tests that DSF exposes the original Binny model discovery function."""
    assert dsf.available_models is binny.nz.available_models


def test_public_exports_unique():
    """Tests that public API exports contain no duplicate names."""
    assert len(dsf.__all__) == len(set(dsf.__all__))


def test_equidistant_chi_edges_reexport():
    """Tests that DSF exposes Binny's original distance binning function."""
    assert dsf.equidistant_chi_edges is binny.binning.equidistant_chi_edges


def test_generalized_tomographic_edges_reexport():
    """Tests that DSF exposes Binny's original generalized binning function."""
    assert dsf.generalized_tomographic_edges is binny.binning.generalized_tomographic_edges


def test_comoving_distance_h_reexport():
    """Tests that DSF exposes its existing comoving distance converter."""
    assert dsf.comoving_distance_h is comoving_distance_h


def test_equidistant_chi_edges_produce_equal_comoving_widths():
    """Tests that distance-based bins have equal comoving widths."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    z = np.linspace(0.1, 1.5, 5000)

    chi = dsf.comoving_distance_h(cosmo, z)
    edges = dsf.equidistant_chi_edges(z, chi, n_bins=5)

    chi_edges = dsf.comoving_distance_h(cosmo, edges)
    widths = np.diff(chi_edges)

    assert edges.shape == (6,)
    assert np.all(np.diff(edges) > 0)

    np.testing.assert_allclose(
        edges[[0, -1]],
        z[[0, -1]],
    )

    np.testing.assert_allclose(
        widths,
        np.full(5, (chi[-1] - chi[0]) / 5),
        rtol=1e-6,
        atol=0.0,
    )


def test_equidistant_chi_edges_are_independent_of_distance_units():
    """Tests that rescaling distance units preserves redshift boundaries."""
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
    z = np.linspace(0.1, 1.5, 5000)

    chi_h = dsf.comoving_distance_h(cosmo, z)
    chi = chi_h / float(cosmo["h"])

    np.testing.assert_allclose(
        dsf.equidistant_chi_edges(z, chi_h, n_bins=5),
        dsf.equidistant_chi_edges(z, chi, n_bins=5),
        rtol=1e-12,
        atol=0.0,
    )


def test_package_version():
    """Tests that the DSF version matches the installed distribution metadata."""
    assert dsf.__version__ == version("lsst-desc-dsf")


def test_package_version_public_export():
    """Tests that the package version is part of the public API."""
    assert "__version__" in dsf.__all__
