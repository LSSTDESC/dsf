"""Tests for the unified physical model configuration."""

import numpy as np
import pytest

import dsf
import dsf.modelling.model as model_module
from dsf import Model


@pytest.fixture
def grids():
    """Return valid power-spectrum grids."""
    return {
        "k_array": np.geomspace(1e-3, 30.0, 64),
        "a_array": np.linspace(0.3, 1.0, 16),
    }


def test_public_model():
    """Tests that Model is exposed through the public API."""
    from dsf.modelling import Model as ModellingModel

    assert dsf.Model is ModellingModel
    assert "Model" in dsf.__all__


@pytest.mark.parametrize(
    "baryons,ia,function_name",
    [
        (None, None, "pk2d_hod"),
        ({"f_c": 0.8}, None, "pk2d_hod_baryonified"),
        (None, {"A_IA": 1.0}, "pk2d_hod_with_nla"),
        (
            {"f_c": 0.8},
            {"A_IA": 1.0},
            "pk2d_hod_baryonified_with_nla",
        ),
    ],
)
def test_model_dispatch(monkeypatch, grids, baryons, ia, function_name):
    """Tests that Model selects the configured physical implementation."""
    cosmo = object()
    expected = {"pk_deltasigma": object()}
    calls = []

    def fake_model(cosmo, **kwargs):
        calls.append((cosmo, kwargs))
        return expected

    monkeypatch.setattr(model_module, function_name, fake_model)

    hod = {"log10Mmin_0": 12.5}

    model = Model(
        **grids,
        hod=hod,
        baryons=baryons,
        intrinsic_alignments=ia,
    )

    assert model.power_spectra(cosmo) is expected
    assert len(calls) == 1

    actual_cosmo, kwargs = calls[0]

    assert actual_cosmo is cosmo

    np.testing.assert_array_equal(kwargs.pop("k_array"), grids["k_array"])
    np.testing.assert_array_equal(kwargs.pop("a_array"), grids["a_array"])

    assert kwargs == {
        **hod,
        **(baryons or {}),
        **(ia or {}),
    }


def test_parameter_overrides(monkeypatch, grids):
    """Tests that parameter overrides preserve the original configuration."""
    model = Model(
        **grids,
        hod={"log10Mmin_0": 12.5},
        baryons={"f_c": 0.8},
        intrinsic_alignments={"A_IA": 1.0},
    )

    def fake_model(cosmo, **kwargs):
        return kwargs

    monkeypatch.setattr(
        model_module,
        "pk2d_hod_baryonified_with_nla",
        fake_model,
    )

    result = model.power_spectra(
        object(),
        log10Mmin_0=13.0,
        f_c=1.2,
        A_IA=0.5,
    )

    assert result["log10Mmin_0"] == 13.0
    assert result["f_c"] == 1.2
    assert result["A_IA"] == 0.5

    assert model.hod == {"log10Mmin_0": 12.5}
    assert model.baryons == {"f_c": 0.8}
    assert model.intrinsic_alignments == {"A_IA": 1.0}


@pytest.mark.parametrize(
    "configuration",
    [
        {"hod": {"unknown": 1.0}},
        {"baryons": {"unknown": 1.0}},
        {"intrinsic_alignments": {"unknown": 1.0}},
    ],
)
def test_unknown_configuration(grids, configuration):
    """Tests that unknown configuration parameters are rejected."""
    with pytest.raises(ValueError, match="Unknown"):
        Model(**grids, **configuration)


@pytest.mark.parametrize(
    "parameters",
    [
        {"unknown": 1.0},
        {"f_c": 0.8},
        {"A_IA": 1.0},
    ],
)
def test_invalid_overrides(grids, parameters):
    """Tests that unknown or disabled parameter overrides are rejected."""
    model = Model(**grids)

    with pytest.raises(ValueError, match="Unknown or disabled"):
        model.power_spectra(object(), **parameters)


def test_configuration_copies(grids):
    """Tests that Model copies its input grids and parameter mappings."""
    hod = {"log10Mmin_0": 12.5}
    baryons = {"f_c": 0.8}
    ia = {"A_IA": 1.0}

    model = Model(
        **grids,
        hod=hod,
        baryons=baryons,
        intrinsic_alignments=ia,
    )

    k_original = grids["k_array"].copy()
    a_original = grids["a_array"].copy()

    grids["k_array"][:] = 0.0
    grids["a_array"][:] = 0.0

    hod["log10Mmin_0"] = 15.0
    baryons["f_c"] = 2.0
    ia["A_IA"] = 5.0

    np.testing.assert_array_equal(model.k_array, k_original)
    np.testing.assert_array_equal(model.a_array, a_original)

    assert model.hod == {"log10Mmin_0": 12.5}
    assert model.baryons == {"f_c": 0.8}
    assert model.intrinsic_alignments == {"A_IA": 1.0}
