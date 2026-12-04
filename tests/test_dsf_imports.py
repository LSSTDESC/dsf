"""Tests for the DSF public API."""

import importlib
import subprocess
import sys

import pytest

import dsf


def test_dsf_import_is_lazy():
    """Tests that importing DSF does not eagerly load public class modules."""
    code = """
import sys
import dsf

modules = (
    "dsf.forecast",
    "dsf.covariance.builder",
    "dsf.data_vector.calculator",
    "dsf.data_vector.projection",
    "dsf.tomography.builder",
    "dsf.hankel.transform",
)

assert all(module not in sys.modules for module in modules)
"""

    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("Forecast", "dsf.forecast"),
        ("Covariance", "dsf.covariance.builder"),
        ("DataVector", "dsf.data_vector.calculator"),
        ("Tomography", "dsf.tomography.builder"),
        ("Projection", "dsf.data_vector.projection"),
        ("HankelTransform", "dsf.hankel.transform"),
    ],
)
def test_public_class_import(name, module):
    """Tests that public classes resolve to their implementation classes."""
    implementation = importlib.import_module(module)

    assert name in dsf.__all__
    assert getattr(dsf, name) is getattr(implementation, name)


def test_public_imports():
    """Tests that all public classes can be imported from the package root."""
    from dsf import (
        Covariance,
        DataVector,
        Forecast,
        HankelTransform,
        Projection,
        Tomography,
    )

    classes = (
        Forecast,
        Covariance,
        DataVector,
        Tomography,
        Projection,
        HankelTransform,
    )

    assert all(isinstance(cls, type) for cls in classes)


def test_unknown_attribute():
    """Tests that unknown package attributes raise AttributeError."""
    with pytest.raises(AttributeError):
        _ = dsf.UnknownClass
