"""Delta Sigma forecasting tools."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from dsf import style
from dsf.style import cmap, cmap_discrete, norm, palette

try:
    __version__ = version("lsst-desc-dsf")
except PackageNotFoundError:
    __version__ = "0+unknown"


if TYPE_CHECKING:
    from binny.binning import (
        equidistant_chi_edges,
        generalized_tomographic_edges,
    )
    from binny.nz import available_models, nz_model

    from dsf.covariance.builder import Covariance
    from dsf.data_vector.calculator import DataVector
    from dsf.data_vector.projection import Projection
    from dsf.forecast import Forecast
    from dsf.hankel.transform import HankelTransform
    from dsf.modelling.model import Model
    from dsf.tomography.builder import Tomography
    from dsf.utils.converters import comoving_distance_h

__all__ = [
    "__version__",
    "Forecast",
    "Covariance",
    "DataVector",
    "Tomography",
    "Projection",
    "HankelTransform",
    "Model",
    "style",
    "palette",
    "cmap",
    "cmap_discrete",
    "norm",
    "nz_model",
    "available_models",
    "equidistant_chi_edges",
    "generalized_tomographic_edges",
    "comoving_distance_h",
]


def __getattr__(name: str) -> Any:
    """Lazily import public DSF objects when requested."""
    if name == "equidistant_chi_edges":
        from binny.binning import equidistant_chi_edges

        return equidistant_chi_edges

    if name == "generalized_tomographic_edges":
        from binny.binning import generalized_tomographic_edges

        return generalized_tomographic_edges

    if name == "comoving_distance_h":
        from dsf.utils.converters import comoving_distance_h

        return comoving_distance_h

    if name == "nz_model":
        from binny.nz import nz_model

        return nz_model

    if name == "available_models":
        from binny.nz import available_models

        return available_models

    if name == "Forecast":
        from dsf.forecast import Forecast

        return Forecast

    if name == "Covariance":
        from dsf.covariance.builder import Covariance

        return Covariance

    if name == "DataVector":
        from dsf.data_vector.calculator import DataVector

        return DataVector

    if name == "Tomography":
        from dsf.tomography.builder import Tomography

        return Tomography

    if name == "Projection":
        from dsf.data_vector.projection import Projection

        return Projection

    if name == "Model":
        from dsf.modelling.model import Model

        return Model

    if name == "HankelTransform":
        from dsf.hankel.transform import HankelTransform

        return HankelTransform

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
