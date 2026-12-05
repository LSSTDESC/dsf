"""Delta Sigma forecasting tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dsf import style
from dsf.style import cmap, cmap_discrete, norm, palette

if TYPE_CHECKING:
    from dsf.covariance.builder import Covariance
    from dsf.data_vector.calculator import DataVector
    from dsf.data_vector.projection import Projection
    from dsf.forecast import Forecast
    from dsf.hankel.transform import HankelTransform
    from dsf.modelling.model import Model
    from dsf.tomography.builder import Tomography

__all__ = [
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
]


def __getattr__(name: str) -> Any:
    """Lazily import public DSF classes when requested."""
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
