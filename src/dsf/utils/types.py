"""Shared type aliases for numerical arrays and forecast inputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ArrayLike",
    "BinPairs",
    "FloatArray",
    "FloatLike",
    "RedshiftDependent",
    "TomographicParameter",
    "ScalarOrPerBin",
    "SpectrumInput",
    "TomoBins",
    "TomographyInputs",
]

FloatArray: TypeAlias = NDArray[np.float64]
FloatLike: TypeAlias = float | FloatArray
ArrayLike: TypeAlias = FloatArray | list[float] | tuple[float, ...]

BinPairs: TypeAlias = list[tuple[int, int]]
TomoBins: TypeAlias = dict[int, dict[str, Any]]
TomographyInputs: TypeAlias = dict[str, Any]


RedshiftDependent: TypeAlias = float | tuple[ArrayLike, ArrayLike]

TomographicParameter: TypeAlias = (
    RedshiftDependent | list[float] | FloatArray | Mapping[int, RedshiftDependent]
)

ScalarOrPerBin: TypeAlias = float | ArrayLike | Sequence[float] | Mapping[int, float]

SpectrumInput: TypeAlias = ArrayLike | Callable[..., FloatArray]
