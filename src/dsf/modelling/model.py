"""Unified configuration of galaxy-galaxy lensing models."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import signature
from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import NDArray

from dsf.modelling.baryons import pk2d_hod_baryonified
from dsf.modelling.combinations import (
    pk2d_hod_baryonified_with_nla,
    pk2d_hod_with_nla,
)
from dsf.modelling.hod import pk2d_hod
from dsf.utils.validators import validate_pk2d_grids

__all__ = ["Model"]


_HOD_PARAMETERS = (set(signature(ccl.halos.HaloProfileHOD).parameters) - {"self", "mass_def"}) | {
    "concentration"
}

_BARYON_PARAMETERS = {"f_c"}

_IA_PARAMETERS = {"A_IA", "C1rhocrit", "b_g", "a_bias"}


class Model:
    """Configure the physical model for galaxy-galaxy lensing."""

    def __init__(
        self,
        *,
        k_array: NDArray[np.float64],
        a_array: NDArray[np.float64],
        hod: Mapping[str, Any] | None = None,
        baryons: Mapping[str, Any] | None = None,
        intrinsic_alignments: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the physical model.

        Args:
            k_array: Wavenumber grid in 1/Mpc.
            a_array: Scale-factor grid.
            hod: HOD profile parameters.
            baryons: Baryonic concentration rescaling parameters.
                If None, baryonic modifications are disabled.
            intrinsic_alignments: Nonlinear alignment parameters.
                If None, intrinsic alignments are disabled.
        """
        k_arr, a_arr = validate_pk2d_grids(k_array, a_array)

        self.k_array = k_arr.copy()
        self.a_array = a_arr.copy()

        self.hod = dict(hod or {})
        self.baryons = None if baryons is None else dict(baryons)
        self.intrinsic_alignments = (
            None if intrinsic_alignments is None else dict(intrinsic_alignments)
        )

        self._validate_parameters(self.hod, _HOD_PARAMETERS, "HOD")

        if self.baryons is not None:
            self._validate_parameters(self.baryons, _BARYON_PARAMETERS, "baryonic")

        if self.intrinsic_alignments is not None:
            self._validate_parameters(
                self.intrinsic_alignments,
                _IA_PARAMETERS,
                "intrinsic alignment",
            )

    @staticmethod
    def _validate_parameters(
        parameters: Mapping[str, Any],
        allowed: set[str],
        name: str,
    ) -> None:
        """Validate the names of model parameters."""
        unknown = set(parameters) - allowed

        if unknown:
            raise ValueError(f"Unknown {name} parameters: {sorted(unknown)}.")

    def power_spectra(
        self,
        cosmo: ccl.Cosmology,
        **parameters: Any,
    ) -> dict[str, ccl.Pk2D]:
        """Construct the configured power spectra.

        Args:
            cosmo: CCL cosmology.
            **parameters: Parameter overrides for enabled model components.

        Returns:
            Power spectra for the data vector and covariance.
        """
        hod = dict(self.hod)
        baryons = None if self.baryons is None else dict(self.baryons)
        ia = None if self.intrinsic_alignments is None else dict(self.intrinsic_alignments)

        for name, value in parameters.items():
            if name in _HOD_PARAMETERS:
                hod[name] = value
            elif name in _BARYON_PARAMETERS and baryons is not None:
                baryons[name] = value
            elif name in _IA_PARAMETERS and ia is not None:
                ia[name] = value
            else:
                raise ValueError(f"Unknown or disabled model parameter: {name!r}.")

        grids = {
            "k_array": self.k_array,
            "a_array": self.a_array,
        }

        if baryons is not None and ia is not None:
            return pk2d_hod_baryonified_with_nla(cosmo, **grids, **hod, **baryons, **ia)

        if baryons is not None:
            return pk2d_hod_baryonified(cosmo, **grids, **hod, **baryons)

        if ia is not None:
            return pk2d_hod_with_nla(cosmo, **grids, **hod, **ia)

        return pk2d_hod(cosmo, **grids, **hod)
