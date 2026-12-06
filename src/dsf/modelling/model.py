"""Unified configuration of galaxy-galaxy lensing models."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from inspect import signature
from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import NDArray

from dsf.modelling.halo import (
    build_halo_components,
    halo_galaxy_bias,
    halo_power_spectra,
)
from dsf.modelling.intrinsic_alignments import pk2d_nla
from dsf.utils.converters import resolve_h
from dsf.utils.validators import (
    validate_finite_scalar,
    validate_pk2d_grids,
)

__all__ = ["Model"]


_HOD_FORECASTABLE_PARAMETERS = {
    name
    for name, parameter in signature(ccl.halos.HaloProfileHOD).parameters.items()
    if isinstance(parameter.default, float) and name != "a_pivot"
}

_HOD_MASS_PARAMETERS = {
    "log10Mmin_0",
    "log10M0_0",
    "log10M1_0",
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
        halo: Mapping[str, Any] | None = None,
        galaxy_parameters: Mapping[str, Any] | None = None,
        galaxy_profile_class: type[ccl.halos.HaloProfile] | None = None,
        galaxy_2pt_class: type[ccl.halos.Profile2pt] | None = None,
        galaxy_2pt_parameters: Mapping[str, Any] | None = None,
        forecast_parameters: Collection[str] | None = None,
        log_mass_parameters: Collection[str] | None = None,
        hmc: ccl.halos.HMCalculator | None = None,
        matter_profile: ccl.halos.HaloProfile | None = None,
        galaxy_profile: ccl.halos.HaloProfile | None = None,
        galaxy_2pt: ccl.halos.Profile2pt | None = None,
        baryons: Mapping[str, Any] | None = None,
        intrinsic_alignments: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the physical model.

        Args:
            k_array: Wavenumber grid in h/Mpc.
            a_array: Scale-factor grid.
            halo: Native CCL halo prescription configuration.
            galaxy_parameters: HOD profile parameters. Logarithmic mass parameters
                are expressed in log10(Msun/h). Omitted parameters retain
                their native CCL defaults.
            galaxy_profile_class: Galaxy profile constructor.
                Defaults to the native CCL HOD profile.
            galaxy_2pt_class: Galaxy two-point profile constructor.
                Defaults to Profile2ptHOD for the native HOD profile.
            galaxy_2pt_parameters: Fixed two-point profile parameters.
            forecast_parameters: Explicit continuous galaxy profile parameters.
                Required to enable parameter forecasting for custom profiles.
            log_mass_parameters: Galaxy parameters expressed in log10(Msun/h).
                Defaults to the standard HOD mass intercepts for native HOD.
                Custom profile parameters otherwise retain native units.
            hmc: Native CCL halo-model calculator.
            matter_profile: Native CCL matter profile.
            galaxy_profile: Native CCL galaxy profile.
            galaxy_2pt: Native CCL galaxy two-point profile.
            baryons: Baryonic concentration rescaling parameters.
                If None, baryonic modifications are disabled.
            intrinsic_alignments: Nonlinear alignment parameters.
                If None, intrinsic alignments are disabled.
        """
        k_arr, a_arr = validate_pk2d_grids(k_array, a_array)

        self.k_array = k_arr.copy()
        self.a_array = a_arr.copy()

        components = (hmc, matter_profile, galaxy_profile, galaxy_2pt)
        self._native_halo = any(component is not None for component in components)

        if self._native_halo:
            if any(component is None for component in components):
                raise ValueError("All native halo components must be supplied.")

            if any(
                config is not None
                for config in (
                    halo,
                    galaxy_parameters,
                    galaxy_profile_class,
                    galaxy_2pt_class,
                    galaxy_2pt_parameters,
                    forecast_parameters,
                    log_mass_parameters,
                    baryons,
                    intrinsic_alignments,
                )
            ):
                raise ValueError(
                    "Native halo components cannot be combined with model configuration."
                )

        self.hmc = hmc
        self.matter_profile = matter_profile
        self.galaxy_profile = galaxy_profile
        self.galaxy_2pt = galaxy_2pt

        self.halo = None if halo is None else dict(halo)

        if self.halo is not None:
            unknown = set(self.halo) - {
                "mass_def",
                "mass_function",
                "halo_bias",
                "concentration",
            }

            if unknown:
                raise ValueError(f"Unknown halo configuration parameters: {sorted(unknown)}")

        self.galaxy_profile_class = (
            ccl.halos.HaloProfileHOD if galaxy_profile_class is None else galaxy_profile_class
        )

        standard_hod = self.galaxy_profile_class is ccl.halos.HaloProfileHOD

        if galaxy_2pt_class is None:
            if not standard_hod:
                raise ValueError("Custom galaxy profiles require an explicit galaxy_2pt_class.")
            galaxy_2pt_class = ccl.halos.Profile2ptHOD

        self.galaxy_2pt_class = galaxy_2pt_class
        self.galaxy_2pt_parameters = dict(galaxy_2pt_parameters or {})

        self._galaxy_parameters = set(signature(self.galaxy_profile_class).parameters) - {
            "self",
            "mass_def",
            "concentration",
        }

        self._forecast_parameters = (
            set(_HOD_FORECASTABLE_PARAMETERS if standard_hod else ())
            if forecast_parameters is None
            else set(forecast_parameters)
        )

        self._log_mass_parameters = (
            set(_HOD_MASS_PARAMETERS if standard_hod else ())
            if log_mass_parameters is None
            else set(log_mass_parameters)
        )

        for names in (
            self._forecast_parameters,
            self._log_mass_parameters,
        ):
            unknown = names - self._galaxy_parameters

            if unknown:
                raise ValueError(f"Unknown galaxy profile parameters: {sorted(unknown)}.")

        self.galaxy_parameters = dict(galaxy_parameters or {})
        self.baryons = None if baryons is None else dict(baryons)
        self.intrinsic_alignments = (
            None if intrinsic_alignments is None else dict(intrinsic_alignments)
        )

        self._validate_parameters(
            self.galaxy_parameters,
            self._galaxy_parameters,
            "galaxy profile",
        )

        if self.baryons is not None:
            self._validate_parameters(self.baryons, _BARYON_PARAMETERS, "baryonic")

        if self.intrinsic_alignments is not None:
            self._validate_parameters(
                self.intrinsic_alignments,
                _IA_PARAMETERS,
                "intrinsic alignment",
            )

        systematics_parameters = set()

        if self.baryons is not None:
            systematics_parameters.update(_BARYON_PARAMETERS)

        if self.intrinsic_alignments is not None:
            systematics_parameters.update(_IA_PARAMETERS)

        ambiguous = self._galaxy_parameters & systematics_parameters

        if ambiguous:
            raise ValueError(f"Ambiguous model parameters: {sorted(ambiguous)}.")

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

    @property
    def forecastable_parameters(self) -> frozenset[str]:
        """Return continuous parameters of the enabled model components."""
        if self._native_halo:
            return frozenset()

        parameters = set(self._forecast_parameters)

        if self.baryons is not None:
            parameters.update(_BARYON_PARAMETERS)

        if self.intrinsic_alignments is not None:
            parameters.update(_IA_PARAMETERS - {"a_bias"})

        return frozenset(parameters)

    def power_spectra(
        self,
        cosmo: ccl.Cosmology,
        *,
        h_ref: float | None = None,
        **parameters: Any,
    ) -> dict[str, ccl.Pk2D]:
        """Construct the configured power spectra.

        Args:
            cosmo: CCL cosmology.
            h_ref: Reference Hubble parameter defining the units.
                Defaults to the cosmology's h.
            **parameters: Parameter overrides for enabled model components.

        Returns:
            Power spectra in native CCL units.
        """
        if self._native_halo and parameters:
            raise ValueError("Native halo parameter overrides are not supported yet.")

        galaxy_parameters = dict(self.galaxy_parameters)
        baryons = None if self.baryons is None else dict(self.baryons)
        ia = None if self.intrinsic_alignments is None else dict(self.intrinsic_alignments)

        for name, value in parameters.items():
            if name in self._galaxy_parameters:
                galaxy_parameters[name] = value
            elif name in _BARYON_PARAMETERS and baryons is not None:
                baryons[name] = value
            elif name in _IA_PARAMETERS and ia is not None:
                ia[name] = value
            else:
                raise ValueError(f"Unknown or disabled model parameter: {name!r}.")

        h_ref = resolve_h(cosmo, h_ref)

        grids = {
            "k_array": h_ref * self.k_array,
            "a_array": self.a_array,
        }

        if self._native_halo:
            return halo_power_spectra(
                cosmo,
                **grids,
                hmc=self.hmc,
                matter_profile=self.matter_profile,
                galaxy_profile=self.galaxy_profile,
                galaxy_2pt=self.galaxy_2pt,
            )

        for name in self._log_mass_parameters.intersection(galaxy_parameters):
            validate_finite_scalar(galaxy_parameters[name], name)
            galaxy_parameters[name] = galaxy_parameters[name] - np.log10(h_ref)

        halo = dict(self.halo or {})
        halo.update(
            galaxy_profile_class=self.galaxy_profile_class,
            galaxy_2pt_class=self.galaxy_2pt_class,
            galaxy_2pt_parameters=self.galaxy_2pt_parameters,
        )

        components = build_halo_components(
            **halo,
            galaxy_parameters=galaxy_parameters,
            **(baryons or {}),
        )

        spectra = halo_power_spectra(
            cosmo,
            **grids,
            **components,
        )

        if ia is None:
            return spectra

        A_IA = ia.get("A_IA", 0.0)
        validate_finite_scalar(A_IA, "A_IA")

        if A_IA == 0.0:
            return spectra

        b_g = ia.get("b_g")

        if b_g is None:
            bias_components = build_halo_components(
                **halo,
                galaxy_parameters=galaxy_parameters,
            )

            b_g = halo_galaxy_bias(
                cosmo,
                a=ia.get("a_bias", 1.0),
                hmc=bias_components["hmc"],
                galaxy_profile=bias_components["galaxy_profile"],
            )

        pk_ia = pk2d_nla(
            cosmo,
            **grids,
            A_IA=A_IA,
            C1rhocrit=ia.get("C1rhocrit", 0.0134),
            b_g=float(b_g),
        )

        spectra["pk_deltasigma"] = spectra["pk_deltasigma"] + pk_ia["pk_deltasigma"]

        return spectra
