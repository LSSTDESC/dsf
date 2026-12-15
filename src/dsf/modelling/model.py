"""Unified configuration of galaxy-galaxy lensing models."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from inspect import signature
from typing import Any

import numpy as np
import pyccl as ccl

from dsf.modelling.halo import (
    build_halo_components,
    halo_galaxy_bias,
    halo_power_spectra,
)
from dsf.modelling.intrinsic_alignments import pk2d_nla
from dsf.utils.converters import resolve_h
from dsf.utils.interpolators import evaluate_redshift_dependent
from dsf.utils.types import FloatArray, TomographicParameter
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

_IA_PARAMETERS = {"A_IA", "C1rhocrit", "b_g"}

_MAG_PARAMETERS = {"alpha_lens"}


class Model:
    """Configure the physical model for galaxy-galaxy lensing.

    Construct halo model spectra using CCL, with optional baryonic
    concentration rescaling, intrinsic alignments, and lens
    magnification.

    Models can be configured through halo prescriptions and galaxy
    profile parameters, or through explicitly supplied CCL halo
    components. These construction modes are mutually exclusive.
    """

    def __init__(
        self,
        *,
        k_array: FloatArray,
        a_array: FloatArray,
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
        magnification: Mapping[str, Any] | None = None,
    ) -> None:
        r"""Initialize the physical model.

        Args:
            k_array: Comoving wavenumbers in
                :math:`h_{\mathrm{ref}}\,\mathrm{Mpc}^{-1}`.
            a_array: Scale factor grid.
            halo: CCL halo prescriptions specified by ``mass_def``,
                ``mass_function``, ``halo_bias``, and ``concentration``.
            galaxy_parameters: Galaxy profile parameters.
                Omitted parameters retain their constructor defaults.
            galaxy_profile_class: Galaxy profile constructor.
                If None, use the native CCL HOD profile.
                Constructors accepting ``h_ref`` receive its resolved value.
            galaxy_2pt_class: Galaxy two-point profile constructor.
                If None, use CCL's HOD two-point profile.
                Required for custom galaxy profiles.
            galaxy_2pt_parameters: Fixed two-point profile parameters.
            forecast_parameters: Continuous galaxy profile parameters
                available for forecasting. Custom profiles require an
                explicit selection.
            log_mass_parameters: Parameters expressed as base-10
                logarithms of masses in
                :math:`h_{\mathrm{ref}}^{-1}M_\odot`.
                For the native HOD, these are the standard mass intercepts
                unless explicitly overridden.
            hmc: Preconstructed CCL halo model calculator.
            matter_profile: Preconstructed matter profile.
            galaxy_profile: Preconstructed galaxy profile.
            galaxy_2pt: Preconstructed galaxy two-point profile.
            baryons: Baryonic concentration rescaling through ``f_c``.
            intrinsic_alignments: NLA configuration with ``A_IA``,
                ``C1rhocrit``, and ``b_g``. If ``b_g`` is omitted,
                calculate the galaxy bias from the halo model.
            magnification: Lens magnification configuration with
                ``alpha_lens``. An omitted slope is set to unity.

        Raises:
            ValueError: If the grids or configuration are invalid,
                native halo components are incomplete or combined with
                model configuration, a custom profile lacks a two-point
                constructor, or parameter names are unknown or ambiguous.

        Notes:
            Systematics are disabled when their configuration is None.
            Alignment amplitudes and magnification slopes may be shared,
            redshift-dependent, or specified per tomographic bin.

            Explicitly supplied CCL components do not support model
            parameter overrides or additional systematics configuration.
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
                    magnification,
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
        self.magnification = None if magnification is None else dict(magnification)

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

        if self.magnification is not None:
            self._validate_parameters(
                self.magnification,
                _MAG_PARAMETERS,
                "magnification",
            )

        systematics_parameters = set()

        if self.baryons is not None:
            systematics_parameters.update(_BARYON_PARAMETERS)

        if self.intrinsic_alignments is not None:
            systematics_parameters.update(_IA_PARAMETERS)

        if self.magnification is not None:
            systematics_parameters.update(_MAG_PARAMETERS)

        ambiguous = self._galaxy_parameters & systematics_parameters

        if ambiguous:
            raise ValueError(f"Ambiguous model parameters: {sorted(ambiguous)}.")

    @staticmethod
    def _validate_parameters(
        parameters: Mapping[str, Any],
        allowed: set[str],
        name: str,
    ) -> None:
        """Validate the names of model parameters.

        Args:
            parameters: Configured parameter values.
            allowed: Supported parameter names.
            name: Model component name used in error messages.

        Raises:
            ValueError: If any parameter name is unsupported.
        """
        unknown = set(parameters) - allowed

        if unknown:
            raise ValueError(f"Unknown {name} parameters: {sorted(unknown)}.")

    @property
    def forecastable_parameters(self) -> frozenset[str]:
        """Continuous parameters available for forecasting.

        Empty when preconstructed CCL halo components are supplied.
        """
        if self._native_halo:
            return frozenset()

        parameters = set(self._forecast_parameters)

        if self.baryons is not None:
            parameters.update(_BARYON_PARAMETERS)

        if self.intrinsic_alignments is not None:
            parameters.update(_IA_PARAMETERS)

        if self.magnification is not None:
            parameters.update(_MAG_PARAMETERS)

        return frozenset(parameters)

    def validate_forecast_parameters(
        self,
        names: Collection[str],
    ) -> None:
        """Validate the names of varied physical model parameters.

        Args:
            names: Parameter names, including ``A_IA_<index>`` and
                ``alpha_lens_<index>`` for tomographic overrides.

        Raises:
            ValueError: If parameters are unknown, disabled,
                non-forecastable, or combine shared and per-bin overrides.
        """
        unknown = set(names) - self.forecastable_parameters

        for name in ("A_IA", "alpha_lens"):
            if name not in self.forecastable_parameters:
                continue

            prefix = f"{name}_"
            per_bin = set()

            for key in unknown:
                if not key.startswith(prefix):
                    continue

                suffix = key[len(prefix) :]

                if suffix.isascii() and suffix.isdecimal():
                    if suffix == str(int(suffix)):
                        per_bin.add(key)

            if per_bin and name in names:
                raise ValueError(f"Cannot combine shared and per-bin overrides for {name}.")

            unknown -= per_bin

        if unknown:
            raise ValueError(
                f"Unknown, disabled, or non-forecastable model parameters: {sorted(unknown)}."
            )

    def tomographic_power_spectra(
        self,
        cosmo: ccl.Cosmology,
        tomography: Mapping[str, Any],
        *,
        h_ref: float | None = None,
        **parameters: Any,
    ) -> dict[str, ccl.Pk2D]:
        """Construct power spectra for tomographic lensing observables.

        Intrinsic alignment spectra use unit alignment amplitude so
        population-dependent amplitudes can be applied during projection.

        Args:
            cosmo: Cosmology.
            tomography: Lens and source tomography products.
            h_ref: Reference Hubble parameter defining the input units.
                If None, use the cosmology's h.
            **parameters: Physical parameter overrides, including
                named tomographic overrides.

        Returns:
            Spectra following the conventions of
            :meth:`power_spectra`, with unit alignment amplitude
            when intrinsic alignments are enabled.

        Raises:
            ValueError: If physical parameter overrides are invalid.
        """
        resolved = self.resolve_parameters(tomography, **parameters)

        return self.power_spectra(
            cosmo,
            h_ref=h_ref,
            unit_ia=self.intrinsic_alignments is not None,
            **resolved,
        )

    def resolve_parameters(
        self,
        tomography: Mapping[str, Any],
        **parameters: Any,
    ) -> dict[str, Any]:
        """Resolve physical parameter overrides for tomographic populations.

        Args:
            tomography: Lens and source tomography products.
            **parameters: Physical parameter overrides, including
                ``A_IA_<index>`` for source bins and
                ``alpha_lens_<index>`` for lens bins.

        Returns:
            Resolved overrides with named tomographic parameters
            represented as mappings of original bin indices to values.

        Raises:
            ValueError: If parameters are unknown, disabled, ambiguous,
                or refer to invalid tomographic bins.

        Notes:
            Per-bin overrides replace the corresponding population
            parameter with a constant while retaining the configured
            values for other bins.
        """
        resolved = dict(parameters)

        configurations = (
            (
                "A_IA",
                self.intrinsic_alignments,
                "source_result",
                0.0,
            ),
            (
                "alpha_lens",
                self.magnification,
                "lens_result",
                1.0,
            ),
        )

        for name, config, population, default in configurations:
            prefix = f"{name}_"

            overrides = {
                key: value
                for key, value in resolved.items()
                if key.startswith(prefix) and key not in self.forecastable_parameters
            }

            if not overrides:
                continue

            if config is None:
                raise ValueError(f"{name} is disabled.")

            if name in resolved:
                raise ValueError(f"Cannot combine shared and per-bin overrides for {name}.")

            indices = list(tomography[population].bin_indices)
            parameter: TomographicParameter = config.get(name, default)

            if isinstance(parameter, Mapping):
                values = dict(parameter)
            elif isinstance(parameter, (list, np.ndarray)):
                if len(parameter) != len(indices):
                    raise ValueError(f"{name} must match the number of tomographic bins.")
                values = dict(zip(indices, parameter, strict=True))
            else:
                values = dict.fromkeys(indices, parameter)

            if set(values) != set(indices):
                raise ValueError(f"{name} has inconsistent bin indices.")

            for key, value in overrides.items():
                suffix = key[len(prefix) :]

                if not suffix.isdecimal():
                    raise ValueError(f"Invalid tomographic parameter: {key!r}.")

                index = int(suffix)

                if suffix != str(index) or index not in indices:
                    raise ValueError(f"Unknown tomographic parameter: {key!r}.")

                validate_finite_scalar(value, key)
                values[index] = float(value)
                resolved.pop(key)

            resolved[name] = values

        allowed = set(self._galaxy_parameters)

        if self.baryons is not None:
            allowed.update(_BARYON_PARAMETERS)

        if self.intrinsic_alignments is not None:
            allowed.update(_IA_PARAMETERS)

        if self.magnification is not None:
            allowed.update(_MAG_PARAMETERS)

        if self._native_halo:
            allowed.clear()

        unknown = set(resolved) - allowed

        if unknown:
            raise ValueError(
                f"Unknown, disabled, or non-forecastable parameters: {sorted(unknown)}."
            )

        return resolved

    def power_spectra(
        self,
        cosmo: ccl.Cosmology,
        *,
        h_ref: float | None = None,
        unit_ia: bool = False,
        compute_gm: bool = True,
        compute_gg: bool = True,
        **parameters: Any,
    ) -> dict[str, ccl.Pk2D]:
        r"""Construct the configured three-dimensional power spectra.

        Args:
            cosmo: Cosmology.
            h_ref: Reference Hubble parameter defining the input
                wavenumber and mass conventions.
                If None, use the cosmology's h.
            unit_ia: Use unit intrinsic alignment amplitude.
            compute_gm: If True, compute the galaxy-matter spectrum.
            compute_gg: If True, compute the galaxy-galaxy spectrum.
            **parameters: Parameter overrides for enabled components.
                Magnification overrides do not modify these spectra.

        Returns:
            Spectra in native CCL units, indexed by:

            - ``pk_gm``: Galaxy-matter spectrum in cubic Mpc.
            - ``pk_gg``: Galaxy-galaxy spectrum in cubic Mpc.
            - ``pk_deltasigma``: Galaxy-matter spectrum weighted by
              the present-day comoving mean matter density, in solar masses.
            - ``pk_gi``: Galaxy-intrinsic spectrum in cubic Mpc,
              included when the effective alignment amplitude is nonzero.

        Raises:
            ValueError: If parameter overrides are invalid, native halo
                components receive overrides, or per-bin alignment
                amplitudes are supplied without unit-amplitude modelling.

        Notes:
            Wavenumbers are multiplied by ``h_ref`` and explicitly
            supplied logarithmic mass parameters designated for conversion
            are shifted by :math:`-\log_{10}(h_{\mathrm{ref}})`
            before constructing the CCL components.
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
            elif name in _MAG_PARAMETERS and self.magnification is not None:
                continue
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
                compute_gm=compute_gm,
                compute_gg=compute_gg,
            )

        if "h_ref" in self._galaxy_parameters:
            galaxy_parameters["h_ref"] = h_ref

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
            compute_gm=compute_gm,
            compute_gg=compute_gg,
        )

        if ia is None:
            return spectra

        A_IA = 1.0 if unit_ia else ia.get("A_IA", 0.0)

        if not unit_ia and isinstance(A_IA, (Mapping, list, np.ndarray)):
            raise ValueError(
                "Per-bin intrinsic alignment amplitudes require "
                "a tomographic calculation or unit_ia=True."
            )

        alignment = evaluate_redshift_dependent(
            1.0 / self.a_array - 1.0,
            A_IA,
            name="A_IA",
        )

        if np.all(alignment == 0.0):
            return spectra

        b_g = ia.get("b_g")

        if b_g is None:
            b_g = np.array(
                [
                    halo_galaxy_bias(
                        cosmo,
                        a=float(a),
                        hmc=components["hmc"],
                        galaxy_profile=components["galaxy_profile"],
                    )
                    for a in self.a_array
                ]
            )

        pk_ia = pk2d_nla(
            cosmo,
            **grids,
            A_IA=A_IA,
            C1rhocrit=ia.get("C1rhocrit", 0.0134),
            b_g=b_g,
        )

        spectra["pk_gi"] = pk_ia["pk_gi"]

        return spectra
