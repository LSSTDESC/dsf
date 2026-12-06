r"""Excess surface density profiles for galaxy-galaxy lensing.

This module evaluates the projected excess surface density,

.. math::

    \Delta\Sigma(R, z) = \bar{\Sigma}(<R, z) - \Sigma(R, z),

from CCL ``Pk2D`` objects using a second-order Hankel transform.
The main use case is the galaxy-galaxy lensing observable around a lens
sample, optionally averaged over a lens-bin redshift distribution.

The returned profiles use projected comoving radii in Mpc/h and are reported in
:math:`h M_\odot / \mathrm{pc}^2`. Any conversion between comoving and proper
surface-density conventions should be applied consistently at the likelihood
or data-vector level.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import NDArray

from dsf.modelling.model import Model
from dsf.utils.converters import redshift_to_scale_factor, resolve_h
from dsf.utils.integrators import (
    normalize_distribution,
    restrict_integration_interval,
    weighted_trapezoid_average,
)
from dsf.utils.validators import (
    validate_finite_scalar,
    validate_positive_1d_array,
    validate_redshift_distribution,
    validate_scale_factor,
)

from .projection import Projection

__all__ = ["DataVector", "stellar_point_mass_delta_sigma"]


class DataVector:
    r"""Calculate excess surface density profiles from a 3D matter profile.

    The calculator evaluates

    .. math::

        \Delta\Sigma(R, z) = \bar{\Sigma}(<R, z) - \Sigma(R, z),

    where :math:`\Sigma(R, z)` is the projected surface density and
    :math:`\bar{\Sigma}(<R, z)` is its mean within projected radius
    :math:`R`.

    The underlying 3D density profile is supplied through a DSF model,
    a precomputed density-weighted CCL ``Pk2D`` object, or a custom
    power-spectrum function.
    """

    def __init__(
        self,
        pk2d_func: Callable[..., ccl.Pk2D] | None = None,
        *,
        model: Model | None = None,
        pk2d: ccl.Pk2D | None = None,
    ) -> None:
        """Initialize the calculator with a density profile.

        Args:
            pk2d_func: Custom function returning a density-weighted
                CCL power spectrum.
            model: Configured DSF physical model.
            pk2d: Precomputed density-weighted CCL power spectrum.
        """
        if sum(value is not None for value in (pk2d_func, model, pk2d)) != 1:
            raise ValueError("Supply exactly one of model, pk2d, or pk2d_func.")

        self.model = model
        self.pk2d = pk2d
        self.pk2d_func = pk2d_func

    def _power_spectrum(
        self,
        cosmo: ccl.Cosmology,
        *,
        h_ref: float | None = None,
        **parameters: Any,
    ) -> ccl.Pk2D:
        """Resolve the configured density-weighted power spectrum.

        Args:
            cosmo: CCL cosmology.
            h_ref: Reference Hubble parameter defining the model units.
            **parameters: Physical model parameter overrides.

        Returns:
            Density-weighted CCL power spectrum.
        """
        if self.model is not None:
            return self.model.power_spectra(
                cosmo,
                h_ref=h_ref,
                **parameters,
            )["pk_deltasigma"]

        if self.pk2d is not None:
            if parameters:
                raise ValueError("Cannot override parameters of a precomputed spectrum.")
            return self.pk2d

        return self.pk2d_func(cosmo=cosmo, **parameters)

    def _delta_sigma_from_profile(
        self,
        profile: Projection,
        r: NDArray[np.float64],
        a: float,
        cosmo: ccl.Cosmology,
        h_ref: float,
    ) -> NDArray[np.float64]:
        r"""Evaluate the excess surface density from a CCL power spectrum.

        Args:
            profile: Standalone excess surface density projection.
            r: Projected comoving radii in Mpc/h.
            a: Scale factor at which the lensing profile is evaluated.
            cosmo: CCL cosmology object.
            h_ref: Reference Hubble parameter defining the radius and
                surface-density units.

        Returns:
            Excess surface density :math:`\Delta\Sigma(R)` in
            :math:`h M_\odot / \mathrm{pc}^2`.
        """
        validate_scale_factor(a)

        delta_sigma = np.asarray(
            profile.delta_sigma(
                cosmo=cosmo,
                r=r,
                a=a,
                h_ref=h_ref,
            ),
            dtype=float,
        )

        if np.any(~np.isfinite(delta_sigma)):
            bad = np.where(~np.isfinite(delta_sigma))[0]
            first_bad = int(bad[0])

            raise FloatingPointError(
                "Non-finite Delta Sigma values at one scale factor. "
                f"First bad index: {first_bad}. "
                f"r = {r[first_bad]}, a = {a}."
            )

        return delta_sigma

    def delta_sigma(
        self,
        r: NDArray[np.float64],
        a: float,
        cosmo: ccl.Cosmology,
        pk2d_kwargs: dict[str, Any] | None = None,
        *,
        k: NDArray[np.float64] | None = None,
        h_ref: float | None = None,
        **parameters: Any,
    ) -> NDArray[np.float64]:
        r"""Calculate :math:`\Delta\Sigma(R)` at a single lens redshift.

        This is the excess projected surface density associated with the chosen
        3D density profile,

        .. math::

            \Delta\Sigma(R) = \bar{\Sigma}(<R) - \Sigma(R).

        Args:
            r: Projected comoving radii in Mpc/h.
            a: Scale factor of the lens redshift.
            cosmo: CCL cosmology object.
            h_ref: Reference Hubble parameter defining the radius and
                surface-density units. Defaults to the cosmology's h.
            pk2d_kwargs: Additional parameters for the 3D profile model.
            k: Array of wavenumbers in 1/Mpc at which to evaluate the density profile.
            **parameters: Physical model parameter overrides.

        Returns:
            Excess surface density in :math:`h M_\odot / \mathrm{pc}^2`.
        """
        r_arr = validate_positive_1d_array(r, "r")
        h_ref = resolve_h(cosmo, h_ref)

        if pk2d_kwargs is not None:
            if parameters.keys() & pk2d_kwargs.keys():
                raise ValueError("Duplicate model parameter overrides.")
            parameters = {**pk2d_kwargs, **parameters}

        pk2d = self._power_spectrum(cosmo, h_ref=h_ref, **parameters)
        profile = Projection(pk2d=pk2d, k=k)

        return self._delta_sigma_from_profile(
            profile=profile,
            r=r_arr,
            a=a,
            cosmo=cosmo,
            h_ref=h_ref,
        )

    def delta_sigma_lens_bin(
        self,
        r: NDArray[np.float64],
        lens_dndz: tuple[NDArray[np.float64], NDArray[np.float64]],
        cosmo: ccl.Cosmology,
        pk2d_kwargs: dict[str, Any] | None = None,
        *,
        profile: Projection | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        k: NDArray[np.float64] | None = None,
        h_ref: float | None = None,
        **parameters: Any,
    ) -> NDArray[np.float64]:
        r"""Calculate lens-bin-averaged :math:`\Delta\Sigma(R)`.

        For a lens sample with redshift distribution :math:`n_l(z)`, this
        returns the redshift-weighted excess surface density,

        .. math::

            \langle \Delta\Sigma(R) \rangle =
            \frac{\int dz\, n_l(z)\,\Delta\Sigma(R, z)}
                 {\int dz\, n_l(z)}.

        This is useful when the observable is assigned to a tomographic lens bin
        rather than to a single effective lens redshift.

        Args:
            r: Projected comoving radii in Mpc/h.
            lens_dndz: Tuple ``(z, n_z)`` describing the lens-bin redshift
                distribution.
            cosmo: CCL cosmology object.
            h_ref: Reference Hubble parameter defining the radius and
                surface-density units. Defaults to the cosmology's h.
            pk2d_kwargs: Additional parameters for the 3D profile model.
            profile: Optional precomputed Delta Sigma projection.
            z_min: Optional exact lower integration boundary within the
                supplied redshift grid.
            z_max: Optional exact upper integration boundary within the
                supplied redshift grid.
            k: Array of wavenumbers in 1/Mpc at which to evaluate the density profile.
            **parameters: Physical model parameter overrides.

        Returns:
            Lens-bin-averaged excess surface density in
            :math:`h M_\odot / \mathrm{pc}^2`.
        """
        r_arr = validate_positive_1d_array(r, "r")
        h_ref = resolve_h(cosmo, h_ref)

        if pk2d_kwargs is not None:
            if parameters.keys() & pk2d_kwargs.keys():
                raise ValueError("Duplicate model parameter overrides.")
            parameters = {**pk2d_kwargs, **parameters}

        z_arr, nz_arr = validate_redshift_distribution(
            lens_dndz[0],
            lens_dndz[1],
            name="lens_dndz",
        )

        z_use, nz_use = restrict_integration_interval(
            z_arr,
            nz_arr,
            x_min=z_min,
            x_max=z_max,
        )

        nz_norm = normalize_distribution(z_use, nz_use)

        if profile is not None and parameters:
            raise ValueError("Cannot override parameters of a precomputed projection.")

        if profile is None:
            pk2d = self._power_spectrum(cosmo, h_ref=h_ref, **parameters)
            profile = Projection(pk2d=pk2d, k=k)

        delta_sigma_arr = np.zeros((z_use.size, r_arr.size), dtype=float)

        for index in np.flatnonzero(nz_use > 0.0):
            delta_sigma_arr[index] = self._delta_sigma_from_profile(
                profile=profile,
                r=r_arr,
                a=float(redshift_to_scale_factor(z_use[index])),
                cosmo=cosmo,
                h_ref=h_ref,
            )

        if np.any(~np.isfinite(delta_sigma_arr)):
            bad = np.argwhere(~np.isfinite(delta_sigma_arr))
            first_z_index, first_r_index = bad[0]

            raise FloatingPointError(
                "Non-finite Delta Sigma values before redshift integration. "
                f"First bad index: {first_z_index}, {first_r_index}. "
                f"z = {z_use[first_z_index]}, "
                f"r index = {first_r_index}."
            )

        delta_sigma_mean = weighted_trapezoid_average(
            z_use,
            delta_sigma_arr,
            nz_norm,
            axis=0,
            normalize_weights=False,
        )

        if np.any(~np.isfinite(delta_sigma_mean)):
            bad = np.where(~np.isfinite(delta_sigma_mean))[0]
            first_bad = int(bad[0])

            raise FloatingPointError(
                "Non-finite Delta Sigma values after redshift integration. "
                f"First bad index: {first_bad}."
            )

        return delta_sigma_mean

    def stacked_delta_sigma(
        self,
        r: NDArray[np.float64],
        tomography: Mapping[str, Any],
        cosmo: ccl.Cosmology,
        pk2d_kwargs: dict[str, Any] | None = None,
        *,
        k: NDArray[np.float64] | None = None,
        h_ref: float | None = None,
        **parameters: Any,
    ) -> NDArray[np.float64]:
        r"""Calculate the stacked tomographic :math:`\Delta\Sigma` data vector.

        The profile is evaluated once per unique lens bin and repeated in the
        exact lens-source bin-pair order supplied by the tomography.

        Args:
            r: Projected comoving radii in Mpc/h.
            tomography: Tomography products containing lens bins and bin pairs.
            cosmo: CCL cosmology object.
            h_ref: Reference Hubble parameter defining the radius and
                surface-density units. Defaults to the cosmology's h.
            pk2d_kwargs: Additional parameters for the profile model.
            k: Array of wavenumbers in 1/Mpc at which to evaluate the density profile.
            **parameters: Physical model parameter overrides.

        Returns:
            Stacked Delta Sigma vector in :math:`h M_\odot / \mathrm{pc}^2`.
        """
        h_ref = resolve_h(cosmo, h_ref)

        if pk2d_kwargs is not None:
            if parameters.keys() & pk2d_kwargs.keys():
                raise ValueError("Duplicate model parameter overrides.")
            parameters = {**pk2d_kwargs, **parameters}

        lens_result = tomography["lens_result"]
        bin_pairs = tomography["bin_pairs"]

        lens_z = np.asarray(lens_result.z, dtype=float)

        unique_lens_bins = sorted({int(lens_bin) for lens_bin, _ in bin_pairs})
        block_by_lens_bin = {}

        pk2d = self._power_spectrum(cosmo, h_ref=h_ref, **parameters)
        profile = Projection(pk2d=pk2d, k=k)

        for lens_bin in unique_lens_bins:
            block_by_lens_bin[lens_bin] = self.delta_sigma_lens_bin(
                r,
                lens_dndz=(lens_z, np.asarray(lens_result.bins[lens_bin], dtype=float)),
                cosmo=cosmo,
                profile=profile,
                h_ref=h_ref,
            )

        blocks = [block_by_lens_bin[int(lens_bin)] for lens_bin, _ in bin_pairs]

        return np.concatenate(blocks)


def stellar_point_mass_delta_sigma(
    r: NDArray[np.float64],
    log10_mstellar: float,
) -> NDArray[np.float64]:
    r"""Calculate the stellar point-mass contribution to :math:`\Delta\Sigma`.

    The stellar mass of the lens galaxy contributes a small-scale point-mass
    term,

    .. math::

        \Delta\Sigma_\star(R) = \frac{M_\star}{\pi R^2}.

    This contribution is most relevant at small projected separations where the
    lens galaxy's stellar mass is non-negligible compared with the extended
    dark-matter contribution.

    Args:
        r: Projected comoving radii in Mpc/h.
        log10_mstellar: Base-10 logarithm of the stellar mass
            in :math:`M_\odot/h`.

    Returns:
        Stellar point-mass contribution in
        :math:`h M_\odot / \mathrm{pc}^2`.
    """
    r_arr = validate_positive_1d_array(r, "r")
    validate_finite_scalar(log10_mstellar, "log10_mstellar")

    return np.asarray(
        (10.0**log10_mstellar) / (np.pi * r_arr**2 * 1.0e12),
        dtype=float,
    )
