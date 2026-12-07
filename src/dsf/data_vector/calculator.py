r"""Excess surface density profiles for galaxy-galaxy lensing.

This module evaluates the projected excess surface density,

.. math::

    \Delta\Sigma(R, z) = \bar{\Sigma}(<R, z) - \Sigma(R, z),

from CCL ``Pk2D`` objects using a second-order Hankel transform.
The main use case is the galaxy-galaxy lensing observable around a lens
sample, optionally averaged over a lens bin redshift distribution.

The returned profiles use projected comoving radii in Mpc/h and are reported in
:math:`h M_\odot / \mathrm{pc}^2`. Any conversion between comoving and proper
surface density conventions should be applied consistently at the likelihood
or data vector level.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import NDArray

from dsf.lensing.pair_weights import (
    lens_pair_geometry,
    pair_weighted_delta_sigma,
    tomographic_source_moments,
)
from dsf.modelling import model as model_module
from dsf.modelling.mag_bias import magnification_shear
from dsf.utils.converters import redshift_to_scale_factor, resolve_h
from dsf.utils.integrators import (
    normalize_distribution,
    restrict_integration_interval,
    weighted_trapezoid_average,
)
from dsf.utils.interpolators import evaluate_tomographic_parameter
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
    power spectrum function.
    """

    def __init__(
        self,
        pk2d_func: Callable[..., ccl.Pk2D] | None = None,
        *,
        model: model_module.Model | None = None,
        pk2d: ccl.Pk2D | None = None,
        pk_gi: ccl.Pk2D | None = None,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the calculator with a density profile.

        Args:
            pk2d_func: Custom function returning a density-weighted
                CCL power spectrum.
            model: Configured DSF physical model.
            pk2d: Precomputed density-weighted CCL power spectrum.
            pk_gi: Optional precomputed galaxy-intrinsic cross-spectrum
                in native CCL units. Requires ``pk2d``.
            taper: Whether to taper spectra before radial projection.
                Defaults to False.
            taper_kwargs: Optional spectrum taper settings.
                Wavenumber limits are expressed in h/Mpc.
        """
        if sum(value is not None for value in (pk2d_func, model, pk2d)) != 1:
            raise ValueError("Supply exactly one of model, pk2d, or pk2d_func.")

        if pk_gi is not None and pk2d is None:
            raise ValueError("A precomputed pk_gi requires pk2d.")

        self.taper = taper
        self.taper_kwargs = dict(taper_kwargs or {})
        self.pk_gi = pk_gi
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
                surface density units.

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
                surface density units. Defaults to the cosmology's h.
            pk2d_kwargs: Additional parameters for the 3D profile model.
            k: Comoving wavenumbers in :math:`h_{\rm ref}/\mathrm{Mpc}`
                defining the projection grid.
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
        profile = Projection(pk2d=pk2d, k=k, taper=self.taper, taper_kwargs=self.taper_kwargs)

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
            lens_dndz: Tuple ``(z, n_z)`` describing the lens bin redshift
                distribution.
            cosmo: CCL cosmology object.
            h_ref: Reference Hubble parameter defining the radius and
                surface density units. Defaults to the cosmology's h.
            pk2d_kwargs: Additional parameters for the 3D profile model.
            profile: Optional precomputed Delta Sigma projection.
            z_min: Optional exact lower integration boundary within the
                supplied redshift grid.
            z_max: Optional exact upper integration boundary within the
                supplied redshift grid.
            k: Comoving wavenumbers in :math:`h_{\rm ref}/\mathrm{Mpc}`
                defining the projection grid.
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
            profile = Projection(pk2d=pk2d, k=k, taper=self.taper, taper_kwargs=self.taper_kwargs)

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
        reference_cosmo: ccl.Cosmology | None = None,
        quadrature_order: int = 32,
        assume_perfect_redshifts: bool = False,
        magnification_kwargs: Mapping[str, Any] | None = None,
        spectra: Mapping[str, ccl.Pk2D] | None = None,
        **parameters: Any,
    ) -> NDArray[np.float64]:
        r"""Calculate the stacked tomographic excess surface density.

        The theoretical observable includes gravitational lensing and,
        when enabled, intrinsic alignments and lens magnification:

        .. math::

            \Delta\Sigma_{ij}(R) =
            \frac{
                \int \mathrm{d}z_l\, n_{l,i}(z_l) G_{\rm ref}(z_l)
                \left[
                    M_{G,j}(z_l)\Delta\Sigma_{\rm gm}(R_{\rm true},z_l)
                    + M_{I,j}(z_l)\mathcal{I}_j(R_{\rm true},z_l)
                    + \mathcal{M}_{ij}(R_{\rm true},z_l)
                \right]
            }{
                \int \mathrm{d}z_l\, n_{l,i}(z_l) G_{\rm ref}(z_l)
                M_{2,j}(z_l)
            }.

        Here :math:`M_{G,j}` is the mixed inverse critical surface density
        moment, :math:`M_{2,j}` is the second estimated inverse critical
        surface density moment, and :math:`M_{I,j}` is the intrinsic
        alignment kernel. The term :math:`\mathcal{M}_{ij}` describes
        the source-weighted magnification contribution, including both
        gravitational shear and intrinsic alignments.

        The dimensionless galaxy-intrinsic alignment profile is

        .. math::

            \mathcal{I}(R_{\rm true},z_l) =
            \frac{H(z_l)}{c h_{\rm ref}}
            w_{gI}(R_{\rm true},z_l),

        where :math:`w_{gI}` is the projected galaxy-intrinsic correlation
        in :math:`\mathrm{Mpc}/h_{\rm ref}`.

        The galaxy-intrinsic contribution vanishes for exact source
        redshifts under the Limber approximation and the adopted
        inverse-critical-surface-density weighting.

        Args:
            r: Reference projected comoving radii in Mpc/h.
            tomography: Lens and source tomography and selected bin pairs.
            cosmo: Cosmology defining the physical gravitational signal.
            pk2d_kwargs: Additional parameters for the density profile.
            k: Comoving wavenumbers in :math:`h_{\rm ref}/\mathrm{Mpc}`
                defining the projection grid.
            h_ref: Reference Hubble parameter defining the radius and
                surface density units. Defaults to the reference
                cosmology's h.
            reference_cosmo: Cosmology defining the estimated lensing
                geometry and projected radial separations. Defaults
                to ``cosmo``.
            quadrature_order: Order of the photometric-redshift quadrature.
            assume_perfect_redshifts: Whether to use true source redshifts
                for lensing weights while preserving the selected source
                population. Defaults to False.
            magnification_kwargs: Numerical settings for the magnification
                projection, including the angular multipole grid, CCL kernel
                sampling, and Limber integration method. Defaults to the
                settings of ``magnification_shear``.
            spectra: Precomputed power spectra for the configured physical
                model at the supplied cosmology and reference units.
                The galaxy-intrinsic spectrum must have unit intrinsic
                alignment amplitude. Defaults to constructing the spectra
                from the configured model.
            **parameters: Physical model parameter overrides.

        Returns:
            Stacked excess surface density in
            :math:`h M_\odot/\mathrm{pc}^2`, ordered according to the
            selected lens-source bin pairs.

        Raises:
            ValueError: If the radii, tomography, lensing geometry,
                model parameters, or pair weights are invalid.
            FloatingPointError: If the gravitational profiles or
                tomographic observable contain non-finite values.
        """
        r_arr = validate_positive_1d_array(r, "r")

        reference_cosmo = cosmo if reference_cosmo is None else reference_cosmo

        h_ref = resolve_h(reference_cosmo, h_ref)

        if pk2d_kwargs is not None:
            if parameters.keys() & pk2d_kwargs.keys():
                raise ValueError("Duplicate model parameter overrides.")

            parameters = {**pk2d_kwargs, **parameters}

        lens_result = tomography["lens_result"]
        source_result = tomography["source_result"]

        bin_pairs = [
            (int(lens_bin), int(source_bin)) for lens_bin, source_bin in tomography["bin_pairs"]
        ]

        if not bin_pairs:
            raise ValueError("No lens-source bin pairs were supplied.")

        lens_z = np.asarray(lens_result.z, dtype=float)

        lens_bins = sorted({i for i, _ in bin_pairs})
        source_bins = sorted({j for _, j in bin_pairs})

        lens_distributions = {}

        for lens_bin in lens_bins:
            _, nz_lens = validate_redshift_distribution(
                lens_z,
                lens_result.bins[lens_bin],
                name="lens_dndz",
            )

            lens_distributions[lens_bin] = nz_lens

        active = np.any(
            np.stack(list(lens_distributions.values())) > 0.0,
            axis=0,
        )

        if not np.any(active):
            raise ValueError("The selected lens populations are empty.")

        if np.any(active & (lens_z == 0.0)):
            raise ValueError(
                "Fixed-comoving-annulus weighting requires positive "
                "redshifts wherever the lens population is nonzero."
            )

        positive = lens_z > 0.0

        geometry = np.zeros_like(lens_z)
        radial_scale = np.ones_like(lens_z)

        geometry[positive], radial_scale[positive] = lens_pair_geometry(
            cosmo,
            lens_z[positive],
            reference_cosmo=reference_cosmo,
        )

        if spectra is not None and self.model is None:
            raise ValueError("Precomputed spectra require a configured Model.")

        if spectra is not None and "pk_deltasigma" not in spectra:
            raise ValueError("Precomputed spectra must contain pk_deltasigma.")

        alignment_by_source = {}
        magnification_by_lens = {}
        source_alignment = {}

        if self.model is not None:
            parameters = self.model.resolve_parameters(
                tomography,
                **parameters,
            )

            ia = self.model.intrinsic_alignments
            mag = self.model.magnification

            if mag is not None:
                slope = parameters.get(
                    "alpha_lens",
                    mag.get("alpha_lens", 1.0),
                )

                for lens_bin in lens_bins:
                    magnification_by_lens[lens_bin] = evaluate_tomographic_parameter(
                        lens_z,
                        slope,
                        bin_index=lens_bin,
                        bin_indices=list(lens_result.bin_indices),
                        name="alpha_lens",
                    )

            if ia is not None:
                amplitude = parameters.get("A_IA", ia.get("A_IA", 0.0))

                for source_bin in source_bins:
                    alignment_by_source[source_bin] = evaluate_tomographic_parameter(
                        lens_z,
                        amplitude,
                        bin_index=source_bin,
                        bin_indices=list(source_result.bin_indices),
                        name="A_IA",
                    )

            if ia is not None and mag is not None:
                source_z = np.asarray(source_result.z, dtype=float)

                for source_bin in source_bins:
                    source_alignment[source_bin] = evaluate_tomographic_parameter(
                        source_z,
                        amplitude,
                        bin_index=source_bin,
                        bin_indices=list(source_result.bin_indices),
                        name="A_IA",
                    )

            if spectra is None:
                spectra = self.model.power_spectra(
                    cosmo,
                    h_ref=h_ref,
                    unit_ia=ia is not None,
                    **parameters,
                )
            pk2d = spectra["pk_deltasigma"]
            pk_gi = spectra.get("pk_gi")

            if alignment_by_source and not any(
                np.any(values != 0.0) for values in alignment_by_source.values()
            ):
                pk_gi = None
        else:
            pk2d = self._power_spectrum(
                cosmo,
                h_ref=h_ref,
                **parameters,
            )
            pk_gi = self.pk_gi

        profile = Projection(pk2d=pk2d, k=k, taper=self.taper, taper_kwargs=self.taper_kwargs)

        profiles = np.zeros(
            (lens_z.size, r_arr.size),
            dtype=float,
        )

        for index in np.flatnonzero(active):
            profiles[index] = self._delta_sigma_from_profile(
                profile=profile,
                r=r_arr * radial_scale[index],
                a=float(redshift_to_scale_factor(lens_z[index])),
                cosmo=cosmo,
                h_ref=h_ref,
            )

        moments_by_source = {}

        for source_bin in source_bins:
            moments_by_source[source_bin] = tomographic_source_moments(
                cosmo,
                lens_z,
                source_result,
                source_bin,
                reference_cosmo=reference_cosmo,
                h_ref=h_ref,
                quadrature_order=quadrature_order,
                assume_perfect_redshifts=assume_perfect_redshifts,
            )

        intrinsic = None

        if pk_gi is not None:
            intrinsic = np.zeros_like(profiles)

            intrinsic_active = active & np.any(
                np.stack(
                    [
                        (moments["intrinsic_kernel"] > 0.0)
                        & (alignment_by_source.get(source_bin, 1.0) != 0.0)
                        for source_bin, moments in moments_by_source.items()
                    ]
                ),
                axis=0,
            )

            if np.any(intrinsic_active):
                ia_profile = Projection(
                    pk2d=pk_gi, k=k, taper=self.taper, taper_kwargs=self.taper_kwargs
                )

                a_ia = redshift_to_scale_factor(lens_z[intrinsic_active])

                expansion = (
                    100.0
                    * cosmo["h"]
                    * ccl.h_over_h0(cosmo, a_ia)
                    / (ccl.physical_constants.CLIGHT / 1000.0)
                    / h_ref
                )

                for index, a, factor in zip(
                    np.flatnonzero(intrinsic_active),
                    a_ia,
                    expansion,
                    strict=True,
                ):
                    intrinsic[index] = factor * ia_profile.projected_galaxy_intrinsic(
                        cosmo=cosmo,
                        r=r_arr * radial_scale[index],
                        a=float(a),
                        h_ref=h_ref,
                    )

        intrinsic_by_source = {}

        if intrinsic is not None:
            for source_bin in source_bins:
                if source_bin in alignment_by_source:
                    intrinsic_by_source[source_bin] = (
                        alignment_by_source[source_bin][:, None] * intrinsic
                    )
                else:
                    intrinsic_by_source[source_bin] = intrinsic

        magnification_by_pair = {}

        if magnification_by_lens:
            source_z = np.asarray(source_result.z, dtype=float)
            mag_kwargs = dict(magnification_kwargs or {})

            ia = self.model.intrinsic_alignments
            C1rhocrit = (
                0.0134 if ia is None else parameters.get("C1rhocrit", ia.get("C1rhocrit", 0.0134))
            )

            for source_bin in source_bins:
                moments = moments_by_source[source_bin]

                relevant_lenses = [lens_bin for lens_bin, j in bin_pairs if j == source_bin]

                mag_active = np.any(
                    np.stack(
                        [
                            (lens_distributions[lens_bin] > 0.0)
                            & (magnification_by_lens[lens_bin] != 1.0)
                            for lens_bin in relevant_lenses
                        ]
                    ),
                    axis=0,
                ) & (moments["mean_inverse"] > 0.0)

                unit_magnification = np.zeros_like(profiles)

                source_amplitude = (
                    (source_z, source_alignment[source_bin])
                    if source_bin in source_alignment
                    else 0.0
                )

                for index in np.flatnonzero(mag_active):
                    zl = lens_z[index]

                    width = min(1.0e-4, zl / 16.0)

                    plane_z = np.linspace(
                        zl - 8.0 * width,
                        zl + 8.0 * width,
                        512,
                    )

                    plane_nz = np.exp(-0.5 * ((plane_z - zl) / width) ** 2)

                    theta = np.rad2deg(r_arr * np.sqrt(geometry[index]) / h_ref)

                    shear = magnification_shear(
                        cosmo,
                        theta=theta,
                        z_lens=plane_z,
                        nz_lens=plane_nz,
                        z_source=source_z,
                        nz_source=moments["weighted_source"][index],
                        alpha_lens=2.0,
                        A_IA=source_amplitude,
                        C1rhocrit=C1rhocrit,
                        **mag_kwargs,
                    )

                    unit_magnification[index] = moments["mean_inverse"][index] * shear

                for lens_bin in relevant_lenses:
                    magnification_by_pair[lens_bin, source_bin] = (
                        magnification_by_lens[lens_bin] - 1.0
                    )[:, None] * unit_magnification

        blocks = [
            pair_weighted_delta_sigma(
                lens_z,
                lens_distributions[lens_bin],
                profiles,
                geometry,
                moments_by_source[source_bin],
                intrinsic=intrinsic_by_source.get(source_bin),
                magnification=magnification_by_pair.get((lens_bin, source_bin)),
            )
            for lens_bin, source_bin in bin_pairs
        ]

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
    dark matter contribution.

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
