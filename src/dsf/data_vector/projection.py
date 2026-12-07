r"""Projected galaxy-galaxy lensing statistics from CCL power spectra.

This module provides the ``Projection`` class for calculating excess
surface density and projected galaxy-intrinsic correlations from CCL
``Pk2D`` objects.

The calculation uses a second-order projected Hankel transform,

.. math::

    \Delta\Sigma(R, a) =
    \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
    \tilde{\rho}(k, a) J_2(kR),

where the input ``Pk2D`` supplies the Fourier-space density profile.
The transform is evaluated using DSF's FFTLog implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import NDArray

from dsf.hankel.transform import HankelTransform
from dsf.utils.converters import resolve_h
from dsf.utils.validators import (
    validate_positive_1d_array,
    validate_positive_strictly_increasing_1d_array,
    validate_scale_factor,
)

__all__ = ["Projection"]


class Projection:
    r"""Calculate projected galaxy-galaxy lensing statistics.

    The class evaluates the Fourier-space profile on a logarithmic wavenumber
    grid and applies a second-order Hankel transform to obtain
    :math:`\Delta\Sigma(R, a)`.

    Excess surface density requires a density-weighted power spectrum,
    whereas galaxy-intrinsic correlations require the unweighted
    galaxy-intrinsic power spectrum.

    Projected radii are comoving and expressed in :math:`\mathrm{Mpc}/h`.
    Wavenumbers are expressed in :math:`h/\mathrm{Mpc}`.
    """

    def __init__(
        self,
        *,
        pk2d: ccl.Pk2D,
        k: NDArray[np.float64] | None = None,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        r"""Initialize the projected correlation calculator.

        Args:
            pk2d: CCL ``Pk2D`` object defining the input power spectrum.
            k: Comoving wavenumbers in :math:`h/\mathrm{Mpc}`.
                Defaults to 10000 logarithmically spaced points between
                :math:`10^{-6}` and :math:`10^6`.
            taper: Whether to taper the spectrum before projection.
                Defaults to False.
            taper_kwargs: Optional spectrum taper settings.
                Wavenumber limits are expressed in h/Mpc.
        """
        if k is not None:
            k_arr = validate_positive_strictly_increasing_1d_array(k, "k", min_size=2)
        else:
            k_arr = np.geomspace(1.0e-6, 1.0e6, 10000)

        self.taper = taper
        self.taper_kwargs = dict(taper_kwargs or {})
        self.pk2d = pk2d
        self.k = k_arr
        self.hankel = HankelTransform(backend="fftlog")

    def delta_sigma(
        self,
        cosmo: ccl.Cosmology,
        r: NDArray[np.float64],
        a: float,
        *,
        h_ref: float | None = None,
    ) -> NDArray[np.float64]:
        r"""Calculate :math:`\Delta\Sigma(R, a)` at projected radii.

        Args:
            cosmo: CCL cosmology object.
            r: Projected comoving radii in Mpc/h.
            a: Scale factor at which the profile is evaluated.
            h_ref: Reference Hubble parameter defining the units.
                Defaults to the cosmology's h.

        Returns:
            Comoving excess surface density in
            :math:`h M_\odot / \mathrm{pc}^2`.
        """
        r_arr = validate_positive_1d_array(r, "r")
        validate_scale_factor(a)

        h_ref = resolve_h(cosmo, h_ref)

        pk = np.asarray(self.pk2d(h_ref * self.k, a), dtype=float)

        _, delta_sigma = self.hankel.projected_correlation_interpolated(
            theta=r_arr,
            radial_input=self.k,
            spectrum=pk,
            order=2,
            grid_spacing="linear",
            taper=self.taper,
            taper_kwargs=self.taper_kwargs,
        )

        return delta_sigma * h_ref / 1.0e12

    def projected_galaxy_intrinsic(
        self,
        cosmo: ccl.Cosmology,
        r: NDArray[np.float64],
        a: float,
        *,
        h_ref: float | None = None,
    ) -> NDArray[np.float64]:
        r"""Calculate the second-order projected galaxy-intrinsic correlation.

        The projected correlation is defined as

        .. math::

            w_{gI}(R,a) =
            \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
            P_{gI}(k,a) J_2(kR).

        The input power spectrum must be the galaxy-intrinsic cross-spectrum
        in native CCL units, without matter density normalization.

        Args:
            cosmo: CCL cosmology.
            r: One-dimensional array of positive comoving projected radii
                in :math:`\mathrm{Mpc}/h`.
            a: Scale factor.
            h_ref: Reference Hubble parameter defining the units.
                Defaults to the cosmology's h.

        Returns:
            Projected galaxy-intrinsic correlation in
            :math:`\mathrm{Mpc}/h`, with the same shape as ``r``.

        Raises:
            ValueError: If the projected radii, scale factor, reference
                Hubble parameter, or input spectrum are invalid.
            FloatingPointError: If the projected correlation is nonfinite.
        """
        r_arr = validate_positive_1d_array(r, "r")
        validate_scale_factor(a)

        h_ref = resolve_h(cosmo, h_ref)

        pk = np.asarray(self.pk2d(h_ref * self.k, a), dtype=float)

        if pk.shape != self.k.shape or not np.all(np.isfinite(pk)):
            raise ValueError("Invalid galaxy-intrinsic power spectrum.")

        _, correlation = self.hankel.projected_correlation_interpolated(
            theta=r_arr,
            radial_input=self.k,
            spectrum=pk * h_ref**3,
            order=2,
            grid_spacing="linear",
            taper=self.taper,
            taper_kwargs=self.taper_kwargs,
        )

        if not np.all(np.isfinite(correlation)):
            raise FloatingPointError("Nonfinite projected galaxy-intrinsic correlation.")

        return correlation
