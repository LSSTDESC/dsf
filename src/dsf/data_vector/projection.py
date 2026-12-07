r"""Radial projections of CCL power spectra for galaxy-galaxy lensing.

The gravitational excess surface density is calculated as

.. math::

    \Delta\Sigma(R,a) =
    \bar{\rho}_{m,0}
    \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
    P_{gm}(k,a)J_2(kR),

where :math:`\bar{\rho}_{m,0}` is the present-day mean matter
density and :math:`P_{gm}` is the galaxy-matter power spectrum.

The input CCL ``Pk2D`` supplies the density-weighted spectrum
:math:`\bar{\rho}_{m,0}P_{gm}` in native CCL units.

Numerical projections use a finite wavenumber grid and the
SciPy FFTLog implementation through DSF's Hankel interface.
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
    r"""Project galaxy-matter and galaxy-intrinsic power spectra.

    Both projections use a cylindrical Hankel transform of order two.

    Excess surface density requires a density-weighted spectrum in
    solar masses. Galaxy-intrinsic correlations require an unweighted
    cross-spectrum in cubic megaparsecs.

    Input spectra use native CCL units. Projected radii and
    wavenumbers use :math:`\mathrm{Mpc}/h_{\rm ref}` and
    :math:`h_{\rm ref}/\mathrm{Mpc}`, respectively.
    """

    def __init__(
        self,
        *,
        pk2d: ccl.Pk2D,
        k: NDArray[np.float64] | None = None,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        r"""Initialize the radial projection.

        Args:
            pk2d: Input CCL power spectrum in native CCL units.
            k: Positive, logarithmically spaced comoving wavenumbers
                in :math:`h_{\rm ref}/\mathrm{Mpc}`.
                If None, use 10000 points spanning
                :math:`10^{-6}` to :math:`10^6`.
            taper: Whether to taper the spectrum before projection.
            taper_kwargs: Spectrum taper settings, with wavenumber
                limits in :math:`h_{\rm ref}/\mathrm{Mpc}`.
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
        r"""Project a density-weighted galaxy-matter power spectrum.

        The input spectrum is evaluated at physical CCL wavenumbers
        and projected using reference comoving coordinates.

        Args:
            cosmo: CCL cosmology.
            r: Projected comoving radii in :math:`\mathrm{Mpc}/h_{\rm ref}`.
            a: Scale factor.
            h_ref: Reference dimensionless Hubble parameter. If None,
                use the cosmology's dimensionless Hubble parameter.

        Returns:
            Comoving excess surface density in
            :math:`h_{\rm ref} M_\odot/\mathrm{pc}^2`.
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
        r"""Project the galaxy-intrinsic cross-spectrum.

        The projected correlation is

        .. math::

            w_{gI}(R,a) =
            \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
            P_{gI}(k,a)J_2(kR).

        The input spectrum must use native CCL units without matter
        density normalization.

        Args:
            cosmo: CCL cosmology.
            r: Projected comoving radii in :math:`\mathrm{Mpc}/h_{\rm ref}`.
            a: Scale factor.
            h_ref: Reference dimensionless Hubble parameter. If None,
                use the cosmology's dimensionless Hubble parameter.

        Returns:
            Projected galaxy-intrinsic correlation in
            :math:`\mathrm{Mpc}/h_{\rm ref}`.

        Raises:
            ValueError: If the inputs or power spectrum are invalid.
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
