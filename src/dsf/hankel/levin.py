"""Levin Method Hankel transforms.

Uses the Levin method implemented in pylevin to compute
Hankel transforms.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pylevin as levin
from numpy.polynomial.legendre import leggauss

from dsf.hankel.hankel_utils import radial_bin_centers

# from dsf.hankel.base import HankelBase
from dsf.hankel.matrix_zeros import HankelMatrixZeros
from dsf.utils.types import ArrayLike, FloatArray, SpectrumInput
from dsf.utils.validators import (
    as_1d_float_array,
    is_positive_integer,
)


@dataclass
class _LevinGeometry:
    """Spectrum-independent arrays for one integration configuration."""

    signature: tuple[bytes, bytes | None, int | None]
    radii: FloatArray
    evaluation_radii: FloatArray
    prefactor: FloatArray
    lower: FloatArray
    upper: FloatArray
    orders: np.ndarray
    ii: np.ndarray | None = None
    jj: np.ndarray | None = None
    r1: FloatArray | None = None
    r2: FloatArray | None = None
    radial_weights: FloatArray | None = None


class HankelLevin(HankelMatrixZeros):
    """Projected and spherical correlations using pylevin.

    Requires positive, logarithmically spaced Fourier grids.
    Spherical transforms support order zero only.
    """

    def __init__(
        self,
        logx: bool = True,
        logy: bool = False,
        n_thread: int = 1,
        n_col: int = 8,
        n_bisec_max: int = 32,
        rel_acc: float = 1e-5,
        super_accurate: bool = False,
    ) -> None:
        """Initialize the levin Hankel transform."""
        self.logx = logx
        self.logy = logy
        self.n_thread = n_thread
        self.n_col = n_col
        self.n_bisec_max = n_bisec_max
        self.rel_acc = rel_acc
        self.super_accurate = super_accurate
        self.k_arr = None
        self.r_arr = None

        # pylevin calculator cache
        self._lp_cache = {}
        # Retain only the latest geometry per transform type, order and bin mode.
        self._geometry_cache: dict[tuple[int, float | int, bool], _LevinGeometry] = {}

    def _get_geometry(
        self,
        hankel_type: int,
        order: float | int,
        radial_input: FloatArray,
        r_bins: ArrayLike | None = None,
        n_radial_nodes: int = 32,
    ) -> _LevinGeometry:
        """Reuse integration arrays while the Fourier and radial geometry agree.

        Content snapshots detect in-place input changes without retaining caller
        arrays. Solver settings and spectrum values do not affect this cache.
        """
        if order not in (0, 2):
            raise ValueError(f"Unsupported order: {order}. Must be 0 or 2.")
        edges = None
        if r_bins is not None:
            edges = as_1d_float_array(r_bins, "r_bins", min_size=2)
            if not is_positive_integer(n_radial_nodes):
                raise ValueError("n_radial_nodes must be a positive integer.")
            n_radial_nodes = int(n_radial_nodes)
        key = (hankel_type, order, edges is not None)
        signature = (
            radial_input.tobytes(),
            None if edges is None else edges.tobytes(),
            None if edges is None else n_radial_nodes,
        )
        cached = self._geometry_cache.get(key)
        if cached is not None and cached.signature == signature:
            return cached

        radial_weights = None
        if edges is None:
            radii = 1.0 / radial_input[::-1]
            evaluation_radii = radii
        else:
            radii = radial_bin_centers(edges)
            nodes, weights = leggauss(n_radial_nodes)
            lower_edges, upper_edges = edges[:-1, None], edges[1:, None]
            radial_nodes = lower_edges + 0.5 * (upper_edges - lower_edges) * (nodes + 1.0)
            # Normalized annular measure: 2 r dr / (r_hi² - r_lo²).
            radial_weights = radial_nodes / (lower_edges + upper_edges) * weights
            evaluation_radii = radial_nodes.ravel()

        ii = jj = r1 = r2 = None
        size = evaluation_radii.size
        if hankel_type == 3:
            ii, jj = np.triu_indices(size)
            r1, r2 = evaluation_radii[ii], evaluation_radii[jj]
            size = ii.size
        prefactor = (
            radial_input**2 / (2.0 * np.pi**2) if hankel_type == 0 else radial_input / (2.0 * np.pi)
        )
        geometry = _LevinGeometry(
            signature=signature,
            radii=radii,
            evaluation_radii=evaluation_radii,
            prefactor=prefactor,
            lower=np.full(size, radial_input[0]),
            upper=np.full(size, radial_input[-1]),
            orders=np.full(size, order, dtype=np.int64),
            ii=ii,
            jj=jj,
            r1=r1,
            r2=r2,
            radial_weights=radial_weights,
        )
        self._geometry_cache[key] = geometry
        return geometry

    def update_levin_settings(
        self,
        logx: bool | None = None,
        logy: bool | None = None,
        n_thread: int | None = None,
        n_col: int | None = None,
        n_bisec_max: int | None = None,
        rel_acc: float | None = None,
        super_accurate: bool | None = None,
    ) -> None:
        """Update the levin settings for the Hankel transform."""

        if logx is not None:
            self.logx = logx
        if logy is not None:
            self.logy = logy
        if n_thread is not None:
            self.n_thread = n_thread
        if n_col is not None:
            self.n_col = n_col
        if n_bisec_max is not None:
            self.n_bisec_max = n_bisec_max
        if rel_acc is not None:
            self.rel_acc = rel_acc
        if super_accurate is not None:
            self.super_accurate = super_accurate

        if n_thread is not None:
            # If this is updated, we need to reset the pylevin calculators.
            self._lp_cache.clear()

        for _, calculator in self._lp_cache.values():
            calculator.set_levin(
                n_col_in=self.n_col,
                maximum_number_bisections_in=self.n_bisec_max,
                relative_accuracy_in=self.rel_acc,
                super_accurate=self.super_accurate,
            )

    def _evaluate_spectrum(
        self,
        spectrum: SpectrumInput,
        order: float | int = 0,
        radial_input: ArrayLike | None = None,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> FloatArray:
        """Evaluate a spectrum on a supplied wavenumber grid.

        Args:
            spectrum: Tabulated spectrum values or callable spectrum.
            order: Bessel order retained for backend interface compatibility.
            radial_input: Radial grid for tabulated spectra (k or ell).
            taper: Whether to suppress low-k and high-k edge power.
            taper_kwargs: Optional settings for the spectrum taper.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Spectrum evaluated on the supplied wavenumber grid.
        """
        if radial_input is None:
            raise ValueError("radial_input must be supplied.")

        if callable(spectrum):
            values = np.asarray(spectrum(radial_input, **kwargs), dtype=float)
        else:
            values = as_1d_float_array(spectrum, "spectrum", min_size=2)

        if taper:
            taper_kwargs = {} if taper_kwargs is None else taper_kwargs
            values = self.taper_spectrum(
                radial_input,
                values,
                **taper_kwargs,
            )

        if np.any(~np.isfinite(values)):
            raise ValueError("Evaluated spectrum must contain only finite values.")

        return values

    def _get_levin_object(
        self,
        hankel_type: float | int,
        order: float | int,
        radial_input: FloatArray,
        integrand: FloatArray,
        *,
        geometry: _LevinGeometry,
    ) -> levin.pylevin:
        """Get the pylevin projected object for the given type and radial input.

        Args:
            hankel_type: Type of Hankel transform (see pylevin API for details).
            order: Bessel order.
            radial_input: Positive Fourier grid.
            integrand: The integrand for the Hankel transform.
            geometry: Cached integration geometry, including binning if used.

        Returns:
            A pylevin object initialized for the given type and radial input.
        """
        integrand_pylevin = integrand[:, None]  # pylevin expects a 2D array

        if hankel_type not in [0, 1, 2, 3]:
            raise ValueError(f"Unsupported hankel_type: {hankel_type}. Must be 0, 1, 2, or 3.")

        if order not in [0, 2]:
            raise ValueError(f"Unsupported order: {order}. Must be 0 or 2.")

        # Point radii are derived from the Fourier grid. Annular radii also
        # depend on the bin edges and the number of quadrature nodes per bin.
        key = (hankel_type, order, geometry.radial_weights is not None)
        cached_geometry, levin_cache = self._lp_cache.get(key, (None, None))

        if cached_geometry != geometry.signature:
            levin_cache = levin.pylevin(
                hankel_type,
                radial_input,
                integrand_pylevin,
                self.logx,
                self.logy,
                self.n_thread,
            )
            levin_cache.set_levin(
                n_col_in=self.n_col,
                maximum_number_bisections_in=self.n_bisec_max,
                relative_accuracy_in=self.rel_acc,
                super_accurate=self.super_accurate,
            )
        else:
            levin_cache.update_integrand(radial_input, integrand_pylevin, self.logx, self.logy)

        self._lp_cache[key] = (geometry.signature, levin_cache)

        return levin_cache

    def projected_correlation(
        self,
        radial_input: ArrayLike | None = None,
        spectrum: SpectrumInput | None = None,
        order: float | int = 2,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        use_offset: bool = False,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a projected radial statistic from one spectrum.

        Args:
            radial_input: Positive Fourier grid.
            spectrum: Spectrum values or callable spectrum.
            order: Cylindrical Bessel order; use two for tangential shear.
            taper: Whether to suppress low-k and high-k edge power.
            taper_kwargs: Optional settings for the spectrum taper.
            use_offset: Use the low-ringing FFTLog offset calculated by SciPy.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid, in inverse units of ``radial_input``, and the projected
            radial statistic.
        """
        if radial_input is None:
            raise ValueError("radial_input must be supplied.")
        if spectrum is None:
            raise ValueError("spectrum must be supplied.")

        radial_input_arr = as_1d_float_array(radial_input, "radial_input", min_size=2)
        geometry = self._get_geometry(1, order, radial_input_arr)

        spectrum_eval = self._evaluate_spectrum(
            spectrum,
            order=order,
            radial_input=radial_input_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

        lp = self._get_levin_object(
            hankel_type=1,  # Type 1 for projected correlation
            order=order,
            radial_input=radial_input_arr,
            integrand=geometry.prefactor * spectrum_eval,
            geometry=geometry,
        )

        result = np.zeros((geometry.radii.size, 1), dtype=np.float64)
        lp.levin_integrate_bessel_single(
            geometry.lower,
            geometry.upper,
            geometry.radii,
            geometry.orders,
            result,
        )

        return geometry.radii.copy(), result[:, 0]

    def spherical_correlation(
        self,
        k_pk: ArrayLike | None = None,
        pk: SpectrumInput | None = None,
        order: float | int = 0,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        use_offset: bool = False,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a spherical radial statistic from one spectrum.

        Args:
            k_pk: Positive wavenumber grid.
            pk: Spectrum values or callable spectrum.
            order: Spherical Bessel order. Only zero is supported.
            taper: Whether to suppress low-k and high-k edge power.
            taper_kwargs: Optional settings for the spectrum taper.
            use_offset: Use the low-ringing FFTLog offset calculated by SciPy.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid and spherical radial statistic. The units of
            the radial grid are the inverse of the units of ``k``.
        """
        if k_pk is None:
            raise ValueError("k_pk must be supplied.")
        if pk is None:
            raise ValueError("pk must be supplied.")

        k_pk_arr = as_1d_float_array(k_pk, "k_pk", min_size=2)
        geometry = self._get_geometry(0, order, k_pk_arr)

        pk_eval = self._evaluate_spectrum(
            pk,
            order=order,
            radial_input=k_pk_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

        lp = self._get_levin_object(
            hankel_type=0,  # Type 0 for spherical correlation
            order=order,
            radial_input=k_pk_arr,
            integrand=geometry.prefactor * pk_eval,
            geometry=geometry,
        )

        result = np.zeros((geometry.radii.size, 1), dtype=np.float64)
        lp.levin_integrate_bessel_single(
            geometry.lower,
            geometry.upper,
            geometry.radii,
            geometry.orders,
            result,
        )

        return geometry.radii.copy(), result[:, 0]

    def projected_covariance(
        self,
        k_pk: ArrayLike | None = None,
        pk1: SpectrumInput | None = None,
        pk2: SpectrumInput | None = None,
        order: float | int = 0,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        r_bins: ArrayLike | None = None,
        *,
        n_radial_nodes: int = 32,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Project two spectra into a radial covariance kernel.

        Args:
            k_pk: Wavenumber grid for tabulated spectra (units of inverse distance).
            pk1: First spectrum values or callable spectrum.
            pk2: Second spectrum values or callable spectrum.
            order: Cylindrical Bessel order.
            taper: Whether to taper tabulated spectra before interpolation.
            taper_kwargs: Optional settings for the spectrum taper.
            r_bins: Optional positive, increasing radial bin edges.
                When provided, average both axes with the measure r dr.
            n_radial_nodes: Gauss-Legendre nodes per bin. Increase this
                and check convergence for wide bins or appreciable power
                at wavenumbers that oscillate rapidly across a bin.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid or geometric bin centers, and projected covariance
            matrix. Radial coordinates have reciprocal Fourier units.
        """
        if k_pk is None:
            raise ValueError("k_pk must be supplied.")
        if pk1 is None or pk2 is None:
            raise ValueError("pk1 and pk2 must both be supplied.")

        k_pk_arr = as_1d_float_array(k_pk, "k_pk", min_size=2)
        geometry = self._get_geometry(3, order, k_pk_arr, r_bins, n_radial_nodes)

        pk1_eval = self._evaluate_spectrum(
            pk1,
            order=order,
            radial_input=k_pk_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )
        pk2_eval = self._evaluate_spectrum(
            pk2,
            order=order,
            radial_input=k_pk_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

        lp = self._get_levin_object(
            hankel_type=3,  # Two cylindrical Bessel functions
            order=order,
            radial_input=k_pk_arr,
            integrand=geometry.prefactor * pk1_eval * pk2_eval,
            geometry=geometry,
        )

        result = np.empty((geometry.orders.size, 1), dtype=np.float64)
        lp.levin_integrate_bessel_double(
            geometry.lower,
            geometry.upper,
            geometry.r1,
            geometry.r2,
            geometry.orders,
            geometry.orders,
            result,
        )

        size = geometry.evaluation_radii.size
        covariance = np.empty((size, size))
        covariance[geometry.ii, geometry.jj] = result[:, 0]
        covariance[geometry.jj, geometry.ii] = result[:, 0]

        if geometry.radial_weights is not None:
            n_bins, n_nodes = geometry.radial_weights.shape
            blocks = covariance.reshape(n_bins, n_nodes, n_bins, n_nodes)
            covariance = np.einsum(
                "ia,iajb,jb->ij",
                geometry.radial_weights,
                blocks,
                geometry.radial_weights,
                optimize=True,
            )
            covariance = 0.5 * (covariance + covariance.T)

        return geometry.radii.copy(), covariance
