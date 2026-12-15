"""Levin Method Hankel transforms.

Uses the Levin method implemented in pylevin to compute
Hankel transforms.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

import numpy as np
import pylevin as levin
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad_vec
from scipy.interpolate import CubicSpline

from dsf.hankel.base import HankelBase
from dsf.hankel.hankel_utils import (
    _ANNULAR_BESSEL_ORDERS,
    RadialWeightMethod,
    _validate_radial_weight_method,
    bin_averaged_bessel,
    radial_bin_centers,
)
from dsf.utils.types import ArrayLike, FloatArray, SpectrumInput
from dsf.utils.validators import (
    as_1d_float_array,
    is_positive_integer,
    validate_positive_strictly_increasing_1d_array,
)


@dataclass
class _LevinCacheEntry:
    """Basic geometry and Levin calculator for one configuration."""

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
    calculator: levin.pylevin | None = None


@dataclass
class _AnnularLevinCacheEntry:
    """Analytical edge geometry and Levin calculator for one configuration.
    Only supports projected double integrals."""

    signature: tuple[bytes, bytes]
    edges: FloatArray
    coefficients: FloatArray
    split: float
    ii: np.ndarray
    jj: np.ndarray
    r1: FloatArray
    r2: FloatArray
    orders1: np.ndarray
    orders2: np.ndarray
    integrands: np.ndarray
    lower: FloatArray
    upper: FloatArray
    calculator: levin.pylevin | None = None


class HankelLevin(HankelBase):
    """Project Fourier-space spectra into radial statistics.

    Uses the Levin method implemented by pylevin for Hankel transforms.
    Supports projected correlations from one spectrum and covariance
    projections from two spectra.

    See the pylevin API for more information on the arguments.

    Args:
        logx: Interpolate in logarithmic k space.
        logy: Interpolate in logarithmic f(k) space.
        n_thread: Number of threads to use for parallelization.
        n_col: Number of collocation points for the Levin method.
        n_bisec_max: Maximum number of bisections for the Levin method.
        rel_acc: Relative accuracy for the Levin method.
        super_accurate: Use pylevin's super accurate mode (boost vs GSL).

        r_min: Matrix grid setting accepted for covariance builder compatibility.
        r_max: Matrix grid setting accepted for covariance builder compatibility.
        k_min: Matrix grid setting accepted for covariance builder compatibility.
        k_max: Matrix grid setting accepted for covariance builder compatibility.
        orders: Matrix grid setting accepted for covariance builder compatibility.
            Levin evaluates orders zero and two on the supplied Fourier grid.
        radial_weight_method: Radial bin weights: ``voronoi`` (default),
            ``gradient``, or ``polynomial``.
    """

    _supports_covariance_postprocessing = True

    def __init__(
        self,
        logx: bool = True,
        logy: bool = False,
        n_thread: int = 1,
        n_col: int = 8,
        n_bisec_max: int = 32,
        rel_acc: float = 1e-5,
        super_accurate: bool = False,
        r_min: float | None = None,
        r_max: float | None = None,
        k_min: float | None = None,
        k_max: float | None = None,
        radial_weight_method: RadialWeightMethod | None = None,
        orders: Iterable[float | int] | None = None,
    ) -> None:
        """Initialize the Levin Hankel transform."""
        self.logx = logx
        self.logy = logy
        self.n_thread = n_thread
        self.n_col = n_col
        self.n_bisec_max = n_bisec_max
        self.rel_acc = rel_acc
        self.super_accurate = super_accurate
        if radial_weight_method is not None:
            _validate_radial_weight_method(radial_weight_method)
            self.radial_weight_method = radial_weight_method

        # Updating an integrand and integrating it must happen under the same lock.
        self._calculator_lock = Lock()

        self._cache: dict[
            tuple[int, float | int, str], _LevinCacheEntry | _AnnularLevinCacheEntry
        ] = {}

    def supports_analytical_binning(self, order: float | int) -> bool:
        """Return whether Levin can project covariance into annuli for this order."""
        return order in _ANNULAR_BESSEL_ORDERS

    def _get_annular_cache_entry(
        self, k: FloatArray, edges: FloatArray, order: float | int
    ) -> _AnnularLevinCacheEntry:
        """Reuse or build an analytical-annulus binned cache entry.

        Args:
            k: Wavenumber grid.
            edges: Radial bin edges.
            order: Bessel order.

        Returns:
            Annular geometry object.
        """
        if order not in (0, 2):
            raise ValueError(f"Unsupported order: {order}. Must be 0 or 2.")
        signature = (k.tobytes(), edges.tobytes())
        key = (3, order, "analytical")
        cached = self._cache.get(key)
        if cached is not None and cached.signature == signature:
            return cached

        n_edges = edges.size
        incidence = np.diff(np.eye(n_edges), axis=0)
        area = (edges[1:] - edges[:-1]) * (edges[1:] + edges[:-1])
        coefficients = 2.0 * incidence * edges / area[:, None]
        radii = edges.copy()
        orders = np.ones(n_edges, dtype=np.int64)
        powers = np.ones(n_edges, dtype=np.int64)
        if order == 2:
            coefficients = np.concatenate((-coefficients, -4.0 * incidence / area[:, None]), axis=1)
            radii = np.tile(edges, 2)
            orders = np.concatenate((orders, np.zeros(n_edges, dtype=np.int64)))
            powers = np.concatenate((powers, 2 * powers))

        ii, jj = np.triu_indices(radii.size)
        # Below this bound, evaluate the complete kernel to avoid cancellations.
        split = float(np.clip(1.0 / np.min(np.diff(edges)), k[0], k[-1]))
        geometry = _AnnularLevinCacheEntry(
            signature=signature,
            edges=edges.copy(),
            coefficients=coefficients,
            split=split,
            ii=ii,
            jj=jj,
            r1=radii[ii],
            r2=radii[jj],
            orders1=orders[ii],
            orders2=orders[jj],
            integrands=powers[ii] + powers[jj] - 2,
            lower=np.full(ii.size, split),
            upper=np.full(ii.size, k[-1]),
        )
        self._cache[key] = geometry
        return geometry

    def _project_annular_covariance(
        self,
        k: FloatArray,
        pk1: FloatArray,
        pk2: FloatArray,
        edges: FloatArray,
        order: float | int,
    ) -> tuple[FloatArray, FloatArray]:
        """Integrate exact annular kernels using stable low-k quadrature and Levin."""
        geometry = self._get_annular_cache_entry(k, edges, order)
        centers = radial_bin_centers(edges)
        covariance = np.zeros((centers.size, centers.size))
        product = pk1 * pk2 / (2.0 * np.pi)

        # Low-k regime.
        if geometry.split > k[0]:
            smooth = k * product
            log_values = self.logy and np.all(smooth > 0.0)
            spline = CubicSpline(
                np.log(k) if self.logx else k,
                np.log(smooth) if log_values else smooth,
            )

            def low_k_integrand(log_k: float) -> FloatArray:
                kval = np.exp(log_k)
                value = spline(log_k if self.logx else kval)
                if log_values:
                    value = np.exp(value)
                kernels = bin_averaged_bessel(np.array([kval]), edges, order)[:, 0]
                return (kval * value) * np.outer(kernels, kernels)

            covariance, _ = quad_vec(
                low_k_integrand,
                np.log(k[0]),
                np.log(geometry.split),
                epsabs=1.0e-200,
                epsrel=self.rel_acc,
            )

        # High-k regime.
        if geometry.split < k[-1]:
            integrands = product[:, None] * k[:, None] ** (-np.arange(1, 4))
            if order == 0:
                integrands = integrands[:, :1]
            calculator = self._get_levin_object(3, k, integrands, geometry=geometry, diagonal=True)
            result = np.empty(geometry.ii.size)
            calculator.levin_integrate_bessel_double(
                geometry.lower,
                geometry.upper,
                geometry.r1,
                geometry.r2,
                geometry.orders1,
                geometry.orders2,
                result,
                geometry.integrands,
            )
            n_terms = geometry.coefficients.shape[1]
            edge_integrals = np.empty((n_terms, n_terms))
            edge_integrals[geometry.ii, geometry.jj] = result
            edge_integrals[geometry.jj, geometry.ii] = result
            covariance += geometry.coefficients @ edge_integrals @ geometry.coefficients.T

        return centers, 0.5 * (covariance + covariance.T)

    def _get_cache_entry(
        self,
        hankel_type: int,
        order: float | int,
        radial_input: FloatArray,
        r_bins: ArrayLike | None = None,
        n_radial_nodes: int = 32,
    ) -> _LevinCacheEntry:
        """Reuse or build a cache entry for a Hankel transform configuration.
        If r_bins is provided, the entry will include numerical annular averaging
        using Gauss-Legendre quadrature.

        Args:
            hankel_type: Type of Hankel transform (see pylevin API for details).
            order: Bessel order.
            radial_input: Positive Fourier grid.
            r_bins: Optional radial bin edges for annular averaging.
            n_radial_nodes: Number of quadrature nodes per bin.

        Returns:
            Radial geometry, prefactors, integration bounds and a lazily
            initialized calculator for the given configuration.
        """
        if hankel_type not in [0, 1, 2, 3]:
            raise ValueError(f"Unsupported hankel_type: {hankel_type}. Must be 0, 1, 2, or 3.")
        if order not in (0, 2):
            raise ValueError(f"Unsupported order: {order}. Must be 0 or 2.")
        edges = None
        if r_bins is not None:
            edges = as_1d_float_array(r_bins, "r_bins", min_size=2)
            if not is_positive_integer(n_radial_nodes):
                raise ValueError("n_radial_nodes must be a positive integer.")
            n_radial_nodes = int(n_radial_nodes)
        key = (hankel_type, order, "quadrature" if edges is not None else "pointwise")
        signature = (
            radial_input.tobytes(),
            None if edges is None else edges.tobytes(),
            None if edges is None else n_radial_nodes,
        )
        cached = self._cache.get(key)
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
        geometry = _LevinCacheEntry(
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
        self._cache[key] = geometry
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

        with self._calculator_lock:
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

            for entry in self._cache.values():
                if n_thread is not None:
                    # Retain geometry, but recreate calculators with the new thread count.
                    entry.calculator = None
                elif entry.calculator is not None:
                    entry.calculator.set_levin(
                        n_col_in=self.n_col,
                        maximum_number_bisections_in=self.n_bisec_max,
                        relative_accuracy_in=self.rel_acc,
                        super_accurate=self.super_accurate,
                    )

    def _get_levin_object(
        self,
        hankel_type: int,
        radial_input: FloatArray,
        integrand: FloatArray,
        geometry: _LevinCacheEntry | _AnnularLevinCacheEntry,
        diagonal: bool = False,
    ) -> levin.pylevin:
        """Initialize or update a pylevin calculator given a configuration.

        Args:
            hankel_type: Type of Hankel transform.
            radial_input: Radial grid for the transform.
            integrand: Integrand for the transform.
            geometry: Cached geometry object.
            diagonal: Whether the integrand is diagonal (for double Bessel transforms).

        Returns:
            The initialized or updated pylevin calculator.
        """
        integrand_pylevin = integrand[:, None] if integrand.ndim == 1 else integrand
        if geometry.calculator is None:
            geometry.calculator = levin.pylevin(
                hankel_type,
                radial_input,
                integrand_pylevin,
                self.logx,
                self.logy,
                self.n_thread,
                diagonal=diagonal,
            )
            geometry.calculator.set_levin(
                n_col_in=self.n_col,
                maximum_number_bisections_in=self.n_bisec_max,
                relative_accuracy_in=self.rel_acc,
                super_accurate=self.super_accurate,
            )
        else:
            geometry.calculator.update_integrand(
                radial_input, integrand_pylevin, self.logx, self.logy
            )
        return geometry.calculator

    def projected_correlation(
        self,
        radial_input: ArrayLike | None = None,
        spectrum: SpectrumInput | None = None,
        order: float | int = 2,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a projected radial statistic from one spectrum.

        Args:
            radial_input: Positive Fourier grid.
            spectrum: Spectrum values or callable spectrum.
            order: Cylindrical Bessel order; use two for tangential shear.
            taper: Whether to suppress low-k and high-k edge power.
            taper_kwargs: Optional settings for the spectrum taper.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid, in inverse units of ``radial_input``, and the projected
            radial statistic.
        """
        if radial_input is None:
            raise ValueError("radial_input must be supplied.")
        if spectrum is None:
            raise ValueError("spectrum must be supplied.")

        radial_input_arr = validate_positive_strictly_increasing_1d_array(
            radial_input, "radial_input", min_size=5
        )
        spectrum_eval = self._evaluate_spectrum(
            spectrum,
            order=order,
            radial_input=radial_input_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )
        return self._project_correlation(1, order, radial_input_arr, spectrum_eval)

    def spherical_correlation(
        self,
        k_pk: ArrayLike | None = None,
        pk: SpectrumInput | None = None,
        order: float | int = 0,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a spherical radial statistic from one spectrum.

        Args:
            k_pk: Positive wavenumber grid.
            pk: Spectrum values or callable spectrum.
            order: Spherical Bessel order, zero or two.
            taper: Whether to suppress low-k and high-k edge power.
            taper_kwargs: Optional settings for the spectrum taper.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid and spherical radial statistic. The units of
            the radial grid are the inverse of the units of ``k``.
        """
        if k_pk is None:
            raise ValueError("k_pk must be supplied.")
        if pk is None:
            raise ValueError("pk must be supplied.")

        k_pk_arr = validate_positive_strictly_increasing_1d_array(k_pk, "k_pk", min_size=5)
        pk_eval = self._evaluate_spectrum(
            pk,
            order=order,
            radial_input=k_pk_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )
        return self._project_correlation(0, order, k_pk_arr, pk_eval)

    def _project_correlation(
        self,
        hankel_type: int,
        order: float | int,
        k: FloatArray,
        spectrum: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Integrate an evaluated spectrum against a single Bessel kernel."""
        if spectrum.shape != k.shape:
            raise ValueError("The evaluated spectrum must have the same shape as its Fourier grid.")

        with self._calculator_lock:
            geometry = self._get_cache_entry(hankel_type, order, k)
            calculator = self._get_levin_object(
                hankel_type, k, geometry.prefactor * spectrum, geometry
            )
            result = np.zeros((geometry.radii.size, 1), dtype=np.float64)
            calculator.levin_integrate_bessel_single(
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
        n_radial_nodes: int = 32,
        binning_method: Literal["analytical", "quadrature"] = "analytical",
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Project two spectra into a radial covariance kernel.

        Args:
            k_pk: Wavenumber grid for tabulated spectra (units of inverse distance).
            pk1: First spectrum values or callable spectrum.
            pk2: Second spectrum values or callable spectrum.
            order: Cylindrical Bessel order.
            taper: Whether to taper the evaluated spectra before integration.
            taper_kwargs: Optional settings for the spectrum taper.
            r_bins: Positive, increasing radial bin edges.
            n_radial_nodes: Gauss-Legendre nodes per bin for ``binning_method="quadrature"``.
            binning_method: ``analytical`` uses exact annular kernels; ``quadrature``
                uses numerical radial averaging.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid or geometric bin centers, and projected covariance
            matrix. Radial coordinates have reciprocal Fourier units.
        """
        if k_pk is None:
            raise ValueError("k_pk must be supplied.")
        if pk1 is None or pk2 is None:
            raise ValueError("pk1 and pk2 must both be supplied.")

        k_pk_arr = validate_positive_strictly_increasing_1d_array(k_pk, "k_pk", min_size=5)
        if binning_method not in ("analytical", "quadrature"):
            raise ValueError("binning_method must be 'analytical' or 'quadrature'.")

        pk1_eval, pk2_eval = self._evaluate_covariance_spectra(
            pk1,
            pk2,
            order=order,
            radial_input=k_pk_arr,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

        if pk1_eval.shape != k_pk_arr.shape or pk2_eval.shape != k_pk_arr.shape:
            raise ValueError("Each spectrum must have the same shape as k_pk.")
        with self._calculator_lock:
            if r_bins is not None and binning_method == "analytical":
                edges = validate_positive_strictly_increasing_1d_array(r_bins, "r_bins")
                return self._project_annular_covariance(k_pk_arr, pk1_eval, pk2_eval, edges, order)

            geometry = self._get_cache_entry(3, order, k_pk_arr, r_bins, n_radial_nodes)

            lp = self._get_levin_object(
                hankel_type=3,  # Two cylindrical Bessel functions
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
