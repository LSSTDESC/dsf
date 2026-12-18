"""Shared implementation for Hankel backends with precomputed matrix grids."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np
from scipy.special import jv

from dsf.hankel.base import HankelBase
from dsf.hankel.hankel_utils import (
    _ANNULAR_BESSEL_ORDERS,
    RadialWeightMethod,
    _validate_radial_weight_method,
    bin_averaged_bessel,
    radial_bin_centers,
)
from dsf.utils.interpolators import interpolate_linear, interpolate_loglog
from dsf.utils.types import ArrayLike, FloatArray, SpectrumInput
from dsf.utils.validators import (
    as_1d_float_array,
    validate_interpolation_within_bounds,
    validate_positive_scalar,
    validate_power_spectrum_inputs,
)


class _MatrixHankelBase(HankelBase):
    """Shared methods to project spectra using matrix operations."""

    _supports_covariance_postprocessing = True
    _covariance_grid_defaults: ClassVar[Mapping[str, Any]] = {}

    def __init__(
        self,
        *,
        r_min: float,
        r_max: float,
        k_min: float,
        k_max: float,
        orders: Iterable[float | int],
        radial_weight_method: RadialWeightMethod,
    ) -> None:
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.orders = tuple(orders)
        _validate_radial_weight_method(radial_weight_method)
        self.radial_weight_method = radial_weight_method

        self._validate_init_inputs()
        self._init_cache()
        self._build_all_grids()

    @classmethod
    def _covariance_options(
        cls,
        k: FloatArray,
        orders: tuple[float | int, ...],
        options: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Supply the covariance grid bounds and precompute its Bessel orders."""
        return {
            **cls._covariance_grid_defaults,
            "r_min": 0.6,
            "r_max": 110.0,
            "k_min": float(k[0]),
            "k_max": float(k[-1]),
            **options,
            "orders": orders,
        }

    def prepare_covariance_grid(
        self, k: FloatArray, *, orders: tuple[float | int, ...]
    ) -> FloatArray:
        """Extend the sampling range to cover the precomputed matrix grids."""
        for order in orders:
            self._check_order(order)

        k_min = min(grid[0] for grid in self.k.values())
        k_max = max(grid[-1] for grid in self.k.values())
        if k[0] > k_min or k[-1] < k_max:
            return np.unique(np.concatenate((k, [k_min, k_max])))
        return k

    def supports_analytical_binning(self, order: float | int) -> bool:
        """Return whether the precomputed order supports annular averaging."""
        return order in self.k and order in _ANNULAR_BESSEL_ORDERS

    def _init_cache(self) -> None:
        """Initialize storage for precomputed grids and lazily evaluated kernels."""
        self.k: dict[float | int, FloatArray] = {}
        self.r: dict[float | int, FloatArray] = {}
        self.j: dict[float | int, FloatArray] = {}
        self._annular_kernels: dict[float | int, tuple[FloatArray, FloatArray]] = {}

    def _set_grid(self, order: float | int, k: FloatArray, r: FloatArray) -> None:
        """Store rebuilt grids and invalidate their kernels."""
        self.j.pop(order, None)
        self._annular_kernels.pop(order, None)
        self.k[order] = k
        self.r[order] = r

    def _build_all_grids(self) -> None:
        """Build Hankel grids for all requested Bessel orders."""
        for order in self.orders:
            self._build_grid(order)

    def _validate_grid_ranges(self) -> None:
        """Validate the radial and Fourier ranges used by the transform."""
        validate_positive_scalar(self.r_min, "r_min")
        validate_positive_scalar(self.r_max, "r_max")
        validate_positive_scalar(self.k_min, "k_min")
        validate_positive_scalar(self.k_max, "k_max")

        if self.r_max <= self.r_min:
            raise ValueError("r_max must be larger than r_min.")
        if self.k_max <= self.k_min:
            raise ValueError("k_max must be larger than k_min.")

    def _validate_orders(self) -> None:
        """Validate the requested Bessel orders."""
        if len(self.orders) == 0:
            raise ValueError("orders must contain at least one Bessel order.")

        for order in self.orders:
            if not np.isfinite(order):
                raise ValueError("orders must contain only finite values.")
            if order < 0:
                raise ValueError("orders must contain non-negative Bessel orders.")

    def _validate_init_inputs(self) -> None:
        """Validate the inputs to the initializer."""
        raise NotImplementedError

    def _build_grid(self, order: float | int) -> None:
        """Build the Hankel grid for a single Bessel order."""
        raise NotImplementedError

    def _project_spectra_to_radial(
        self,
        spectra: list[FloatArray],
        order: float | int,
    ) -> tuple[FloatArray, FloatArray]:
        """Project evaluated spectra into a radial statistic."""
        raise NotImplementedError

    def _covariance_fourier_weights(self, order: float | int) -> FloatArray:
        """Generate Fourier-space weights for the covariance projection."""
        raise NotImplementedError

    def available_orders(self) -> tuple[float | int, ...]:
        """Return the Bessel orders available for projection."""
        return tuple(self.orders)

    def _check_order(self, order: float | int) -> None:
        """Validate that a requested Bessel order is available."""
        if order not in self.k:
            raise ValueError(
                f"Order {order} was not precomputed. "
                f"Available orders are {self.available_orders()}."
            )

    def _evaluate_tabulated_spectrum(
        self,
        radial_input: ArrayLike,
        spectrum: ArrayLike,
        order: float | int,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        grid_spacing: str = "linear",
    ) -> FloatArray:
        """Evaluate a tabulated spectrum on the internal Hankel grid.
        The input spectrum must cover the full internal Fourier grid.
        Tapering (if requested) is applied before interpolation.

        Args:
            radial_input: Input radial grid (k or ell).
            spectrum: Spectrum values evaluated on ``radial_input``.
            order: Bessel order whose grid should be used.
            taper: Whether to taper tabulated spectra before interpolation.
            taper_kwargs: Optional settings for the spectrum taper.
            grid_spacing: Use linear or log-log interpolation.

        Returns:
            Spectrum evaluated on the internal Hankel wavenumber grid.
        """
        if grid_spacing == "linear":
            interp_func = interpolate_linear
        elif grid_spacing == "log":
            interp_func = interpolate_loglog
        else:
            raise ValueError("grid_spacing must be 'linear' or 'log'.")

        radial_arr = as_1d_float_array(radial_input, "radial_input")
        spectrum_arr = as_1d_float_array(spectrum, "spectrum")

        validate_power_spectrum_inputs(
            radial_arr,
            spectrum_arr,
            k_name="radial_input",
            pk_name="spectrum",
        )

        validate_interpolation_within_bounds(self.k[order], radial_arr, "matrix k grid")

        if taper:
            spectrum_arr = self.taper_spectrum(radial_arr, spectrum_arr, **(taper_kwargs or {}))

        return interp_func(
            self.k[order],
            radial_arr,
            spectrum_arr,
            x_name="matrix k grid",
            xp_name="radial_input",
            fp_name="spectrum",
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
        """Evaluate a spectrum on the internal Hankel grid.

        Args:
            spectrum: Tabulated spectrum values or callable spectrum.
            order: Bessel order whose grid should be used.
            radial_input: Radial grid for tabulated spectra (k or ell).
            taper: Whether to taper tabulated spectra before interpolation.
            taper_kwargs: Optional settings for the spectrum taper.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Spectrum evaluated on the internal Hankel wavenumber grid.
        """
        self._check_order(order)
        target_k = self.k[order]

        if callable(spectrum):
            values = np.asarray(spectrum(target_k, **kwargs), dtype=float)
        elif radial_input is None:
            raise ValueError("radial_input must be supplied for tabulated spectra.")
        else:
            values = self._evaluate_tabulated_spectrum(
                radial_input=radial_input,
                spectrum=spectrum,
                order=order,
                taper=taper,
                taper_kwargs=taper_kwargs,
            )

        if values.shape != target_k.shape:
            raise ValueError(
                "Evaluated spectrum must match the internal k-grid shape. "
                f"Got {values.shape}, expected {target_k.shape}."
            )
        return as_1d_float_array(values, "Evaluated spectrum")

    def _get_pointwise_kernel(
        self,
        order: float | int,
    ) -> FloatArray:
        """Get the pointwise Bessel matrix."""
        self._check_order(order)

        if order not in self.j:
            self.j[order] = np.asarray(
                jv(order, np.outer(self.r[order], self.k[order])),
                dtype=float,
            )

        return self.j[order]

    def _multiply_spectra(
        self,
        spectra: list[FloatArray],
        order: float | int,
    ) -> FloatArray:
        """Multiply spectra evaluated on the precomputed Fourier grid."""
        self._check_order(order)

        product = np.ones_like(self.k[order])
        for spectrum in spectra:
            if spectrum.shape != self.k[order].shape:
                raise ValueError("Each spectrum must be evaluated on the internal k grid.")
            product *= spectrum

        return product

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
            radial_input: Radial input grid for tabulated spectra.
            spectrum: Spectrum values or callable spectrum.
            order: Cylindrical Bessel order; use two for tangential shear.
            taper: Whether to taper tabulated spectra before interpolation.
            taper_kwargs: Optional settings for the spectrum taper.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid, in inverse units of ``radial_input``, and the projected
            radial statistic.
        """
        if spectrum is None:
            raise ValueError("spectrum must be supplied.")

        spectrum_eval = self._evaluate_spectrum(
            spectrum,
            order=order,
            radial_input=radial_input,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

        return self._project_spectra_to_radial([spectrum_eval], order)

    def _get_annular_kernel(
        self,
        order: float | int,
        r_bins: FloatArray,
    ) -> FloatArray:
        """Get the analytical annular Bessel kernel."""
        cached = self._annular_kernels.get(order)

        if cached is not None:
            cached_bins, kernels = cached

            if np.array_equal(cached_bins, r_bins):
                return kernels

        kernels = bin_averaged_bessel(
            self.k[order],
            r_bins,
            order=order,
        )

        self._annular_kernels[order] = (r_bins.copy(), kernels)

        return kernels

    def _project_spectra_to_bins(
        self,
        pk1: FloatArray,
        pk2: FloatArray,
        order: float | int,
        r_bins: ArrayLike,
    ) -> tuple[FloatArray, FloatArray]:
        """Analytically project two evaluated spectra into radial annuli.

        Args:
            pk1: First spectrum evaluated on the internal k grid.
            pk2: Second spectrum evaluated on the internal k grid.
            order: Bessel order.
            r_bins: Radial bin edges.

        Returns:
            Geometric radial bin centers and annulus-averaged covariance.
        """
        self._check_order(order)

        r_bins = as_1d_float_array(r_bins, "r_bins")
        centers = radial_bin_centers(r_bins)

        validate_interpolation_within_bounds(r_bins, self.r[order], "r_bins")

        kernels = self._get_annular_kernel(order, r_bins)

        weighted = pk1 * pk2 * self._covariance_fourier_weights(order)

        covariance = (kernels * weighted) @ kernels.T

        return centers, covariance

    def projected_covariance(
        self,
        k_pk: ArrayLike | None = None,
        pk1: SpectrumInput | None = None,
        pk2: SpectrumInput | None = None,
        order: float | int = 0,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        r_bins: ArrayLike | None = None,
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
            r_bins: Optional radial bin edges for direct analytical
                annular averaging with Bessel order 0 or 2.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Radial grid or geometric bin centers, and projected covariance
            matrix. Radial coordinates have reciprocal Fourier units.
        """
        pk1_eval, pk2_eval = self._evaluate_covariance_spectra(
            pk1,
            pk2,
            order=order,
            radial_input=k_pk,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

        if r_bins is not None:
            return self._project_spectra_to_bins(pk1_eval, pk2_eval, order, r_bins)

        return self._project_spectra_to_radial([pk1_eval, pk2_eval], order)
