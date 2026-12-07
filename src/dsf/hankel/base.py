"""Shared interface for Hankel transform backends.

Defines the common interface for FFTLog, direct matrix, and Bessel
zero based transforms. Backends implement the supported projected
and spherical transforms, covariance projections, and radial averaging
operations.

Unsupported operations raise NotImplementedError.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dsf.hankel.hankel_utils import apply_taper_spectrum
from dsf.utils.types import ArrayLike, FloatArray, SpectrumInput
from dsf.utils.validators import (
    as_1d_float_array,
    validate_power_spectrum_inputs,
)


class HankelBase:
    """Shared interface for Hankel transform backends."""

    def taper_spectrum(
        self,
        k: ArrayLike,
        pk: ArrayLike,
        **kwargs: Any,
    ) -> FloatArray:
        """Return a smoothly tapered power spectrum.

        Args:
            k: Wavenumber grid.
            pk: Power spectrum values evaluated on ``k``.
            **kwargs: Keyword arguments passed to the spectrum taper.

        Returns:
            Power spectrum with smooth low-k and high-k suppression.
        """
        k_arr = as_1d_float_array(k, "k")
        pk_arr = as_1d_float_array(pk, "pk")

        validate_power_spectrum_inputs(k_arr, pk_arr)

        return apply_taper_spectrum(k_arr, pk_arr, **kwargs)

    def power_grid(
        self,
        radial_grid: ArrayLike | None = None,
        power_spectrum: SpectrumInput | None = None,
        order: float | int = 0,
        taper: bool = False,
        taper_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> FloatArray:
        """Return a power spectrum evaluated on a Hankel grid.

        Args:
            radial_grid: Radial grid for tabulated spectra (k or ell).
            power_spectrum: Power spectrum values or callable power spectrum.
            order: Bessel order used to select the backend k grid.
            taper: Whether to suppress low-k and high-k edge power.
            taper_kwargs: Optional settings for the spectrum taper.
            **kwargs: Extra arguments passed to callable spectra.

        Returns:
            Spectrum evaluated on the backend Fourier grid.
        """
        if power_spectrum is None:
            raise ValueError("power_spectrum must be supplied.")

        if radial_grid is None:
            raise ValueError("radial_grid must be supplied.")

        return self._evaluate_spectrum(
            power_spectrum,
            order=order,
            radial_input=radial_grid,
            taper=taper,
            taper_kwargs=taper_kwargs,
            **kwargs,
        )

    def _evaluate_spectrum(
        self,
        spectrum: SpectrumInput,
        *,
        order: float | int = 0,
        radial_input: ArrayLike | None = None,
        **kwargs: Any,
    ) -> FloatArray:
        """Evaluate a spectrum on the backend Fourier grid.

        Args:
            spectrum: Tabulated values or callable spectrum.
            order: Bessel order.
            radial_input: Input Fourier grid.
            **kwargs: Backend options and callable spectrum arguments.

        Returns:
            Spectrum evaluated on the backend Fourier grid.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support _evaluate_spectrum()."
        )

    def projected_correlation(
        self,
        radial_input: ArrayLike | None = None,
        spectrum: SpectrumInput | None = None,
        order: float | int = 0,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a projected radial statistic.

        Args:
            radial_input: Input Fourier grid.
            spectrum: Tabulated values or callable spectrum.
            order: Cylindrical Bessel order.
            **kwargs: Backend options and callable spectrum arguments.

        Returns:
            Radial grid and projected statistic.

        Raises:
            NotImplementedError: If the backend does not support projection.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support projected_correlation()."
        )

    def spherical_correlation(
        self,
        k_pk: ArrayLike | None = None,
        pk: SpectrumInput | None = None,
        order: float | int = 0,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a spherical radial statistic.

        Args:
            k_pk: Input wavenumber grid.
            pk: Tabulated values or callable spectrum.
            order: Spherical Bessel order.
            **kwargs: Backend options and callable spectrum arguments.

        Returns:
            Radial grid and spherical correlation.

        Raises:
            NotImplementedError: If the backend does not support this transform.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support spherical_correlation()."
        )

    def projected_covariance(
        self,
        k_pk: ArrayLike | None = None,
        pk1: SpectrumInput | None = None,
        pk2: SpectrumInput | None = None,
        order: float | int = 0,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Project two spectra into a radial covariance kernel.

        Args:
            k_pk: Input Fourier grid.
            pk1: First tabulated or callable spectrum.
            pk2: Second tabulated or callable spectrum.
            order: Cylindrical Bessel order.
            **kwargs: Backend options and callable spectrum arguments.

        Returns:
            Radial grid and projected covariance matrix.

        Raises:
            NotImplementedError: If covariance projection is unsupported.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support projected_covariance()."
        )

    def bin_radial_matrix(
        self,
        r: ArrayLike,
        matrix: FloatArray,
        r_bins: ArrayLike,
    ) -> tuple[FloatArray, FloatArray]:
        """Average a radial matrix or tensor into annular bins.

        Args:
            r: Radial grid associated with each matrix axis.
            matrix: Radial matrix or tensor.
            r_bins: Radial bin edges.

        Returns:
            Geometric bin centers and averaged matrix or tensor.

        Raises:
            NotImplementedError: If radial averaging is unsupported.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support bin_radial_matrix()."
        )

    def correlation_matrix(self, covariance: FloatArray) -> FloatArray:
        """Return the correlation matrix associated with a covariance matrix.

        Args:
            covariance: 2D square covariance matrix.

        Raises:
            NotImplementedError: If the backend does not support correlation matrices.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support correlation_matrix()."
        )

    def diagonal_error(self, covariance: FloatArray) -> FloatArray:
        """Return one-sigma errors from a covariance matrix.

        Args:
            covariance: 2D square covariance matrix.

        Raises:
            NotImplementedError: If the backend does not support diagonal errors.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support diagonal_error().")

    def _validate_orders(self) -> None:
        """Validate the requested Bessel orders."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support _validate_orders().")
