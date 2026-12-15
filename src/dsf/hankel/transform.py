r"""Public interface for Hankel transforms.

The available backends are:

- ``fftlog``: Projected and spherical correlations using SciPy FFTLog.
- ``matrix_zeros``: Projected correlations and covariance matrices
  using quadrature based on Bessel function zeros.
- ``matrix_direct``: Projected correlations and covariance matrices
  using direct quadrature on logarithmic grids.
- ``levin``: Projected and spherical correlations and projected covariance
  matrices using adaptive Levin integration.

The projected transform follows the convention

.. math::

    X_\nu(r) =
    \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
    P(k)J_\nu(kr).

For spherical correlations of order zero, the transform is

.. math::

    \xi(r) =
    \int_0^\infty \frac{k^2\,\mathrm{d}k}{2\pi^2}
    P(k)j_0(kr).

The matrix covariance projection follows

.. math::

    K_\nu(r,r') =
    \int_0^\infty \frac{k\,\mathrm{d}k}{2\pi}
    P_1(k)P_2(k)J_\nu(kr)J_\nu(kr').

The numerical transforms use finite Fourier grids. Their accuracy
depends on the spectrum, grid coverage, and sampling resolution.

Fourier and radial coordinates must have reciprocal units.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from dsf.hankel.base import HankelBase
from dsf.hankel.fftlog import HankelFFTLog
from dsf.hankel.levin import HankelLevin
from dsf.hankel.matrix_direct import (
    HankelMatrixDirect,
)
from dsf.hankel.matrix_zeros import (
    HankelMatrixZeros,
)
from dsf.utils.interpolators import interpolate_linear, interpolate_loglog
from dsf.utils.types import ArrayLike, FloatArray, SpectrumInput

HankelBackend = Literal["fftlog", "matrix_zeros", "matrix_direct", "levin"]
_BACKENDS = {
    "fftlog": HankelFFTLog,
    "matrix_zeros": HankelMatrixZeros,
    "matrix_direct": HankelMatrixDirect,
    "levin": HankelLevin,
}


def _get_backend_class(backend: HankelBackend) -> type[HankelBase]:
    """Resolve a registered backend or report the available names."""
    try:
        return _BACKENDS[backend]
    except KeyError as e:
        valid = "', '".join(_BACKENDS)
        raise ValueError(f"Unsupported backend '{backend}'. Use one of: '{valid}'.") from e


class HankelTransform:
    """Perform Hankel transforms using a selected numerical backend.

    FFTLog and Levin support projected and spherical correlations.
    Levin also supports covariance projections and radial averaging.
    The matrix backends support projected correlations, covariance
    projections, and radial averaging.
    """

    def __init__(self, backend: HankelBackend = "fftlog", **kwargs: Any) -> None:
        """Initialize the selected Hankel transform backend.

        Args:
            backend: Numerical transform backend.
            **kwargs: Backend constructor options.

        Raises:
            ValueError: If the backend is unsupported.
        """
        self.backend_name = backend
        self.backend = _get_backend_class(backend)(**kwargs)

    @classmethod
    def for_covariance(
        cls,
        *,
        k: FloatArray,
        orders: tuple[float | int, ...],
        backend: HankelBackend = "matrix_zeros",
        **kwargs: Any,
    ) -> HankelTransform:
        """Construct a transform using the backend's covariance defaults.

        Args:
            k: Fourier sampling grid for the covariance spectra.
            orders: Bessel orders required by the covariance projections.
            backend: Numerical transform backend.
            **kwargs: Backend constructor options overriding its defaults.
        """
        options = _get_backend_class(backend)._covariance_options(k, orders, kwargs)
        return cls(backend=backend, **options)

    def prepare_covariance_grid(
        self, k: FloatArray, *, orders: tuple[float | int, ...]
    ) -> FloatArray:
        """Return the Fourier sampling grid required by the configured backend."""
        return self.backend.prepare_covariance_grid(k, orders=orders)

    def projected_correlation(
        self,
        radial_input: ArrayLike | None = None,
        spectrum: SpectrumInput | None = None,
        order: float | int = 0,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a projected radial statistic from one spectrum.

        Args:
            radial_input: Fourier-space grid for tabulated spectra.
            spectrum: Spectrum values or callable spectrum.
            order: Bessel order to use.
            **kwargs: Backend options and arguments passed to callable spectra.

        Returns:
            Radial grid, in inverse units of ``radial_input``, and the projected
            radial statistic.
        """
        return self.backend.projected_correlation(
            radial_input=radial_input,
            spectrum=spectrum,
            order=order,
            **kwargs,
        )

    def spherical_correlation(
        self,
        k_pk: ArrayLike | None = None,
        pk: SpectrumInput | None = None,
        order: float | int = 0,
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute a spherical correlation.

        Args:
            k_pk: Wavenumber grid for tabulated spectra.
            pk: Spectrum values or callable spectrum.
            order: Bessel order to use.
            **kwargs: Backend options and arguments passed to callable spectra.

        Returns:
            Radial grid and spherical radial statistic. The units of
            the radial grid are the inverse of the units of ``k``.
        """
        return self.backend.spherical_correlation(
            k_pk=k_pk,
            pk=pk,
            order=order,
            **kwargs,
        )

    def projected_correlation_interpolated(
        self,
        theta: FloatArray,
        radial_input: FloatArray,
        spectrum: SpectrumInput,
        order: float | int = 0,
        grid_spacing: str = "linear",
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate a projected statistic at requested radial coordinates.

        Interpolates the backend result onto the supplied coordinates.

        Args:
            theta: Requested radial coordinates in reciprocal units of radial_input.
            radial_input: Fourier-space grid for tabulated spectra.
            spectrum: Spectrum values or callable spectrum.
            order: Bessel order to use.
            grid_spacing: Use linear or log-log interpolation.
            **kwargs: Backend options and arguments passed to callable spectra.

        Returns:
            Requested radial grid and projected radial statistic.
        """
        if grid_spacing == "linear":
            interp_func = interpolate_linear
        elif grid_spacing == "log":
            interp_func = interpolate_loglog
        else:
            raise ValueError("grid_spacing must be 'linear' or 'log'.")

        theta_grid, xi_grid = self.backend.projected_correlation(
            radial_input=radial_input, spectrum=spectrum, order=order, **kwargs
        )

        xi_out = interp_func(
            theta,
            theta_grid,
            xi_grid,
            x_name="theta",
            xp_name="theta_grid",
            fp_name="xi_grid",
        )

        return theta, np.asarray(xi_out, dtype=float)

    def spherical_correlation_interpolated(
        self,
        r: FloatArray,
        k_pk: FloatArray,
        pk: SpectrumInput,
        order: float | int = 0,
        grid_spacing: str = "linear",
        **kwargs: Any,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate a spherical correlation at requested radial coordinates.

        Interpolates the backend result onto the supplied coordinates.

        Args:
            r: Requested radial coordinates in reciprocal units of k_pk.
            k_pk: Wavenumber grid for tabulated spectra.
            pk: Spectrum values or callable spectrum.
            order: Bessel order to use.
            grid_spacing: Use linear or log-log interpolation.
            **kwargs: Backend options and arguments passed to callable spectra.

        Returns:
            Radial grid and spherical radial statistic.
        """
        if grid_spacing == "linear":
            interp_func = interpolate_linear
        elif grid_spacing == "log":
            interp_func = interpolate_loglog
        else:
            raise ValueError("grid_spacing must be 'linear' or 'log'.")

        r_grid, xi_grid = self.backend.spherical_correlation(
            k_pk=k_pk,
            pk=pk,
            order=order,
            **kwargs,
        )

        xi_out = interp_func(
            r,
            r_grid,
            xi_grid,
            x_name="r",
            xp_name="r_grid",
            fp_name="xi_grid",
        )

        return r, np.asarray(xi_out, dtype=float)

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
            k_pk: Wavenumber grid for tabulated spectra.
            pk1: First spectrum values or callable spectrum.
            pk2: Second spectrum values or callable spectrum.
            order: Bessel order to use.
            **kwargs: Additional backend options, including ``r_bins``
                for analytical annular averaging with Bessel order 0 or 2
                in the zeros, direct and Levin backends, and arguments passed to callable
                spectra.

        Returns:
            Radial grid or geometric bin centers, and projected covariance
            matrix. Radial coordinates have reciprocal Fourier units.
        """
        return self.backend.projected_covariance(
            k_pk=k_pk,
            pk1=pk1,
            pk2=pk2,
            order=order,
            **kwargs,
        )

    def bin_radial_matrix(
        self,
        r: ArrayLike,
        matrix: FloatArray,
        r_bins: ArrayLike,
    ) -> tuple[FloatArray, FloatArray]:
        """Average a radial matrix or tensor into radial bins.

        Args:
            r: Radial grid associated with each axis of ``matrix``.
            matrix: Radial matrix or tensor to bin.
            r_bins: Radial bin edges.

        Returns:
            Radial bin centers and binned matrix or tensor.
        """
        return self.backend.bin_radial_matrix(r=r, matrix=matrix, r_bins=r_bins)

    def correlation_matrix(self, covariance: FloatArray) -> FloatArray:
        """Return the correlation matrix associated with a covariance matrix.

        Args:
            covariance: Covariance matrix.

        Returns:
            Dimensionless correlation matrix.
        """
        return self.backend.correlation_matrix(covariance)

    def diagonal_error(self, covariance: FloatArray) -> FloatArray:
        """Return one-sigma errors from a covariance matrix.

        Args:
            covariance: Covariance matrix.

        Returns:
            Square root of the covariance diagonal.
        """
        return self.backend.diagonal_error(covariance)
