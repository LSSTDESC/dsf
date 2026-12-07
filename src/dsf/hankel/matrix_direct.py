"""Direct matrix Hankel transforms for projected radial statistics.

This module provides the ``HankelMatrixDirect`` class, which converts
Fourier-space spectra into projected radial-space quantities using precomputed
Hankel operator grids along a predefined radial grid. It is useful for computing
projected correlation functions, covariance matrices, and higher-order
radial tensors that appear in weak-lensing and Delta Sigma calculations.

This class inherits from ``HankelMatrixZeros`` in order to reuse the
public matrix API. However, the grid construction and projection methods are
overridden.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from dsf.hankel.hankel_utils import (
    RadialWeightMethod,
    _validate_radial_weight_method,
)
from dsf.hankel.matrix_zeros import (
    HankelMatrixZeros,
)
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    is_positive_integer,
    validate_nonnegative_scalar,
    validate_positive_scalar,
)


class HankelMatrixDirect(HankelMatrixZeros):
    """Project Fourier-space spectra into radial-space statistics.

    The class builds Bessel-function grids for the requested orders and uses
    them to evaluate projected radial quantities. A single input spectrum gives
    a projected correlation-like statistic, two spectra give a projected
    covariance matrix, and three spectra give a projected third-order radial
    tensor.

    The input r and k ranges must have reciprocal units such that
    :math:`r \\times k` is dimensionless.

    Args:
        r_min: Minimum radial scale to cover.
        r_max: Maximum radial scale to cover.
        k_min: Minimum wavenumber to cover.
        k_max: Maximum wavenumber to cover.
        n_r: Number of radial grid points to use for the Hankel transform.
        n_k: Number of wavenumber grid points to use for Hankel transform.
        orders: Bessel orders to precompute.
        radial_weight_method: Radial bin weights: ``voronoi`` (default),
            ``gradient``, or ``polynomial``.
    """

    def __init__(
        self,
        r_min: float = 0.1,
        r_max: float = 100.0,
        k_min: float = 1.0e-4,
        k_max: float = 10.0,
        n_r: int = 1000,
        n_k: int = 1000,
        orders: Iterable[float | int] = (0, 2),
        radial_weight_method: RadialWeightMethod = "voronoi",
    ) -> None:
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.n_r = n_r
        self.n_k = n_k

        self.orders = tuple(orders)
        _validate_radial_weight_method(radial_weight_method)
        self.radial_weight_method = radial_weight_method

        self._validate_init_inputs()
        self._init_cache()
        self._build_all_grids()

    def _init_cache(self) -> None:
        """Initialize storage for precomputed Hankel grids."""
        self.k: dict[float | int, FloatArray] = {}
        self.r: dict[float | int, FloatArray] = {}
        self.j: dict[float | int, FloatArray] = {}
        self._annular_kernels: dict[
            float | int, tuple[FloatArray, FloatArray]
        ] = {}
        self.j_t: dict[float | int, FloatArray] = {}
        self.weights: dict[float | int, FloatArray] = {}

    def _validate_init_inputs(self) -> None:
        """Validate the radial and Fourier ranges used by the transform."""
        validate_positive_scalar(self.r_min, "r_min")
        validate_positive_scalar(self.r_max, "r_max")
        validate_positive_scalar(self.k_min, "k_min")
        validate_positive_scalar(self.k_max, "k_max")

        if self.r_max <= self.r_min:
            raise ValueError("r_max must be larger than r_min.")
        if self.k_max <= self.k_min:
            raise ValueError("k_max must be larger than k_min.")
        if self.n_r < 2:
            raise ValueError("n_r must be at least 2.")
        if not is_positive_integer(self.n_r):
            raise ValueError("n_r must be a positive integer.")
        if self.n_k < 2:
            raise ValueError("n_k must be at least 2.")
        if not is_positive_integer(self.n_k):
            raise ValueError("n_k must be a positive integer.")

        self._validate_orders()

    def _build_grid(self, order: float | int) -> None:
        """Build the radial and wavenumber grid for one Bessel order.

        Args:
            order: Bessel order used by the projected statistic.
        """
        validate_nonnegative_scalar(order, "order")

        k = np.geomspace(self.k_min, self.k_max, self.n_k)
        log_k = np.log(k)
        log_intervals = np.diff(log_k)
        dlnk = np.empty_like(log_k)
        dlnk[0] = 0.5 * log_intervals[0]
        dlnk[-1] = 0.5 * log_intervals[-1]
        dlnk[1:-1] = 0.5 * (log_intervals[:-1] + log_intervals[1:])
        # Projected convention: int k dk / (2 pi) P(k) J_n(k r).
        weight = k**2 * dlnk / (2.0 * np.pi)

        r = np.geomspace(self.r_min, self.r_max, self.n_r)
        self.j.pop(order, None)
        self.j_t.pop(order, None)
        self._annular_kernels.pop(order, None)

        self.k[order] = k
        self.r[order] = r
        self.weights[order] = weight

    def _covariance_fourier_weights(
        self,
        order: float | int,
    ) -> FloatArray:
        """Return Fourier quadrature weights for covariance projection."""
        return self.weights[order]

    def _project_spectra_to_radial(
        self,
        spectra: list[FloatArray],
        order: float | int,
    ) -> tuple[FloatArray, FloatArray]:
        """Project one or more spectra into radial-space statistics.

        Args:
            spectra: Spectra evaluated on the internal wavenumber grid.
            order: Bessel order to use.

        Returns:
            Radial grid and projected radial statistic, of shape (n_r,) for
            one spectrum, or (n_r, n_r) for two spectra.

        Raises:
            ValueError: If the number of spectra is not 1 or 2.
        """
        self._check_order(order)

        product = np.ones_like(self.k[order])
        for spectrum in spectra:
            if spectrum.shape != self.k[order].shape:
                raise ValueError("Each spectrum must be evaluated on the internal k grid.")
            product *= spectrum

        weight = self.weights[order]
        j = self._get_pointwise_kernel(order)
        j_t = j.T
        self.j_t[order] = j_t

        ndim = len(spectra)

        if ndim == 1:
            transformed = j @ (weight * product)
        elif ndim == 2:
            transformed = (j * weight * product) @ j_t
        else:
            raise ValueError(f"Only 1 or 2 spectra are supported. Got {ndim}.")

        return self.r[order], np.asarray(transformed, dtype=float)
