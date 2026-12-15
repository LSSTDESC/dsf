"""Matrix Hankel transforms based on Bessel function zeros.

Constructs order-dependent Fourier and radial grids for projected
correlations and covariance matrices.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.special import jv

from dsf.hankel._matrix_base import _MatrixHankelBase
from dsf.hankel.hankel_utils import RadialWeightMethod, bessel_zeros
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    is_non_negative_integer,
    is_positive_integer,
    validate_strictly_increasing,
)


class HankelMatrixZeros(_MatrixHankelBase):
    r"""Project Fourier-space spectra into radial statistics.

    Uses Fourier and radial grids constructed from Bessel function zeros.
    Supports projected correlations and covariance projections, including
    analytical annular averaging for Bessel orders zero and two.

    The input r and k ranges must have reciprocal units such that
    :math:`r \\times k` is dimensionless.

    Args:
        r_min: Minimum radial scale to cover.
        r_max: Maximum radial scale to cover.
        k_min: Minimum wavenumber to cover.
        k_max: Maximum wavenumber to cover.
        orders: Bessel orders to precompute.
        n_zeros: Initial number of Bessel roots used for each grid.
        n_zeros_step: Number of extra Bessel roots added if the requested range
            is not covered.
        prune_r: Optional radial grid pruning factor. Use ``0`` to
            keep the full grid.
        prune_log_space: Whether pruning should keep approximately logarithmic
            radial spacing.
        verbose: Whether to print grid construction diagnostics.
        max_iterations: Maximum number of grid construction attempts per order.
        radial_weight_method: Radial bin weights: ``voronoi`` (default),
            ``gradient``, or ``polynomial``.
    """

    _covariance_grid_defaults = {
        "n_zeros": 28000,
        "n_zeros_step": 1000,
        "max_iterations": 1000,
    }

    def __init__(
        self,
        r_min: float = 0.1,
        r_max: float = 100.0,
        k_min: float = 1.0e-4,
        k_max: float = 10.0,
        orders: Iterable[float | int] = (0, 2),
        n_zeros: int = 1000,
        n_zeros_step: int = 1000,
        prune_r: int = 0,
        prune_log_space: bool = True,
        verbose: bool = False,
        max_iterations: int = 100,
        radial_weight_method: RadialWeightMethod = "voronoi",
    ) -> None:
        """Initialize the Bessel zero transform and precompute its grids."""
        self.n_zeros = n_zeros
        self.n_zeros_step = n_zeros_step
        self.prune_r = prune_r
        self.prune_log_space = bool(prune_log_space)
        self.verbose = bool(verbose)
        self.max_iterations = max_iterations
        super().__init__(
            r_min=r_min,
            r_max=r_max,
            k_min=k_min,
            k_max=k_max,
            orders=orders,
            radial_weight_method=radial_weight_method,
        )

    def _init_cache(self) -> None:
        """Initialize storage for precomputed Hankel grids."""
        super()._init_cache()
        self.j_next_at_zeros: dict[float | int, FloatArray] = {}
        self.inverse_j_next_squared: dict[float | int, FloatArray] = {}
        self.zeros: dict[float | int, FloatArray] = {}
        self.normalization: dict[float | int, float] = {}

    def _validate_init_inputs(self) -> None:
        """Validate the radial and Fourier ranges used by the transform."""
        self._validate_grid_ranges()
        if not is_positive_integer(self.n_zeros):
            raise ValueError("n_zeros must be a positive integer.")
        if not is_positive_integer(self.n_zeros_step):
            raise ValueError("n_zeros_step must be a positive integer.")
        if not is_positive_integer(self.max_iterations):
            raise ValueError("max_iterations must be a positive integer.")
        if not is_non_negative_integer(self.prune_r):
            raise ValueError("prune_r must be a non-negative integer.")

        self._validate_orders()

    def _log(self, message: str) -> None:
        """Print grid diagnostics when verbose mode is enabled."""
        if self.verbose:
            print(message)

    def _build_grid(self, order: float | int) -> None:
        """Build order-dependent grids and Bessel quadrature weights.

        Args:
            order: Bessel order used by the projected statistic.
        """
        n_zeros = self.n_zeros
        k_max = self.k_max

        # Iteratively increase the number of Bessel zeros and k_max until the
        # r-k grid covers the requested r and k range. At each step, check
        # the following:
        #   1) If r_min is not covered, increase k_max to push r to smaller scales,
        #      since k and r are related as inverses.
        #   2) If r_max is not covered, increase n_zeros. Since r=z/k_max, going to
        #      higher zeros increases the maximum r.
        #   3) If k_min is not covered, increase n_zeros. Since k=z*k_max/z_max,
        #      increasing the maximum zero decreases the minimum k.
        for _ in range(self.max_iterations):
            zeros = bessel_zeros(order, n_zeros)
            k = zeros / zeros[-1] * k_max
            r = zeros / k_max

            if np.min(r) > self.r_min:
                k_max = zeros[0] / self.r_min
                self._log(f"order={order}: changed k_max to {k_max:g}")
                continue

            if np.max(r) < self.r_max:
                n_zeros += self.n_zeros_step
                self._log(f"order={order}: increasing n_zeros to {n_zeros} to cover r_max")
                continue

            if np.min(k) > self.k_min:
                n_zeros += self.n_zeros_step
                self._log(f"order={order}: increasing n_zeros to {n_zeros} to cover k_min")
                continue

            break
        else:
            raise RuntimeError(
                f"Failed to build Hankel grid for order={order} within "
                f"{self.max_iterations} iterations."
            )

        r_selected = self._select_radial_range(r)
        r_selected = self._prune_radial_grid(r_selected)
        r_selected = np.unique(r_selected)

        # Convention: int k dk / (2 pi) P(k) J_n(k r) with weights 1 / J_{n+1}(zero)^2
        j_next = np.asarray(jv(order + 1, zeros), dtype=float)
        norm = (2.0 * k_max**2 / zeros[-1] ** 2) / (2.0 * np.pi)

        self._set_grid(order, k, r_selected)
        self.j_next_at_zeros[order] = j_next
        self.inverse_j_next_squared[order] = 1.0 / j_next**2
        self.zeros[order] = zeros
        self.normalization[order] = float(norm)

        self._log(
            f"order={order}: built grid with nr={r_selected.size}, "
            f"nk={k.size}, r=[{r_selected[0]:g}, {r_selected[-1]:g}], "
            f"k=[{k[0]:g}, {k[-1]:g}]"
        )

    def _select_radial_range(self, r: FloatArray) -> FloatArray:
        """Select radial grid values spanning the requested radial range.

        Args:
            r: Candidate radial grid.

        Returns:
            Radial grid covering ``r_min`` through ``r_max``.
        """
        lower = r[r <= self.r_min]
        upper = r[r >= self.r_max]

        if lower.size == 0 or upper.size == 0:
            raise RuntimeError("Radial grid does not cover requested range.")

        r_min_effective = lower[-1]
        r_max_effective = upper[0]
        mask = (r >= r_min_effective) & (r <= r_max_effective)

        return r[mask]

    def _prune_radial_grid(self, r: FloatArray) -> FloatArray:
        """Reduce the radial grid while retaining both endpoints.

        Args:
            r: Radial grid before pruning.

        Returns:
            Original or pruned radial grid.
        """
        if self.prune_r == 0:
            return r

        prune_r = self.prune_r
        if prune_r < 0:
            raise ValueError("prune_r must be a non-negative integer.")

        n = r.size
        if n <= 2:
            return r

        if self.prune_log_space:
            n_keep = max(2, n // prune_r)
            indices = np.asarray(
                np.logspace(0.0, np.log10(n - 1), n_keep),
                dtype=int,
            )
            indices = np.unique(np.append([0], indices))
        else:
            indices = np.arange(0, n, step=prune_r, dtype=int)

        indices = np.unique(np.append(indices, [n - 1]))

        validate_strictly_increasing(indices, "indices", min_size=2)
        if np.min(indices) != 0 or np.max(indices) != n - 1:
            raise ValueError("Pruned array must include the first and last values.")

        return r[indices]

    def _project_spectra_to_radial(
        self,
        spectra: list[FloatArray],
        order: float | int,
        chunk_size: int | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Project one or two spectra using Bessel zero quadrature.

        Args:
            spectra: Spectra evaluated on the internal wavenumber grid.
            order: Bessel order to use.
            chunk_size: Number of wavenumbers processed per chunk for
                covariance projection. If None, use direct multiplication.

        Returns:
            Radial grid and projected radial statistic, of shape (n_r,) for
            one spectrum, or (n_r, n_r) for two spectra.

        Raises:
            ValueError: If the spectra have incompatible shapes, their number
                is not one or two, or the chunk size is invalid.
        """
        product = self._multiply_spectra(spectra, order)

        weighted = product * self.inverse_j_next_squared[order]
        j_matrix = self._get_pointwise_kernel(order)
        norm = self.normalization[order]
        ndim = len(spectra)

        if ndim == 1:
            transformed = np.dot(j_matrix, weighted) * norm
        elif ndim == 2:
            if chunk_size is None:
                transformed = np.dot(j_matrix, (j_matrix * weighted).T) * norm
            else:
                if not is_positive_integer(chunk_size):
                    raise ValueError("chunk_size must be a positive integer.")

                n_r, n_k = j_matrix.shape
                transformed = np.zeros((n_r, n_r), dtype=float)

                for start in range(0, n_k, chunk_size):
                    stop = min(start + chunk_size, n_k)

                    j_chunk = j_matrix[:, start:stop]
                    w_chunk = weighted[start:stop]

                    transformed += np.dot(
                        j_chunk * w_chunk,
                        j_chunk.T,
                    )

                transformed *= norm
        else:
            raise ValueError(f"Only 1 or 2 spectra are supported. Got {ndim}.")

        return self.r[order], np.asarray(transformed, dtype=float)

    def _covariance_fourier_weights(
        self,
        order: float | int,
    ) -> FloatArray:
        """Return Fourier quadrature weights for covariance projection."""
        return self.normalization[order] * self.inverse_j_next_squared[order]
