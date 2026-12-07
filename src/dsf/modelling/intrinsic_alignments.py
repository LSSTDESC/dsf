"""Intrinsic alignment power spectrum models."""

from __future__ import annotations

import numpy as np
import pyccl as ccl

from dsf.utils.interpolators import evaluate_redshift_dependent
from dsf.utils.types import FloatArray, FloatLike, RedshiftDependent
from dsf.utils.validators import validate_finite_scalar, validate_pk2d_grids

__all__ = ["pk2d_nla"]


def pk2d_nla(
    cosmo: ccl.Cosmology,
    *,
    k_array: FloatArray,
    a_array: FloatArray,
    A_IA: RedshiftDependent,
    C1rhocrit: float = 0.0134,
    b_g: FloatLike = 1.0,
) -> dict[str, ccl.Pk2D]:
    r"""Compute the galaxy-intrinsic spectrum using nonlinear alignment.

    .. math::

        P_{gI}(k,a) =
        -b_g(a) A_{\rm IA}(a) C_1\rho_{\rm crit}
        \frac{\Omega_m}{D(a)} P_{\rm mm}^{\rm NL}(k,a),

    where :math:`D(a)` is the linear growth factor normalized at
    the present epoch. The galaxy bias is scale-independent.
    The negative sign follows the intrinsic shear E-mode convention.

    Args:
        cosmo: Cosmology.
        k_array: Comoving wavenumbers in inverse Mpc.
        a_array: Scale factor grid.
        A_IA: Dimensionless alignment amplitude or redshift table
            ``(z, amplitude)``. Tabulated values are linearly
            interpolated with constant continuation outside the grid.
        C1rhocrit: Dimensionless NLA normalization.
        b_g: Linear galaxy bias, constant or evaluated on ``a_array``.

    Returns:
        Spectrum under the key ``pk_gi``, in cubic Mpc.

    Raises:
        ValueError: If the grids, alignment parameters, galaxy bias,
            growth factor, or matter spectrum are invalid.
    """
    k_arr, a_arr = validate_pk2d_grids(k_array, a_array)

    alignment = evaluate_redshift_dependent(
        1.0 / a_arr - 1.0,
        A_IA,
        name="A_IA",
    )

    validate_finite_scalar(C1rhocrit, "C1rhocrit")
    bias = np.asarray(b_g, dtype=float)

    if bias.ndim == 0:
        bias = np.full(a_arr.shape, float(bias))
    elif bias.shape != a_arr.shape:
        raise ValueError("b_g must be a scalar or have the shape of a_array.")

    if not np.all(np.isfinite(bias)):
        raise ValueError("b_g must contain only finite values.")

    growth = np.asarray(cosmo.growth_factor(a_arr), dtype=float)

    if np.any(~np.isfinite(growth)) or np.any(growth <= 0.0):
        raise ValueError("growth_factor(a_array) must be finite and positive.")

    pk_mm = np.asarray(
        cosmo.get_nonlin_power()(k_arr, a_arr, cosmo=cosmo),
        dtype=float,
    )

    if pk_mm.shape != (a_arr.size, k_arr.size):
        raise ValueError("Nonlinear matter power must have shape (len(a_array), len(k_array)).")

    if np.any(~np.isfinite(pk_mm)):
        raise ValueError("nonlinear matter power must contain only finite values.")

    amplitude = alignment * float(C1rhocrit) * float(cosmo["Omega_m"]) / growth

    pk_gi = -(bias * amplitude)[:, None] * pk_mm

    pk2d = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=np.log(k_arr),
        pk_arr=pk_gi,
        is_logp=False,
    )

    return {"pk_gi": pk2d}
