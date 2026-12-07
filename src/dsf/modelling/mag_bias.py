"""Lens magnification contributions to galaxy–galaxy lensing."""

from __future__ import annotations

import numpy as np
import pyccl as ccl

from dsf.hankel.transform import HankelTransform
from dsf.utils.interpolators import evaluate_redshift_dependent
from dsf.utils.types import FloatArray, RedshiftDependent
from dsf.utils.validators import (
    validate_finite_scalar,
    validate_nonnegative_1d_array,
    validate_positive_1d_array,
    validate_positive_strictly_increasing_1d_array,
    validate_strictly_increasing,
)

__all__ = ["magnification_shear"]


def magnification_shear(
    cosmo: ccl.Cosmology,
    *,
    theta: FloatArray,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    alpha_lens: RedshiftDependent,
    A_IA: RedshiftDependent = 0.0,
    C1rhocrit: float = 0.0134,
    ell: FloatArray | None = None,
    n_samples: int = 256,
    limber_integration_method: str = "qag_quad",
    pk_mm: ccl.Pk2D | None = None,
) -> FloatArray:
    r"""Compute tangential shear induced by lens magnification.

    The prediction includes the correlation of lens magnification
    with gravitational shear and, optionally, intrinsic alignments
    of the source population.

    The observed lens density contrast contains the magnification term

    .. math::

        \delta_{\rm mag}(z) =
        2[\alpha_{\rm lens}(z)-1]\kappa(z).

    Intrinsic alignments follow the nonlinear alignment model.

    Args:
        cosmo: CCL cosmology.
        theta: Positive angular separations in degrees, with shape
            ``(n_theta,)``.
        z_lens: True lens redshift grid.
        nz_lens: Lens redshift distribution evaluated at ``z_lens``.
        z_source: True source redshift grid.
        nz_source: Source redshift distribution evaluated at ``z_source``.
            Both redshift distributions are normalized internally by CCL.
        alpha_lens: Dimensionless magnification slope, either a scalar
            or a tuple ``(z, alpha)``.
        A_IA: Dimensionless intrinsic alignment amplitude, either a scalar
            or a tuple ``(z, amplitude)``. Defaults to zero.
        C1rhocrit: Dimensionless NLA normalization. Defaults to 0.0134.
        ell: Positive, strictly increasing angular multipoles.
            Defaults to 1000 logarithmically spaced values from 2 to
            :math:`10^6`.
        n_samples: Number of radial samples for CCL lensing kernels.
            Defaults to 256.
        limber_integration_method: Limber integration method passed to CCL.
            Defaults to ``"qag_quad"``.
        pk_mm: Nonlinear matter power spectrum in :math:`\mathrm{Mpc}^3`.
            Defaults to the nonlinear matter spectrum of ``cosmo``.

    Returns:
        Dimensionless tangential shear with shape ``(n_theta,)``.

    Raises:
        ValueError: If redshift distributions, physical parameters,
            angular separations, or numerical settings are invalid.
    """
    theta_arr = validate_positive_1d_array(theta, "theta")

    zl = validate_nonnegative_1d_array(z_lens, "z_lens", min_size=2)
    zs = validate_nonnegative_1d_array(z_source, "z_source", min_size=2)

    zl = validate_strictly_increasing(zl, "z_lens")
    zs = validate_strictly_increasing(zs, "z_source")

    nl = validate_nonnegative_1d_array(nz_lens, "nz_lens")
    ns = validate_nonnegative_1d_array(nz_source, "nz_source")

    if nl.shape != zl.shape or ns.shape != zs.shape:
        raise ValueError("Redshift distributions must match their redshift grids.")

    if not np.any(nl > 0.0) or not np.any(ns > 0.0):
        raise ValueError("Redshift distributions must have positive support.")

    alpha = evaluate_redshift_dependent(zl, alpha_lens, name="alpha_lens")
    alignment = evaluate_redshift_dependent(zs, A_IA, name="A_IA")

    validate_finite_scalar(C1rhocrit, "C1rhocrit")

    if ell is None:
        ell = np.geomspace(2.0, 1.0e6, 1000)

    ell_arr = validate_positive_strictly_increasing_1d_array(ell, "ell")

    if not isinstance(n_samples, (int, np.integer)) or n_samples < 2:
        raise ValueError("n_samples must be an integer of at least two.")

    if np.all(alpha == 1.0):
        return np.zeros_like(theta_arr)

    lens = ccl.NumberCountsTracer(
        cosmo,
        dndz=(zl, nl),
        bias=None,
        mag_bias=(zl, alpha / 2.5),
        has_rsd=False,
        n_samples=n_samples,
    )

    ia_bias = None

    if np.any(alignment != 0.0) and C1rhocrit != 0.0:
        growth = np.asarray(
            cosmo.growth_factor(1.0 / (1.0 + zs)),
            dtype=float,
        )

        if np.any(~np.isfinite(growth)) or np.any(growth <= 0.0):
            raise ValueError("Growth factors must be finite and positive.")

        ia_amplitude = -alignment * C1rhocrit * cosmo["Omega_m"] / growth

        ia_bias = (zs, ia_amplitude)

    source = ccl.WeakLensingTracer(
        cosmo,
        dndz=(zs, ns),
        has_shear=True,
        ia_bias=ia_bias,
        use_A_ia=False,
        n_samples=n_samples,
    )

    cl = ccl.angular_cl(
        cosmo,
        lens,
        source,
        ell_arr,
        p_of_k_a=pk_mm,
        limber_integration_method=limber_integration_method,
    )

    hankel = HankelTransform(backend="fftlog")
    _, shear = hankel.projected_correlation_interpolated(
        theta=np.deg2rad(theta_arr),
        radial_input=ell_arr,
        spectrum=cl,
        order=2,
        grid_spacing="linear",
        taper=False,
    )

    if shear.shape != theta_arr.shape or np.any(~np.isfinite(shear)):
        raise ValueError("Invalid magnification shear prediction.")

    return shear
