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
    r"""Compute the tangential shear contribution from lens magnification.

    The magnification contribution to the observed lens density is

    .. math::

        \delta_{\rm mag}(z) =
        2[\alpha_{\rm lens}(z)-1]\kappa(z).

    Angular spectra are calculated using CCL and projected through
    an order-two Hankel transform. Both gravitational shear and
    source intrinsic alignments are included.

    Args:
        cosmo: Cosmology.
        theta: Positive angular separations in degrees.
        z_lens: True lens redshift grid.
        nz_lens: Lens redshift distribution.
        z_source: True source redshift grid.
        nz_source: Source redshift distribution.
        alpha_lens: Dimensionless magnification slope or redshift
            table ``(z, alpha)``.
        A_IA: Dimensionless NLA amplitude or redshift table
            ``(z, amplitude)``.
        C1rhocrit: Dimensionless NLA normalization.
        ell: Positive, logarithmically spaced angular multipoles.
            If None, use the physical portion of a 2000-point
            logarithmic grid between 0.1 and :math:`10^7`,
            retaining multipoles greater than or equal to 2.
        n_samples: Number of radial samples for CCL lensing kernels.
        limber_integration_method: Limber integration method used by CCL.
        pk_mm: Nonlinear matter spectrum in cubic Mpc.
            If None, use the cosmology's nonlinear matter spectrum.

    Returns:
        Dimensionless tangential shear evaluated at ``theta``.

    Raises:
        ValueError: If the physical inputs, numerical settings,
            or shear prediction are invalid.

    Notes:
        CCL normalizes both redshift distributions internally.
        Magnification vanishes when ``alpha_lens`` is unity
        throughout the lens population.

        The FFTLog grid is extended towards lower multipoles with
        zero padding to suppress boundary ringing without adding
        power outside the physical integration domain.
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
        ell_fftlog = np.geomspace(0.1, 1.0e7, 2000)
        ell_arr = ell_fftlog[ell_fftlog >= 2.0]
    else:
        ell_arr = validate_positive_strictly_increasing_1d_array(ell, "ell")

        log_steps = np.diff(np.log(ell_arr))

        if not np.allclose(log_steps, log_steps[0], rtol=1e-6, atol=0.0):
            raise ValueError("ell must be logarithmically spaced.")

        dln = log_steps[0]
        n_pad = max(0, int(np.ceil(np.log(ell_arr[0] / 0.1) / dln)))

        padding = ell_arr[0] * np.exp(-dln * np.arange(n_pad, 0, -1))

        ell_fftlog = np.concatenate((padding, ell_arr))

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

    cl_padded = np.zeros_like(ell_fftlog)
    cl_padded[-ell_arr.size :] = cl

    hankel = HankelTransform(backend="fftlog")
    _, shear = hankel.projected_correlation_interpolated(
        theta=np.deg2rad(theta_arr),
        radial_input=ell_fftlog,
        spectrum=cl_padded,
        order=2,
        grid_spacing="linear",
        taper=False,
        use_offset=True,
    )

    if shear.shape != theta_arr.shape or np.any(~np.isfinite(shear)):
        raise ValueError("Invalid magnification shear prediction.")

    return shear
