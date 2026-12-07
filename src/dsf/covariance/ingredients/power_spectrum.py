"""Lens-averaged CCL power spectra for covariance calculations."""

from __future__ import annotations

import numpy as np
import pyccl as ccl

from dsf.utils.converters import redshift_to_scale_factor, resolve_h
from dsf.utils.integrators import weighted_trapezoid_average
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    validate_positive_strictly_increasing_1d_array,
    validate_redshift_distribution,
)

__all__ = ["lens_averaged_power_spectrum"]


def lens_averaged_power_spectrum(
    cosmo: ccl.Cosmology,
    pk: ccl.Pk2D,
    k: FloatArray,
    z_lens: FloatArray,
    nz_lens: FloatArray,
    *,
    h_ref: float | None = None,
) -> FloatArray:
    """Average a CCL power spectrum over a lens redshift distribution.

    Evaluates the spectrum at each lens redshift and converts from native
    CCL units to units defined by the reference dimensionless Hubble parameter.

    Args:
        cosmo: CCL cosmology.
        pk: CCL power spectrum in native units of ``Mpc^3``.
        k: Wavenumber grid in ``h_ref / Mpc``.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution.
        h_ref: Reference dimensionless Hubble parameter.
            If omitted, use the cosmology's dimensionless Hubble parameter.

    Returns:
        Lens-averaged power spectrum in ``(Mpc / h_ref)^3``.
    """
    h = resolve_h(cosmo, h_ref)
    k_arr = validate_positive_strictly_increasing_1d_array(k, "k")
    z_arr, nz_arr = validate_redshift_distribution(
        z_lens,
        nz_lens,
        name="nz_lens",
    )

    k_physical = k_arr * h
    a_lens = redshift_to_scale_factor(z_arr)

    pk_values = np.stack([np.asarray(pk(k_physical, a, cosmo=cosmo), dtype=float) for a in a_lens])

    pk_avg = weighted_trapezoid_average(
        z_arr,
        pk_values,
        nz_arr,
        axis=0,
    )

    return np.asarray(pk_avg * h**3, dtype=float)
