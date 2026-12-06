"""Power-spectrum ingredients for Delta Sigma covariance calculations.

This module computes lens-redshift-averaged power spectra used by Delta Sigma
covariance blocks. Power spectra are evaluated with CCL and averaged over
tomographic lens-bin redshift distributions.
"""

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
    """Return a power spectrum averaged over a lens redshift distribution.

    Args:
        cosmo: CCL cosmology object.
        pk: CCL 2D power spectrum object in native CCL units.
        k: Wavenumber grid in ``h / Mpc``.
        z_lens: Lens redshift grid.
        nz_lens: Lens redshift distribution evaluated on ``z_lens``.
        h_ref: Reference Hubble parameter defining the wavenumber and
            power-spectrum units. Defaults to the Hubble parameter
            of ``cosmo``.

    Returns:
        Lens-redshift-averaged power spectrum in ``(Mpc / h)^3``.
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
