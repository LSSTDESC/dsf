"""Cosmological survey volumes and galaxy number densities."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from scipy.integrate import quad

from dsf.utils.converters import deg2_to_arcmin2, resolve_h
from dsf.utils.validators import (
    validate_positive_scalar,
    validate_redshift_edges,
)

__all__ = [
    "lens_number_density_3d_from_angular_density",
    "survey_volume_from_edges",
]


def survey_volume_from_edges(
    cosmo: ccl.Cosmology,
    *,
    z_min: float,
    z_max: float,
    area_deg2: float,
    h_ref: float | None = None,
) -> float:
    r"""Compute the comoving volume of a survey redshift shell.

    Integrates the CCL comoving volume element over the shell
    and multiplies by the survey solid angle.

    Args:
        cosmo: Cosmology.
        z_min: Lower redshift edge.
        z_max: Upper redshift edge.
        area_deg2: Survey area in square degrees.
        h_ref: Reference Hubble parameter. If None, use the
            cosmology's h.

    Returns:
        Comoving volume in
        :math:`(\mathrm{Mpc}/h_{\mathrm{ref}})^3`.

    Raises:
        ValueError: If the redshift edges, area, or reference
            Hubble parameter are invalid.
    """
    z_min = float(np.asarray(z_min, dtype=float).squeeze())
    z_max = float(np.asarray(z_max, dtype=float).squeeze())

    validate_positive_scalar(area_deg2, name="area_deg2")
    validate_redshift_edges(z_min, z_max)

    a_min = 1.0 / (1.0 + z_max)
    a_max = 1.0 / (1.0 + z_min)
    area_sr = area_deg2 * (np.pi / 180.0) ** 2

    volume, _ = quad(
        cosmo.comoving_volume_element,
        a_min,
        a_max,
        epsrel=1e-8,
    )

    return float(area_sr * volume * resolve_h(cosmo, h_ref) ** 3)


def lens_number_density_3d_from_angular_density(
    cosmo: ccl.Cosmology,
    *,
    n_lens_arcmin2: float,
    z_min: float,
    z_max: float,
    area_deg2: float,
    h_ref: float | None = None,
) -> float:
    r"""Compute the mean comoving lens number density in a redshift shell.

    Args:
        cosmo: Cosmology.
        n_lens_arcmin2: Lens number density per square arcminute.
        z_min: Lower redshift edge.
        z_max: Upper redshift edge.
        area_deg2: Survey area in square degrees.
        h_ref: Reference Hubble parameter. If None, use the
            cosmology's h.

    Returns:
        Total lens count divided by the comoving shell volume,
        in :math:`(h_{\mathrm{ref}}/\mathrm{Mpc})^3`.

    Raises:
        ValueError: If the density or survey geometry is invalid.
    """
    validate_positive_scalar(n_lens_arcmin2, "n_lens_arcmin2")

    volume = survey_volume_from_edges(
        cosmo,
        h_ref=h_ref,
        z_min=z_min,
        z_max=z_max,
        area_deg2=area_deg2,
    )

    area_arcmin2 = deg2_to_arcmin2(area_deg2)
    n_lens_total = n_lens_arcmin2 * area_arcmin2

    return n_lens_total / volume
