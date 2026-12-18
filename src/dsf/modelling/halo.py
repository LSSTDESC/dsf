"""Power spectra from native CCL halo model components."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyccl as ccl

from dsf.modelling.baryons import rescale_concentration
from dsf.utils.types import FloatArray
from dsf.utils.validators import (
    validate_pk2d_grids,
    validate_scale_factor,
)


def halo_power_spectra(
    cosmo: ccl.Cosmology,
    *,
    k_array: FloatArray,
    a_array: FloatArray,
    hmc: ccl.halos.HMCalculator,
    galaxy_profile: ccl.halos.HaloProfile,
    matter_profile: ccl.halos.HaloProfile,
    galaxy_2pt: ccl.halos.Profile2pt,
    p_of_k_a: ccl.Pk2D | str | None = None,
    compute_gm: bool = True,
    compute_gg: bool = True,
) -> dict[str, ccl.Pk2D]:
    """Compute galaxy-matter and galaxy-galaxy halo model spectra.

    Args:
        cosmo: Cosmology.
        k_array: Comoving wavenumbers in inverse Mpc.
        a_array: Scale factor grid.
        hmc: Halo model calculator.
        galaxy_profile: Galaxy density profile.
        matter_profile: Matter density profile.
        galaxy_2pt: Galaxy two-point occupation model.
        p_of_k_a: Matter spectrum for the two-halo term.
            If None, use the CCL default.
        compute_gm: If True, compute the galaxy-matter spectrum.
        compute_gg: If True, compute the galaxy-galaxy spectrum.

    Returns:
        Spectra indexed by:

        - ``pk_gm``: Galaxy-matter spectrum in cubic Mpc.
        - ``pk_gg``: Galaxy-galaxy spectrum in cubic Mpc.
        - ``pk_deltasigma``: Galaxy-matter spectrum weighted by the
          present-day comoving mean matter density, in solar masses.

    Raises:
        ValueError: If the wavenumber or scale factor grids are invalid.
    """
    k_arr, a_arr = validate_pk2d_grids(k_array, a_array)

    if compute_gm:
        pk_gm = ccl.halos.halomod_Pk2D(
            cosmo,
            hmc,
            galaxy_profile,
            prof2=matter_profile,
            lk_arr=np.log(k_arr),
            a_arr=a_arr,
            p_of_k_a=p_of_k_a,
        )

        rho_m = cosmo.rho_x(1.0, "matter", is_comoving=True)
        pk_deltasigma = rho_m * pk_gm
    else:
        pk_gm = None
        pk_deltasigma = None

    if compute_gg:
        pk_gg = ccl.halos.halomod_Pk2D(
            cosmo,
            hmc,
            galaxy_profile,
            prof_2pt=galaxy_2pt,
            lk_arr=np.log(k_arr),
            a_arr=a_arr,
            p_of_k_a=p_of_k_a,
        )
    else:
        pk_gg = None

    return {
        "pk_deltasigma": pk_deltasigma,
        "pk_gm": pk_gm,
        "pk_gg": pk_gg,
    }


def build_halo_components(
    *,
    mass_def: ccl.halos.MassDef | str | None = "200c",
    mass_function: ccl.halos.MassFunc | str = "Tinker10",
    halo_bias: ccl.halos.HaloBias | str = "Tinker10",
    concentration: ccl.halos.Concentration | str = "Duffy08",
    galaxy_parameters: Mapping[str, Any] | None = None,
    f_c: float = 1.0,
    galaxy_profile_class: type[ccl.halos.HaloProfile] = ccl.halos.HaloProfileHOD,
    galaxy_2pt_class: type[ccl.halos.Profile2pt] = ccl.halos.Profile2ptHOD,
    galaxy_2pt_parameters: Mapping[str, Any] | None = None,
) -> dict[str, ccl.halos.HMCalculator | ccl.halos.HaloProfile | ccl.halos.Profile2pt]:
    """Construct compatible CCL halo model components.

    Args:
        mass_def: Halo mass definition.
        mass_function: Halo mass function.
        halo_bias: Halo bias relation.
        concentration: Concentration mass relation.
        galaxy_parameters: Galaxy profile keyword arguments.
        f_c: Positive, dimensionless concentration rescaling factor.
        galaxy_profile_class: Galaxy profile constructor.
        galaxy_2pt_class: Galaxy two-point profile constructor.
        galaxy_2pt_parameters: Two-point profile keyword arguments.

    Returns:
        Components indexed by ``hmc``, ``matter_profile``,
        ``galaxy_profile``, and ``galaxy_2pt``.

    Notes:
        Matter and galaxy profiles share the same rescaled
        concentration mass relation.
    """
    mass_def, mass_function, halo_bias, concentration = ccl.halos.MassDef.from_specs(
        mass_def=mass_def,
        mass_function=mass_function,
        halo_bias=halo_bias,
        concentration=concentration,
    )

    concentration = rescale_concentration(concentration, f_c)

    return {
        "hmc": ccl.halos.HMCalculator(
            mass_def=mass_def,
            mass_function=mass_function,
            halo_bias=halo_bias,
        ),
        "matter_profile": ccl.halos.HaloProfileNFW(
            mass_def=mass_def,
            concentration=concentration,
            fourier_analytic=True,
        ),
        "galaxy_profile": galaxy_profile_class(
            mass_def=mass_def,
            concentration=concentration,
            **dict(galaxy_parameters or {}),
        ),
        "galaxy_2pt": galaxy_2pt_class(
            **dict(galaxy_2pt_parameters or {}),
        ),
    }


def halo_galaxy_bias(
    cosmo: ccl.Cosmology,
    *,
    a: float,
    hmc: ccl.halos.HMCalculator,
    galaxy_profile: ccl.halos.HaloProfile,
) -> float:
    r"""Compute the normalized large-scale galaxy bias.

    The large-scale limit is approximated at
    :math:`k = 10^{-5}\,\mathrm{Mpc}^{-1}`.

    Args:
        cosmo: Cosmology.
        a: Scale factor.
        hmc: Halo model calculator.
        galaxy_profile: Galaxy number density profile.

    Raises:
        ValueError: If the scale factor or galaxy normalization
            is invalid.
    """
    validate_scale_factor(a)

    normalization = galaxy_profile.get_normalization(
        cosmo,
        a,
        hmc=hmc,
    )

    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("Galaxy normalization must be finite and positive.")

    weighted_bias = hmc.I_1_1(
        cosmo,
        1.0e-5,
        a,
        galaxy_profile,
    )

    return float(weighted_bias / normalization)
