"""Power spectra from native CCL halo-model components."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from numpy.typing import NDArray

from dsf.modelling.baryons import rescale_concentration
from dsf.utils.validators import (
    validate_pk2d_grids,
    validate_scale_factor,
)


def halo_power_spectra(
    cosmo: ccl.Cosmology,
    *,
    k_array: NDArray[np.float64],
    a_array: NDArray[np.float64],
    hmc: ccl.halos.HMCalculator,
    galaxy_profile: ccl.halos.HaloProfile,
    matter_profile: ccl.halos.HaloProfile,
    galaxy_2pt: ccl.halos.Profile2pt,
    p_of_k_a: ccl.Pk2D | str | None = None,
) -> dict[str, ccl.Pk2D]:
    """Construct galaxy-matter and galaxy-galaxy power spectra.

    Args:
        cosmo: CCL cosmology.
        k_array: Wavenumber grid in 1/Mpc.
        a_array: Scale-factor grid.
        hmc: CCL halo-model calculator.
        galaxy_profile: CCL galaxy density profile.
        matter_profile: CCL matter density profile.
        galaxy_2pt: CCL galaxy two-point profile.
        p_of_k_a: Matter power spectrum used by the two-halo term.
            If None, uses the native CCL default.

    Returns:
        Density-weighted galaxy-matter, galaxy-matter, and
        galaxy-galaxy power spectra in native CCL units.
    """
    k_arr, a_arr = validate_pk2d_grids(k_array, a_array)

    pk_gm = ccl.halos.halomod_Pk2D(
        cosmo,
        hmc,
        galaxy_profile,
        prof2=matter_profile,
        lk_arr=np.log(k_arr),
        a_arr=a_arr,
        p_of_k_a=p_of_k_a,
    )

    pk_gg = ccl.halos.halomod_Pk2D(
        cosmo,
        hmc,
        galaxy_profile,
        prof_2pt=galaxy_2pt,
        lk_arr=np.log(k_arr),
        a_arr=a_arr,
        p_of_k_a=p_of_k_a,
    )

    rho_m = cosmo.rho_x(1.0, "matter", is_comoving=True)

    return {
        "pk_deltasigma": rho_m * pk_gm,
        "pk_gm": pk_gm,
        "pk_gg": pk_gg,
    }


def build_halo_components(
    *,
    mass_def="200c",
    mass_function="Tinker10",
    halo_bias="Tinker10",
    concentration="Duffy08",
    galaxy_parameters=None,
    f_c: float = 1.0,
    galaxy_profile_class=ccl.halos.HaloProfileHOD,
    galaxy_2pt_class=ccl.halos.Profile2ptHOD,
    galaxy_2pt_parameters=None,
):
    """Construct fresh halo-model components.

    Args:
        mass_def: CCL mass definition name or object.
        mass_function: CCL mass function name or object.
        halo_bias: CCL halo bias name or object.
        concentration: CCL concentration name or object.
        galaxy_parameters: Galaxy profile parameters.
        f_c: Multiplicative concentration rescaling.
        galaxy_profile_class: Galaxy profile constructor.
        galaxy_2pt_class: Galaxy two-point profile constructor.
        galaxy_2pt_parameters: Parameters of the two-point profile.

    Returns:
        Halo-model components for power-spectrum calculations.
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
    """Calculate the effective large-scale galaxy bias.

    The large-scale limit is approximated at 1e-5 1/Mpc.

    Args:
        cosmo: CCL cosmology.
        a: Scale factor.
        hmc: CCL halo-model calculator.
        galaxy_profile: Galaxy number-density profile.

    Returns:
        Effective linear galaxy bias.

    Raises:
        ValueError: If the galaxy normalization is invalid.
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
