"""Unit conversions and cosmological parameter utilities."""

from __future__ import annotations

from collections.abc import Callable

import astropy.units as u
import numpy as np
import pyccl as ccl

from .types import FloatArray, FloatLike
from .validators import validate_positive_scalar

__all__ = [
    "arcmin2_per_steradian",
    "comoving_delta_sigma_to_proper",
    "comoving_distance_h",
    "deg2_to_arcmin2",
    "hubble_constant_per_s_per_mpc",
    "hubble_over_c_cubed",
    "redshift_to_scale_factor",
    "critical_density_h",
    "projected_critical_density_h",
    "resolve_h",
    "resolve_omega_m",
    "scale_factor_to_redshift",
    "speed_of_light_mpc_per_s",
]


def arcmin2_per_steradian() -> float:
    """Return the number of square arcminutes in one steradian."""
    return float((180.0 * 60.0 / np.pi) ** 2)


def deg2_to_arcmin2(area_deg2: float) -> float:
    """Convert square degrees to square arcminutes.

    Args:
        area_deg2: Area in square degrees.
    """
    return float(area_deg2 * 60.0**2)


def scale_factor_to_redshift(a: FloatLike) -> FloatArray:
    """Convert scale factor to redshift.

    Args:
        a: Cosmological scale factor.

    Returns:
        Redshift values preserving the input shape.
    """
    return np.asarray(1.0 / np.asarray(a, dtype=float) - 1.0, dtype=float)


def redshift_to_scale_factor(z: FloatLike) -> FloatArray:
    """Convert redshift to scale factor.

    Args:
        z: Cosmological redshift.

    Returns:
        Scale factors preserving the input shape.
    """
    return np.asarray(1.0 / (1.0 + np.asarray(z, dtype=float)), dtype=float)


def speed_of_light_mpc_per_s() -> float:
    """Return the CCL speed of light constant in Mpc/s."""
    return float((ccl.physical_constants["CLIGHT"] * u.m / u.s).to(u.Mpc / u.s).value)


def hubble_constant_per_s_per_mpc(h: float) -> u.Quantity:
    """Return the Hubble constant in km/s/Mpc.

    Args:
        h: Dimensionless Hubble parameter.
    """
    return h * 100.0 * u.km / u.s / u.Mpc


def hubble_over_c_cubed(h: float) -> float:
    """Compute :math:`(H_0/c)^3` in inverse cubic Mpc.

    Args:
        h: Dimensionless Hubble parameter.
    """
    h0 = hubble_constant_per_s_per_mpc(h)
    c_mpc_per_s = speed_of_light_mpc_per_s() * u.Mpc / u.s

    return float(((h0**3) / (c_mpc_per_s**3)).to(1 / u.Mpc**3).value)


def comoving_delta_sigma_to_proper(
    func: Callable[..., FloatArray],
) -> Callable[..., FloatArray]:
    r"""Convert a comoving Delta Sigma function to proper coordinates.

    The transformation is

    .. math::

        \Delta\Sigma_{\rm proper}(R,a)
        = a^{-2}\Delta\Sigma_{\rm comoving}(R/a,a).

    Args:
        func: Comoving Delta Sigma function accepting projected
            radius and scale factor.

    Returns:
        Wrapped function accepting proper projected radius and
        scale factor. Additional arguments are forwarded unchanged.
    """

    def wrapper(
        r: FloatArray,
        a: float,
        *args: object,
        **kwargs: object,
    ) -> FloatArray:
        """Evaluate proper Delta Sigma at the requested radius.

        Args:
            r: Proper projected radius.
            a: Scale factor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        r = np.asarray(r, dtype=float)

        comoving_result = func(r / a, a, *args, **kwargs)

        return np.asarray(comoving_result / a**2, dtype=float)

    return wrapper


def critical_density_h(cosmo: ccl.Cosmology, *, h: float | None = None) -> float:
    r"""Compute the present-day critical density in reference Hubble units.

    Args:
        cosmo: Cosmology.
        h: Reference Hubble parameter. If None, use the cosmology's h.

    Returns:
        Critical density in
        :math:`(M_\odot/h)/(\mathrm{Mpc}/h)^3`.

    Raises:
        ValueError: If the reference Hubble parameter is invalid.
    """
    h_value = resolve_h(cosmo, h)

    return float(cosmo.rho_x(1.0, "critical", is_comoving=True) / h_value**2)


def projected_critical_density_h(
    cosmo: ccl.Cosmology,
    *,
    h: float | None = None,
) -> float:
    r"""Express the critical density in Delta Sigma projection units.

    Args:
        cosmo: Cosmology.
        h: Reference Hubble parameter. If None, use the cosmology's h.

    Returns:
        Critical density in
        :math:`(h M_\odot/\mathrm{pc}^2)/(\mathrm{Mpc}/h)`.

    Raises:
        ValueError: If the reference Hubble parameter is invalid.
    """
    rho_crit = critical_density_h(cosmo, h=h)

    return float(rho_crit / 1.0e12)


def comoving_distance_h(
    cosmo: ccl.Cosmology,
    z: FloatLike,
    *,
    h_ref: float | None = None,
) -> FloatLike:
    r"""Compute the comoving radial distance using CCL.

    Args:
        cosmo: Cosmology.
        z: Redshift values.
        h_ref: Reference Hubble parameter. If None, use the
            cosmology's h.

    Returns:
        Distance in :math:`\mathrm{Mpc}/h_{\mathrm{ref}}`,
        preserving the input shape.

    Raises:
        ValueError: If the reference Hubble parameter is invalid.
    """
    z_arr = np.asarray(z, dtype=float)
    h = resolve_h(cosmo, h_ref)

    if z_arr.ndim == 0:
        a = float(redshift_to_scale_factor(float(z_arr)))
        return float(ccl.comoving_radial_distance(cosmo, a) * h)

    a = np.asarray(redshift_to_scale_factor(z_arr), dtype=float).reshape(-1)
    distance = np.asarray(ccl.comoving_radial_distance(cosmo, a), dtype=float) * h

    return distance.reshape(z_arr.shape)


def resolve_h(cosmo: ccl.Cosmology, h: float | None) -> float:
    """Resolve the reference Hubble parameter.

    Args:
        cosmo: Cosmology.
        h: Reference Hubble parameter. If None, use the cosmology's h.

    Raises:
        ValueError: If the resolved value is not finite and positive.
    """
    if h is None:
        h = float(cosmo["h"])

    validate_positive_scalar(h, "h")
    return h


def resolve_omega_m(
    cosmo: ccl.Cosmology,
    omega_m: float | None,
) -> float:
    """Resolve the present-day matter density parameter.

    Args:
        cosmo: Cosmology.
        omega_m: Explicit matter density parameter. If None, use
            the cosmology's Omega_m.

    Raises:
        ValueError: If the resolved value is not finite and positive.

    Notes:
        If Omega_m is unavailable, use the sum of Omega_c and
        Omega_b. This fallback excludes massive neutrinos.
    """
    if omega_m is not None:
        omega_m_float = float(omega_m)
        validate_positive_scalar(omega_m_float, "omega_m")
        return omega_m_float

    try:
        omega_m_float = float(cosmo["Omega_m"])
    except KeyError:
        omega_m_float = float(cosmo["Omega_c"]) + float(cosmo["Omega_b"])

    validate_positive_scalar(omega_m_float, "omega_m")
    return omega_m_float
