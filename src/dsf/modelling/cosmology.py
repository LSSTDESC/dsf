"""Cosmology construction utilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyccl as ccl

__all__ = ["make_ccl_cosmology"]


_COSMOLOGY_PARAMETERS = frozenset(
    {
        "Omega_c",
        "Omega_b",
        "Omega_m",
        "Omega_k",
        "h",
        "n_s",
        "sigma8",
        "S8",
        "A_s",
        "w0",
        "wa",
        "m_nu",
        "Neff",
    }
)


def make_ccl_cosmology(
    cosmology: ccl.Cosmology | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> ccl.Cosmology:
    r"""Construct a CCL cosmology with alternative parameterizations.

    Args:
        cosmology: Fiducial cosmology or parameter mapping.
            If None, use CCL's vanilla LCDM cosmology.
        **kwargs: Cosmological parameters and CCL configuration
            options overriding the fiducial values.

    Raises:
        ValueError: If parameterizations are incompatible or the
            inferred matter densities are invalid.
        KeyError: If parameters required for conversion are missing.

    Notes:
        ``Omega_m`` includes cold dark matter, baryons, and massive
        neutrinos. The clustering amplitude follows
        :math:`S_8 = \sigma_8 \sqrt{\Omega_{\mathrm{m}} / 0.3}`.

        Supply either ``Omega_m`` or ``Omega_c`` and at most one of
        ``S8``, ``sigma8``, or ``A_s`` in each parameterization.
        Keyword overrides replace the corresponding fiducial convention.
        Massive-neutrino densities are calculated by CCL.
    """
    density_names = {"Omega_m", "Omega_c"}
    amplitude_names = {"S8", "sigma8", "A_s"}

    if cosmology is None:
        values = ccl.CosmologyVanillaLCDM().to_dict()
    elif isinstance(cosmology, Mapping):
        values = dict(cosmology)
    else:
        values = cosmology.to_dict()

    values = {
        name: value
        for name, value in values.items()
        if name not in amplitude_names or value is not None
    }

    if len(density_names.intersection(kwargs)) > 1:
        raise ValueError("Omega_m and Omega_c cannot be supplied together.")

    if len(amplitude_names.intersection(kwargs)) > 1:
        raise ValueError("S8, sigma8, and A_s cannot be supplied together.")

    if "Omega_m" in kwargs:
        values.pop("Omega_c", None)
    elif "Omega_c" in kwargs:
        values.pop("Omega_m", None)

    if "S8" in kwargs:
        values.pop("sigma8", None)
        values.pop("A_s", None)
    elif "sigma8" in kwargs:
        values.pop("S8", None)
        values.pop("A_s", None)
    elif "A_s" in kwargs:
        values.pop("S8", None)
        values.pop("sigma8", None)

    values.update(kwargs)

    if "Omega_m" in values and "Omega_c" in values:
        raise ValueError("Omega_m and Omega_c cannot be supplied together.")

    amplitudes = amplitude_names.intersection(values)

    if len(amplitudes) > 1:
        raise ValueError("S8, sigma8, and A_s cannot be supplied together.")

    omega_m = values.get("Omega_m")

    if "S8" in values and omega_m is None:
        omega_m = values["Omega_c"] + values["Omega_b"]

    omega_nu = 0.0
    needs_conversion = "Omega_m" in values or "S8" in values

    if needs_conversion and values.get("m_nu", 0.0) is not None:
        if np.any(np.asarray(values.get("m_nu", 0.0), dtype=float) != 0.0):
            probe_values = dict(values)

            probe_values.pop("Omega_m", None)
            probe_values.pop("S8", None)

            if "Omega_c" not in probe_values:
                probe_values["Omega_c"] = 0.25

            if "sigma8" not in probe_values and "A_s" not in probe_values:
                probe_values["sigma8"] = 0.8

            probe = ccl.Cosmology(**probe_values)
            omega_nu = float(probe["Omega_nu_mass"])

    if "S8" in values:
        if "Omega_m" not in values:
            omega_m += omega_nu

        if omega_m <= 0:
            raise ValueError("Omega_m must be positive for S8 conversion.")

        values["sigma8"] = values.pop("S8") * (0.3 / omega_m) ** 0.5

    if "Omega_m" in values:
        values["Omega_c"] = values.pop("Omega_m") - values["Omega_b"] - omega_nu

        if values["Omega_c"] < 0:
            raise ValueError("Omega_c must be non-negative.")

    return ccl.Cosmology(**values)
