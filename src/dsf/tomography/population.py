"""Theoretical galaxy counts and tomographic number densities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyccl as ccl

from dsf.utils.converters import resolve_h
from dsf.utils.validators import validate_positive_scalar


def complete_population_stats(
    population: Mapping[str, Any],
    *,
    cosmo: ccl.Cosmology,
    volume_per_bin: Mapping[int, float],
    area_deg2: float,
    h_ref: float | None = None,
    h_input: float | None = None,
) -> dict[str, Any]:
    r"""Complete population statistics using theoretical survey volumes.

    Galaxy counts are resolved from supplied comoving densities,
    total counts, or angular densities, in that order.

    Comoving densities are converted to the reference Hubble
    convention using the factor
    :math:`(h_{\rm input}/h_{\rm ref})^3`.

    Original population statistics are retained so that repeated
    completion does not compound density conversions.

    Args:
        population: Population statistics returned by Binny or
            previously completed by this function.
        cosmo: Cosmology.
        volume_per_bin: Theoretical volumes indexed by bin in
            :math:`(\mathrm{Mpc}/h_{\rm ref})^3`.
        area_deg2: Survey area in square degrees.
        h_ref: Reference Hubble parameter defining the units of
            the supplied comoving volumes. If None, use the
            cosmology's h.
        h_input: Hubble parameter defining supplied comoving density
            units. Population metadata takes precedence. If neither
            is supplied, use ``h_ref``.

    Returns:
        Population statistics including theoretical volumes,
        galaxy counts, angular densities in
        :math:`\mathrm{arcmin}^{-2}`, and comoving densities in
        :math:`h_{\rm ref}^3/\mathrm{Mpc}^3`.

        Original population statistics and available reference
        quantities are retained.

    Raises:
        ValueError: If the survey area, volumes, Hubble parameters,
            or resolved galaxy counts are invalid.

    Notes:
        Bins without supplied density or count information retain
        their theoretical volume but have no derived population
        quantities.
    """
    h_ref = resolve_h(cosmo, h_ref)
    validate_positive_scalar(area_deg2, "area_deg2")
    area_arcmin2 = area_deg2 * 3600.0

    h_input = population.get("h_input", h_input)
    population = population.get("input_population_stats", population)
    result = dict(population)
    result["input_population_stats"] = dict(population)

    h_input = population.get("h_input", h_input)
    if h_input is None:
        h_input = h_ref

    validate_positive_scalar(h_input, "h_input")

    density_scale = (h_input / h_ref) ** 3

    result["h_ref"] = h_ref
    result["h_input"] = h_input

    angular = population.get("angular_density_per_bin", {})
    comoving = population.get("comoving_density_per_bin", {})
    counts = population.get("total_count_per_bin", {})

    if "volume_per_bin" in population:
        result["reference_volume_per_bin"] = dict(population["volume_per_bin"])

    if counts:
        result["reference_count_per_bin"] = dict(counts)

    if comoving and "volume_per_bin" in population:
        result["reference_comoving_density_per_bin"] = dict(comoving)

    volumes = {}
    resolved_counts = {}
    resolved_angular = {}
    resolved_comoving = {}

    for index, volume in volume_per_bin.items():
        volume = float(volume)
        validate_positive_scalar(volume, "volume")
        volumes[index] = volume

        if index in comoving:
            count = float(comoving[index]) * density_scale * volume
        elif index in counts:
            count = float(counts[index])
        elif index in angular:
            count = float(angular[index]) * area_arcmin2
        else:
            continue

        if not np.isfinite(count) or count < 0.0:
            raise ValueError(f"Invalid galaxy count for bin {index}.")

        resolved_counts[index] = count
        resolved_angular[index] = count / area_arcmin2
        resolved_comoving[index] = count / volume

    result.update(
        survey_area_arcmin2=area_arcmin2,
        volume_per_bin=volumes,
        total_count_per_bin=resolved_counts,
        angular_density_per_bin=resolved_angular,
        comoving_density_per_bin=resolved_comoving,
    )

    if resolved_angular:
        result["angular_density_selected"] = sum(resolved_angular.values())
        result.setdefault("angular_density_total", result["angular_density_selected"])
        result["angular_count_per_bin"] = dict(resolved_counts)

    return result
