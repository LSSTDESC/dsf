"""Complete tomographic population statistics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from dsf.utils.validators import validate_positive_scalar


def complete_population_stats(
    population: Mapping[str, Any],
    *,
    volume_per_bin: Mapping[int, float],
    area_deg2: float,
    h_ref: float = 1.0,
    h_input: float | None = None,
) -> dict[str, Any]:
    """Complete population statistics using theoretical survey volumes.

    Supplied comoving densities are converted from their input little-h
    convention to the reference little-h convention of the theoretical
    volumes. Original tabulated population quantities are retained.
    Repeated completion uses the original population statistics rather
    than previously derived densities and counts.

    Args:
        population: Population statistics returned by Binny.
        volume_per_bin: Theoretical volumes in (Mpc/h)^3.
        area_deg2: Survey area in square degrees.
        h_ref: Reference little-h defining the theoretical volume units.
        h_input: Little-h defining supplied comoving density units.
            Defaults to h_ref when not specified.

    Returns:
        Population statistics with theoretical volumes, galaxy counts,
        angular densities, and comoving densities.
    """
    validate_positive_scalar(area_deg2, "area_deg2")
    area_arcmin2 = area_deg2 * 3600.0

    h_input = population.get("h_input", h_input)
    population = population.get("input_population_stats", population)
    result = dict(population)
    result["input_population_stats"] = dict(population)

    h_input = population.get("h_input", h_input)
    if h_input is None:
        h_input = h_ref

    validate_positive_scalar(h_ref, "h_ref")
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
