"""Lens and source tomography for galaxy-galaxy lensing forecasts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyccl as ccl
import yaml
from binny.analysis import (
    make_bin_combo_filter,
    shape_stats,
)
from binny.surveys import build_survey_tomography, survey_population_stats
from binny.tomography import (
    Tomography as BinnyTomography,
)
from binny.tomography import (
    build_predefined_tomography,
    build_tomography_from_spec,
)

from dsf.tomography.population import complete_population_stats
from dsf.utils.geometry import survey_volume_from_edges
from dsf.utils.types import BinPairs, TomographyInputs

__all__ = ["Tomography"]


class Tomography:
    """Construct lens and source tomography using Binny.

    Each population can be specified using a survey preset, a parent
    redshift distribution with a tomography configuration, or
    predefined tomographic bins.

    Binny handles redshift distributions, binning, population
    fractions, and bin pair selection. DSF supplements the
    population statistics with theoretical survey volumes using CCL.
    """

    def __init__(
        self,
        lens: Mapping[str, Any] | None = None,
        source: Mapping[str, Any] | None = None,
        *,
        overlap_threshold: float = 0.10,
        source_behind_lens: bool = True,
    ) -> None:
        """Configure lens and source populations.

        Args:
            lens: Binny survey preset or custom tomography configuration.
                If None, use the DESI LRG sample.
            source: Binny survey preset or custom tomography configuration.
                If None, use the LSST Y1 source sample.
            overlap_threshold: Maximum allowed distribution overlap
                between lens and source bins, between zero and one.
            source_behind_lens: Require the mean source redshift to
                exceed the mean lens redshift.

        Raises:
            ValueError: If the overlap threshold is outside [0, 1].
        """
        self.lens = dict(lens) if lens is not None else {"survey": "desi", "sample": "lrg"}
        self.source = (
            dict(source)
            if source is not None
            else {
                "survey": "lsst",
                "role": "source",
                "year": "1",
                "fraction_mode": "selected",
            }
        )

        self.overlap_threshold = float(overlap_threshold)
        self.source_behind_lens = bool(source_behind_lens)

        if not 0.0 <= self.overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold must be between 0 and 1.")

    @staticmethod
    def _read_config(config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
        """Read a custom tomography configuration.

        Args:
            config: Configuration mapping or path to a YAML file.

        Returns:
            Tomography configuration dictionary.

        Raises:
            ValueError: If the YAML content is not a mapping or the
                tomography wrapper does not contain exactly one entry.
        """
        if isinstance(config, Mapping):
            data = dict(config)
        else:
            with Path(config).open("r", encoding="utf-8") as stream:
                data = yaml.safe_load(stream)

            if not isinstance(data, Mapping):
                raise ValueError("Tomography YAML must contain a mapping.")

            data = dict(data)

        if "tomography" in data:
            entries = data["tomography"]

            if not isinstance(entries, list) or len(entries) != 1:
                raise ValueError(
                    "Custom tomography configuration must contain exactly one tomography entry."
                )

            data = dict(entries[0])

        return data

    @classmethod
    def _build_sample(cls, config: Mapping[str, Any]) -> BinnyTomography:
        """Construct a tomographic population using Binny.

        Supported configurations are:

        - ``survey``: Binny survey preset with optional overrides.
        - ``z``, ``nz``, and ``config``: Parent redshift distribution
          and tomography configuration.
        - ``z``, ``bins``, and ``config``: Predefined tomographic
          distributions with population metadata.

        Predefined bins require number density information and
        population fractions matching the original bin indices.

        Args:
            config: Population configuration.

        Returns:
            Binny tomography result with population and bin metadata.

        Raises:
            ValueError: If the configuration or required population
                metadata are missing or invalid.
        """
        config = dict(config)

        if "survey" in config:
            return build_survey_tomography(
                config["survey"],
                role=config.get("role"),
                year=config.get("year"),
                scenario=config.get("scenario"),
                sample=config.get("sample"),
                overrides=config.get("overrides"),
                include_tomo_metadata=True,
            )

        if "config" not in config:
            raise ValueError("Custom tomography requires a 'config' dictionary or YAML path.")

        spec = cls._read_config(config["config"])

        if "bins" in config:
            if "z" not in config:
                raise ValueError("Predefined bins require a redshift grid 'z'.")

            properties = spec.get("sample_properties")
            fractions = spec.get("population_fractions")

            if not isinstance(properties, Mapping):
                raise ValueError("Predefined bins require sample_properties.")

            if not isinstance(fractions, Mapping):
                raise ValueError("Predefined bins require population_fractions.")

            density = properties.get("number_density")

            if not isinstance(density, Mapping) or not density:
                raise ValueError("Predefined bins require sample_properties.number_density.")

            bins = config["bins"]
            indices = {int(i) for i in bins}
            fractions = {int(i): float(f) for i, f in fractions.items()}

            if not indices or set(fractions) != indices:
                raise ValueError("population_fractions keys must match the bin indices.")

            if any(not np.isfinite(f) or f < 0.0 for f in fractions.values()):
                raise ValueError("population_fractions must be finite and nonnegative.")

            result = build_predefined_tomography(
                z=config["z"],
                bins=bins,
                normalize_bins=spec.get("normalize_bins", False),
                include_metadata=True,
            )

            bin_edges = spec.get("bin_edges")

            if bin_edges is not None:
                bin_edges = np.asarray(bin_edges, dtype=float)

                if (
                    bin_edges.ndim != 1
                    or bin_edges.size != len(result.bins) + 1
                    or not np.all(np.isfinite(bin_edges))
                    or np.any(bin_edges < 0.0)
                    or not np.all(np.diff(bin_edges) > 0.0)
                ):
                    raise ValueError(
                        "bin_edges must contain one more value than the number "
                        "of bins and be finite, nonnegative, and strictly increasing."
                    )

                bin_edges = bin_edges.tolist()

            return BinnyTomography(
                z=result.z,
                nz=result.nz,
                bins=result.bins,
                spec={
                    **(result.spec or {}),
                    "sample_properties": dict(properties),
                },
                metadata={
                    **result.metadata,
                    "bins": {
                        **result.metadata.get("bins", {}),
                        "frac_per_bin": fractions,
                        "bin_edges": bin_edges,
                    },
                },
                survey_metadata=result.survey_metadata,
            )

        if "z" in config and "nz" in config:
            return build_tomography_from_spec(
                z=config["z"],
                nz=config["nz"],
                tomo_spec=spec,
                include_tomo_metadata=True,
            )

        if "z" in config or "nz" in config:
            raise ValueError("Custom parent n(z) requires both 'z' and 'nz'.")

        raise ValueError("Custom tomography requires 'z' and 'nz', or 'z' and 'bins'.")

    @staticmethod
    def _complete_population(
        result: BinnyTomography,
        population: Mapping[str, Any],
        *,
        cosmo: ccl.Cosmology,
        area_deg2: float,
        h_ref: float | None = None,
    ) -> dict[str, Any]:
        r"""Complete population statistics using theoretical bin volumes.

        Volumes are calculated from the nominal redshift bin edges
        and survey area, rather than the support of each distribution.

        Args:
            result: Binny tomography result.
            population: Population statistics returned by Binny.
            cosmo: Cosmology defining the comoving volumes.
            area_deg2: Survey area in square degrees.
            h_ref: Reference Hubble parameter defining comoving units.
                If None, use the cosmology's h.

        Returns:
            Population statistics including volumes in
            :math:`(\mathrm{Mpc}/h_{\rm ref})^3` and corresponding
            galaxy counts and number densities.

        Raises:
            ValueError: If nominal bin edges or population inputs
                are missing or invalid.
        """
        indices = sorted(result.bins)
        edges = result.metadata["bins"].get("bin_edges")

        if edges is None:
            raise ValueError("Theoretical population statistics require nominal bin_edges.")

        edges = np.asarray(edges, dtype=float)

        if (
            edges.ndim != 1
            or edges.size != len(indices) + 1
            or not np.all(np.isfinite(edges))
            or np.any(edges < 0.0)
            or not np.all(np.diff(edges) > 0.0)
        ):
            raise ValueError(
                "bin_edges must be finite, nonnegative, strictly "
                "increasing, and match the number of bins."
            )

        volumes = {
            index: survey_volume_from_edges(
                cosmo,
                z_min=edges[position],
                z_max=edges[position + 1],
                area_deg2=area_deg2,
                h_ref=h_ref,
            )
            for position, index in enumerate(indices)
        }

        return complete_population_stats(
            population,
            volume_per_bin=volumes,
            area_deg2=area_deg2,
            cosmo=cosmo,
            h_ref=cosmo["h"] if h_ref is None else h_ref,
            h_input=cosmo["h"],
        )

    def prepare_bins(
        self,
        *,
        cosmo: ccl.Cosmology | None = None,
        area_deg2: float | None = None,
        h_ref: float | None = None,
    ) -> TomographyInputs:
        """Prepare lens and source tomography for modelling and forecasts.

        Constructs both populations with Binny, calculates distribution
        statistics, selects bin pairs, and resolves population metadata.

        Theoretical survey volumes and corresponding number densities
        are calculated when both cosmology and survey area are supplied.

        Args:
            cosmo: Cosmology defining theoretical survey volumes.
            area_deg2: Survey area in square degrees.
            h_ref: Reference Hubble parameter defining comoving units.
                If None, use the cosmology's h.

        Returns:
            Dictionary containing:

            - ``lens_result``, ``source_result``: Binny tomography results.
            - ``lens_shape_stats``, ``source_shape_stats``: Redshift
              distribution statistics.
            - ``lens_bin_centers``, ``source_bin_centers``: Mean
              redshifts of the tomographic distributions.
            - ``lens_population_stats``, ``source_population_stats``:
              Population statistics for each sample.
            - ``lens_metadata``, ``source_metadata``: Binny metadata.
            - ``bin_pairs``: Selected (lens, source) bin index pairs.

        Raises:
            ValueError: If cosmology and survey area are not supplied
                together, h_ref is supplied without a cosmology, or
                population inputs are invalid.
            RuntimeError: If no bin pairs satisfy the selection criteria.
        """
        if (cosmo is None) != (area_deg2 is None):
            raise ValueError("cosmo and area_deg2 must be provided together.")

        if h_ref is not None and cosmo is None:
            raise ValueError("h_ref requires a cosmology.")

        lens_result = self._build_sample(self.lens)
        source_result = self._build_sample(self.source)

        lens_shape = shape_stats(
            lens_result.z,
            lens_result.bins,
            center_method="mean",
            decimal_places=None,
        )
        source_shape = shape_stats(
            source_result.z,
            source_result.bins,
            center_method="mean",
            decimal_places=None,
        )

        pairs = self._selected_pairs(lens_result, source_result)

        if not pairs:
            raise RuntimeError("No lens-source bin pairs survived the selection cuts.")

        lens_population = survey_population_stats(
            lens_result,
            fraction_mode=self.lens.get("fraction_mode"),
        )
        source_population = survey_population_stats(
            source_result,
            fraction_mode=self.source.get("fraction_mode"),
        )

        for result, population in (
            (lens_result, lens_population),
            (source_result, source_population),
        ):
            density = (result.spec or {}).get("sample_properties", {}).get("number_density", {})

            if "h_input" in density:
                h_input = float(density["h_input"])

                if not np.isfinite(h_input) or h_input <= 0.0:
                    raise ValueError("h_input must be finite and positive.")

                population["h_input"] = h_input

            if "n_eff_arcmin2" in density:
                n_eff = float(density["n_eff_arcmin2"])

                if not np.isfinite(n_eff) or n_eff <= 0.0:
                    raise ValueError("n_eff_arcmin2 must be finite and positive.")

                population["effective_angular_density_per_bin"] = {
                    index: n_eff * fraction for index, fraction in population["fractions"].items()
                }

        if cosmo is not None and area_deg2 is not None:
            lens_population = self._complete_population(
                lens_result,
                lens_population,
                cosmo=cosmo,
                area_deg2=area_deg2,
                h_ref=h_ref,
            )
            source_population = self._complete_population(
                source_result,
                source_population,
                cosmo=cosmo,
                area_deg2=area_deg2,
                h_ref=h_ref,
            )

        return {
            "lens_result": lens_result,
            "source_result": source_result,
            "lens_shape_stats": lens_shape,
            "source_shape_stats": source_shape,
            "lens_bin_centers": lens_shape["centers"],
            "source_bin_centers": source_shape["centers"],
            "lens_population_stats": lens_population,
            "source_population_stats": source_population,
            "lens_metadata": lens_result.metadata,
            "source_metadata": source_result.metadata,
            "bin_pairs": pairs,
        }

    def _selected_pairs(
        self,
        lens_result: BinnyTomography,
        source_result: BinnyTomography,
    ) -> BinPairs:
        """Select lens-source bin pairs using Binny.

        Applies the maximum overlap threshold and, when requested,
        requires the mean source redshift to exceed the mean lens redshift.

        Args:
            lens_result: Lens tomography.
            source_result: Source tomography.

        Returns:
            Selected (lens, source) pairs using the original bin indices.
        """
        filters = [
            {
                "name": "overlap_fraction",
                "threshold": self.overlap_threshold,
                "compare": "le",
            }
        ]

        if self.source_behind_lens:
            filters.append(
                {
                    "name": "score_relation",
                    "score": "mean",
                    "relation": "gt",
                }
            )

        spec = {
            "topology": {"name": "pairs_cartesian"},
            "filters": filters,
        }

        return list(make_bin_combo_filter(lens_result, source_result).select(spec).values())
