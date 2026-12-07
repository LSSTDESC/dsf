"""Delta Sigma covariance builder.

This module assembles covariance matrices for projected Delta Sigma forecast
data vectors. Binny provides the tomographic redshift distributions, bin
metadata, densities, and selected lens-source pairs. This builder combines
those tomography products with covariance ingredients such as matter power
spectra, survey volume, shape noise, shot noise, galaxy bias, and critical
surface density factors.

The main class is designed for forecasts where the observable may be the
galaxy-matter Delta Sigma signal alone, the projected clustering-like signal
alone, or a joint data vector containing both. The block-diagonal scripts give
simple first-pass covariances in which different tomographic lens-source pairs
are treated as independent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyccl as ccl

from dsf.covariance.ingredients.cov_blocks import (
    delta_sigma_gg_covariance,
    delta_sigma_gm_covariance,
    delta_sigma_gm_gg_cross_covariance,
    joint_delta_sigma_covariance,
)
from dsf.covariance.ingredients.galaxy_bias import linear_galaxy_bias
from dsf.covariance.ingredients.geometry import (
    delta_pi_gg_from_edges,
    delta_pi_gm_factors,
    effective_transverse_comoving_distance,
)
from dsf.covariance.ingredients.noise import (
    pair_weighted_shape_noise,
    projected_shape_noise,
    shot_noise,
)
from dsf.covariance.ingredients.power_spectrum import (
    lens_averaged_power_spectrum,
)
from dsf.hankel.transform import HankelTransform
from dsf.lensing.pair_weights import (
    lens_pair_geometry,
    tomographic_source_moments,
)
from dsf.lensing.sigma_crit import effective_squared_sigma_crit
from dsf.tomography.population import complete_population_stats
from dsf.utils.converters import (
    projected_critical_density_h,
    resolve_h,
    resolve_omega_m,
)
from dsf.utils.geometry import survey_volume_from_edges
from dsf.utils.types import ArrayLike, BinPairs, FloatArray, ScalarOrPerBin
from dsf.utils.validators import validate_bin_pair, validate_positive_scalar

__all__ = [
    "Covariance",
]


class Covariance:
    """Build projected Delta Sigma covariance matrices from tomography outputs.

    The builder collects the survey, cosmology, tomography, nuisance, and
    projection inputs needed to evaluate covariance blocks for tomographic
    lens-source bin pairs.

    It supports three useful covariance views:

    - ``gm x gm`` for the galaxy-matter Delta Sigma signal.
    - ``gg x gg`` for a projected clustering-like contribution.
    - a joint ``gm + gg`` covariance including the cross block.

    The class assumes that the input tomography objects already contain the
    redshift grids, binned distributions, bin edges, bin summaries, and sample
    metadata needed for the forecast.

    Tomographic bin indices refer to the original lens and source bins.
    Selecting bin pairs does not renumber the underlying tomography.
    Covariance calculations are restricted to the selected bin pairs.
    """

    def __init__(
        self,
        *,
        cosmo: ccl.Cosmology,
        tomography: Mapping[str, Any],
        rp_bin_edges: ArrayLike,
        area_deg2: float,
        sigma_e: ScalarOrPerBin,
        h_ref: float | None = None,
        pk_gg: ccl.Pk2D | None = None,
        pk_gm: ccl.Pk2D | None = None,
        galaxy_bias: ScalarOrPerBin | None = None,
        k: FloatArray | None = None,
        projection: Mapping[str, Any] | None = None,
        hankel: Mapping[str, Any] | HankelTransform | None = None,
        pair_weighted_noise: bool = False,
        quadrature_order: int = 32,
        assume_perfect_redshifts: bool = False,
    ) -> None:
        """Initialize the covariance builder.

        Args:
            cosmo: CCL cosmology controlling distances, matter power spectra,
                growth-dependent quantities, and density normalizations.
                The matter power spectrum prescription is specified through
                the cosmology's ``matter_power_spectrum`` setting.
            tomography: Tomography inputs returned by
                :meth:`dsf.tomography.builder.Tomography.prepare_bins`,
                including lens and source results, population statistics,
                and selected bin pairs.
            rp_bin_edges: Projected-radius bin edges in ``Mpc / h``.
            area_deg2: Survey area in square degrees.
            sigma_e: Source ellipticity dispersion.
            h_ref: Reference little-h defining comoving units.
                Defaults to the Hubble parameter of ``cosmo``.
            pk_gg: Optional galaxy-galaxy power spectrum. If omitted, constructed
                from nonlinear matter power and galaxy bias.
            pk_gm: Optional galaxy-matter power spectrum. Must be provided
                together with ``pk_gg``.
            galaxy_bias: Galaxy bias for the lens sample. Can only be passed
                if ``pk_gg`` and ``pk_gm`` are None.
            k: Wavenumber grid in ``h / Mpc``.
            projection: Optional line-of-sight projection settings containing
                ``pi`` (grid in ``Mpc / h``) and ``gm_window`` (galaxy-matter
                line-of-sight window).
            hankel: Optional Hankel configuration mapping or precomputed
                HankelTransform instance. The mapping supports
                ``analytical_binning`` and ``analytical_noise``, both
                enabled by default. Analytical noise integrates constant
                pure-noise contributions over the full Fourier domain
                for supported, untapered annular projections.
            pair_weighted_noise: Whether to use the pair-weighted shape noise
                normalization. Defaults to False, preserving the original
                effective-distance and critical-surface-density approximation.
            quadrature_order: Photometric-redshift quadrature order.
                Defaults to 32.
            assume_perfect_redshifts: Whether to use true source redshifts
                for pair-weighted noise while preserving the selected source
                population. Defaults to False.
        """
        if (pk_gg is None) != (pk_gm is None):
            raise ValueError("pk_gg and pk_gm must be provided together.")

        if pk_gg is not None and galaxy_bias is not None:
            raise ValueError("galaxy_bias cannot be combined with custom power spectra.")

        self.cosmo = cosmo
        self.lens_result = tomography["lens_result"]
        self.source_result = tomography["source_result"]

        self.bin_pairs: list[tuple[int, int]] = [
            (int(lens_bin), int(source_bin)) for lens_bin, source_bin in tomography["bin_pairs"]
        ]

        self.lens_meta = self.lens_result.metadata
        self.source_meta = self.source_result.metadata

        self.lens_indices = sorted(self.lens_result.bins)
        self.source_indices = sorted(self.source_result.bins)

        lens_edges = self.lens_meta["bins"].get("bin_edges")

        if lens_edges is None:
            raise ValueError("Covariance requires nominal lens bin_edges.")

        self.lens_edges = np.asarray(lens_edges, dtype=float)

        if (
            self.lens_edges.ndim != 1
            or self.lens_edges.size != len(self.lens_indices) + 1
            or not np.all(np.isfinite(self.lens_edges))
            or np.any(self.lens_edges < 0.0)
            or not np.all(np.diff(self.lens_edges) > 0.0)
        ):
            raise ValueError(
                "Lens bin_edges must be finite, nonnegative, strictly "
                "increasing, and match the number of lens bins."
            )

        self.lens_centers = np.asarray(
            [tomography["lens_bin_centers"][index] for index in self.lens_indices],
            dtype=float,
        )

        self.z_lens = np.asarray(self.lens_result.z, dtype=float)
        self.z_source = np.asarray(self.source_result.z, dtype=float)

        self.lens_population_stats = dict(tomography["lens_population_stats"])
        self.source_population_stats = dict(tomography["source_population_stats"])

        self.rp_bin_edges = np.asarray(rp_bin_edges, dtype=float)
        self.area_deg2 = float(area_deg2)

        self.sigma_e = sigma_e
        self.pair_weighted_noise = pair_weighted_noise
        self.quadrature_order = quadrature_order
        self.assume_perfect_redshifts = assume_perfect_redshifts
        self.h_ref = resolve_h(cosmo, h_ref)
        self.omega_m = resolve_omega_m(cosmo, None)
        self.rho_crit = projected_critical_density_h(cosmo, h=self.h_ref)

        if pk_gg is None:
            self.galaxy_bias = (
                galaxy_bias
                if galaxy_bias is not None
                else linear_galaxy_bias(self.cosmo, self.lens_centers)
            )
        else:
            self.galaxy_bias = None

        self.pk_gg = pk_gg
        self.pk_gm = pk_gm
        self.pk_mm = cosmo.get_nonlin_power()

        if k is None:
            self.k: FloatArray = np.logspace(
                np.log10(1.0e-4),
                np.log10(30.0),
                5000,
                dtype=np.float64,
            )
        else:
            self.k = np.asarray(k, dtype=np.float64)

        projection_config = {} if projection is None else dict(projection)
        pi = projection_config.get("pi")
        gm_window = projection_config.get("gm_window")

        self.pi = None if pi is None else np.asarray(pi, dtype=float)
        self.gm_window = None if gm_window is None else np.asarray(gm_window, dtype=float)

        hankel_config = (
            {} if isinstance(hankel, HankelTransform) else ({} if hankel is None else dict(hankel))
        )

        self.analytical_binning = bool(
            hankel_config.pop("analytical_binning", True)
        )
        self.analytical_noise = bool(
            hankel_config.pop("analytical_noise", True)
        )

        self.taper = bool(hankel_config.pop("taper", False))
        self.taper_kwargs = hankel_config.pop("taper_kwargs", None)

        orders = {"gm": 2, "gg": 2, "cross": 2}
        orders.update(hankel_config.pop("orders", {}))

        self.order_gm = int(orders["gm"])
        self.order_gg = int(orders["gg"])
        self.order_cross = int(orders["cross"])

        self._lens_ingredient_cache: dict[int, dict[str, Any]] = {}
        self._source_ingredient_cache: dict[int, dict[str, Any]] = {}
        self._pair_noise_cache: dict[tuple[int, int], float] = {}

        self.hankel = (
            hankel if isinstance(hankel, HankelTransform) else self.hankel_transform(hankel_config)
        )

        if isinstance(self.hankel, HankelTransform):
            backend = self.hankel.backend
            if hasattr(backend, "k") and isinstance(backend.k, dict):
                k_min = min(float(grid[0]) for grid in backend.k.values())
                k_max = max(float(grid[-1]) for grid in backend.k.values())

                if self.k[0] > k_min or self.k[-1] < k_max:
                    self.k = np.unique(np.concatenate((self.k, [k_min, k_max])))

    def covariance_for_pair(
        self,
        lens_bin_index: int,
        source_bin_index: int,
    ) -> dict[str, Any]:
        """Return all Delta Sigma covariance blocks for one bin pair.

        Args:
            lens_bin_index: Index of the lens tomographic bin.
            source_bin_index: Index of the source tomographic bin.

        Returns:
            Dictionary containing the projected radii, individual covariance
            blocks, joint covariance matrix, and physical ingredients for the
            requested lens-source pair.
        """
        ingredients = self.pair_ingredients(lens_bin_index, source_bin_index)

        gm_output = self.gm_covariance_for_pair(
            lens_bin_index,
            source_bin_index,
            ingredients=ingredients,
        )
        gg_output = self.gg_covariance_for_pair(
            lens_bin_index,
            source_bin_index,
            ingredients=ingredients,
        )
        cross_output = self.cross_covariance_for_pair(
            lens_bin_index,
            source_bin_index,
            ingredients=ingredients,
        )

        cov_joint = joint_delta_sigma_covariance(
            gm_output["cov_gm_gm"],
            gg_output["cov_gg_gg"],
            cross_output["cov_gm_gg"],
        )

        return {
            "lens_bin": int(lens_bin_index),
            "source_bin": int(source_bin_index),
            "r": gm_output["r"],
            "r_gm": gm_output["r_gm"],
            "r_gg": gg_output["r_gg"],
            "r_cross": cross_output["r_cross"],
            "cov_gm_gm": gm_output["cov_gm_gm"],
            "cov_gg_gg": gg_output["cov_gg_gg"],
            "cov_gm_gg": cross_output["cov_gm_gg"],
            "cov_joint": cov_joint,
            "ingredients": ingredients,
        }

    def gm_covariance_for_pair(
        self,
        lens_bin_index: int,
        source_bin_index: int,
        ingredients: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the ``gm x gm`` Delta Sigma covariance for one bin pair.

        Args:
            lens_bin_index: Index of the lens tomographic bin.
            source_bin_index: Index of the source tomographic bin.
            ingredients: Optional precomputed covariance ingredients.

        Returns:
            Dictionary containing the ``gm x gm`` covariance block and metadata.
        """
        validate_bin_pair(lens_bin_index, source_bin_index, self.bin_pairs)

        if ingredients is None:
            ingredients = self.pair_ingredients(lens_bin_index, source_bin_index)

        r_gm, cov_gm_gm = delta_sigma_gm_covariance(
            self.hankel,
            self.k,
            ingredients["pk_gg"],
            ingredients["pk_gm"],
            ingredients["pk_mm"],
            omega_m=self.omega_m,
            rho_crit=self.rho_crit,
            delta_pi_gm_squared_window=ingredients["delta_pi_gm_squared_window"],
            sigma_crit_eff_squared=ingredients["sigma_crit_eff_squared"],
            shape_noise=ingredients["shape_noise"],
            pair_shape_noise_amplitude=(
                ingredients["shape_noise_amplitude"] if self.pair_weighted_noise else None
            ),
            shot_noise=ingredients["shot_noise"],
            volume=ingredients["volume"],
            rp_bin_edges=self.rp_bin_edges,
            order=self.order_gm,
            taper=self.taper,
            taper_kwargs=self.taper_kwargs,
            analytical_binning=self.analytical_binning,
            analytical_noise=self.analytical_noise,
        )

        return {
            "lens_bin": int(lens_bin_index),
            "source_bin": int(source_bin_index),
            "r": r_gm,
            "r_gm": r_gm,
            "cov_gm_gm": cov_gm_gm,
            "ingredients": ingredients,
        }

    def gg_covariance_for_pair(
        self,
        lens_bin_index: int,
        source_bin_index: int,
        ingredients: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the ``gg x gg`` projected clustering covariance for one bin pair.

        Args:
            lens_bin_index: Index of the lens tomographic bin.
            source_bin_index: Index of the source tomographic bin.
            ingredients: Optional precomputed covariance ingredients.

        Returns:
            Dictionary containing the ``gg x gg`` covariance block and metadata.
        """
        validate_bin_pair(lens_bin_index, source_bin_index, self.bin_pairs)

        if ingredients is None:
            ingredients = self.pair_ingredients(lens_bin_index, source_bin_index)

        r_gg, cov_gg_gg = delta_sigma_gg_covariance(
            self.hankel,
            self.k,
            ingredients["pk_gg"],
            rho_crit=self.rho_crit,
            delta_pi_gg=ingredients["delta_pi_gg"],
            shot_noise=ingredients["shot_noise"],
            volume=ingredients["volume"],
            rp_bin_edges=self.rp_bin_edges,
            order=self.order_gg,
            taper=self.taper,
            taper_kwargs=self.taper_kwargs,
            analytical_binning=self.analytical_binning,
            analytical_noise=self.analytical_noise,
        )

        return {
            "lens_bin": int(lens_bin_index),
            "source_bin": int(source_bin_index),
            "r": r_gg,
            "r_gg": r_gg,
            "cov_gg_gg": cov_gg_gg,
            "ingredients": ingredients,
        }

    def cross_covariance_for_pair(
        self,
        lens_bin_index: int,
        source_bin_index: int,
        ingredients: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the ``gm x gg`` cross-covariance for one bin pair.

        Args:
            lens_bin_index: Index of the lens tomographic bin.
            source_bin_index: Index of the source tomographic bin.
            ingredients: Optional precomputed covariance ingredients.

        Returns:
            Dictionary containing the cross-covariance block and metadata.
        """
        validate_bin_pair(lens_bin_index, source_bin_index, self.bin_pairs)

        if ingredients is None:
            ingredients = self.pair_ingredients(lens_bin_index, source_bin_index)

        r_cross, cov_gm_gg = delta_sigma_gm_gg_cross_covariance(
            self.hankel,
            self.k,
            ingredients["pk_gg"],
            ingredients["pk_gm"],
            omega_m=self.omega_m,
            rho_crit=self.rho_crit,
            delta_pi_gm_gg=ingredients["delta_pi_gm_gg"],
            shot_noise=ingredients["shot_noise"],
            volume=ingredients["volume"],
            rp_bin_edges=self.rp_bin_edges,
            order=self.order_cross,
            taper=self.taper,
            taper_kwargs=self.taper_kwargs,
            analytical_binning=self.analytical_binning,
        )

        return {
            "lens_bin": int(lens_bin_index),
            "source_bin": int(source_bin_index),
            "r": r_cross,
            "r_cross": r_cross,
            "cov_gm_gg": cov_gm_gg,
            "ingredients": ingredients,
        }

    def covariance_for_pairs(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Return all covariance outputs for multiple lens-source bin pairs.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the pairs stored on the builder are used.

        Returns:
            Dictionary keyed by ``(lens_bin, source_bin)``. Each value is the
            full covariance output returned by :meth:`covariance_for_pair`.
        """
        pairs = self.selected_pairs(bin_pairs)

        return {pair: self.covariance_for_pair(pair[0], pair[1]) for pair in pairs}

    def gm_covariance_for_pairs(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Return ``gm x gm`` covariance outputs for multiple bin pairs.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the pairs stored on the builder are used.

        Returns:
            Dictionary keyed by ``(lens_bin, source_bin)``.
        """
        pairs = self.selected_pairs(bin_pairs)

        return {pair: self.gm_covariance_for_pair(pair[0], pair[1]) for pair in pairs}

    def gg_covariance_for_pairs(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Return ``gg x gg`` covariance outputs for multiple bin pairs.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the pairs stored on the builder are used.

        Returns:
            Dictionary keyed by ``(lens_bin, source_bin)``.
        """
        pairs = self.selected_pairs(bin_pairs)

        return {pair: self.gg_covariance_for_pair(pair[0], pair[1]) for pair in pairs}

    def cross_covariance_for_pairs(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Return ``gm x gg`` cross-covariance outputs for multiple bin pairs.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the pairs stored on the builder are used.

        Returns:
            Dictionary keyed by ``(lens_bin, source_bin)``.
        """
        pairs = self.selected_pairs(bin_pairs)

        return {pair: self.cross_covariance_for_pair(pair[0], pair[1]) for pair in pairs}

    def block_diagonal_from_outputs(
        self,
        outputs: dict[tuple[int, int], dict[str, Any]],
        output_key: str,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Return a block-diagonal covariance from already-computed outputs.

        Args:
            outputs: Covariance outputs keyed by bin pair.
            output_key: Name of the covariance block stored in each pair output.

        Returns:
            Pair list and block-diagonal covariance matrix.
        """
        pairs = list(outputs)
        blocks = [np.asarray(outputs[pair][output_key], dtype=float) for pair in pairs]

        size = int(sum(block.shape[0] for block in blocks))
        covariance = np.zeros((size, size), dtype=float)

        start = 0
        for block in blocks:
            stop = start + block.shape[0]
            covariance[start:stop, start:stop] = block
            start = stop

        return pairs, covariance

    def joint_block_diagonal(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Return a block-diagonal joint covariance matrix.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the builder's stored bin pairs are used.

        Returns:
            Pair list and block-diagonal covariance matrix.
        """
        outputs = self.covariance_for_pairs(bin_pairs)

        return self.block_diagonal_from_outputs(outputs, "cov_joint")

    def gm_block_diagonal(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Return a block-diagonal covariance for the Delta Sigma signal.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the builder's stored bin pairs are used.

        Returns:
            Pair list and block-diagonal ``gm x gm`` covariance matrix.
        """
        outputs = self.gm_covariance_for_pairs(bin_pairs)

        return self.block_diagonal_from_outputs(outputs, "cov_gm_gm")

    def gg_block_diagonal(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Return a block-diagonal covariance for the projected gg signal.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the builder's stored bin pairs are used.

        Returns:
            Pair list and block-diagonal ``gg x gg`` covariance matrix.
        """
        outputs = self.gg_covariance_for_pairs(bin_pairs)

        return self.block_diagonal_from_outputs(outputs, "cov_gg_gg")

    def cross_block_diagonal(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Return a block-diagonal covariance for the gm-gg cross block.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the builder's stored bin pairs are used.

        Returns:
            Pair list and block-diagonal ``gm x gg`` covariance matrix.
        """
        outputs = self.cross_covariance_for_pairs(bin_pairs)

        return self.block_diagonal_from_outputs(outputs, "cov_gm_gg")

    def lens_ingredients(self, lens_bin_index: int) -> dict[str, Any]:
        """Return cached covariance ingredients that only depend on the lens bin.

        Args:
            lens_bin_index: Index of the lens tomographic bin.

        Returns:
            Dictionary containing lens-only covariance ingredients.
        """
        lens_bin_index = int(lens_bin_index)

        if lens_bin_index in self._lens_ingredient_cache:
            return self._lens_ingredient_cache[lens_bin_index]

        position = self.lens_indices.index(lens_bin_index)

        z_min = float(self.lens_edges[position])
        z_max = float(self.lens_edges[position + 1])
        z_center = float(self.lens_centers[position])

        nz_lens = np.asarray(self.lens_result.bins[lens_bin_index], dtype=float)

        galaxy_bias = (
            self.bin_value(
                self.galaxy_bias,
                lens_bin_index,
                self.lens_indices,
            )
            if self.galaxy_bias is not None
            else None
        )

        volume = survey_volume_from_edges(
            self.cosmo,
            z_min=z_min,
            z_max=z_max,
            area_deg2=self.area_deg2,
            h_ref=self.h_ref,
        )

        population = complete_population_stats(
            self.lens_population_stats,
            volume_per_bin={lens_bin_index: volume},
            area_deg2=self.area_deg2,
            h_ref=self.h_ref,
            h_input=self.cosmo["h"],
        )

        comoving_density = population["comoving_density_per_bin"]
        angular_density = population["angular_density_per_bin"]

        if lens_bin_index not in comoving_density:
            raise ValueError(f"No number density available for lens bin {lens_bin_index}.")

        n_lens_3d = float(comoving_density[lens_bin_index])
        n_lens_arcmin2 = float(angular_density[lens_bin_index])

        validate_positive_scalar(n_lens_3d, "n_lens_3d")

        pk_mm = lens_averaged_power_spectrum(
            self.cosmo,
            self.pk_mm,
            self.k,
            self.z_lens,
            nz_lens,
            h_ref=self.h_ref,
        )

        if self.pk_gg is not None and self.pk_gm is not None:
            pk_gg = lens_averaged_power_spectrum(
                self.cosmo,
                self.pk_gg,
                self.k,
                self.z_lens,
                nz_lens,
                h_ref=self.h_ref,
            )
            pk_gm = lens_averaged_power_spectrum(
                self.cosmo,
                self.pk_gm,
                self.k,
                self.z_lens,
                nz_lens,
                h_ref=self.h_ref,
            )
        else:
            if galaxy_bias is None:
                raise ValueError("Galaxy bias is required when custom power spectra are absent.")

            pk_gg = galaxy_bias**2 * pk_mm
            pk_gm = galaxy_bias * pk_mm

        lens_shot_noise = shot_noise(n_lens_3d)

        dm_eff = effective_transverse_comoving_distance(
            self.cosmo,
            self.z_lens,
            nz_lens,
            h_ref=self.h_ref,
        )

        delta_pi_gg = delta_pi_gg_from_edges(
            self.cosmo,
            z_min=z_min,
            z_max=z_max,
            h_ref=self.h_ref,
        )

        ingredients = {
            "pk_gg": pk_gg,
            "pk_gm": pk_gm,
            "pk_mm": pk_mm,
            "volume": volume,
            "galaxy_bias": galaxy_bias,
            "n_lens_arcmin2": n_lens_arcmin2,
            "n_lens_3d": n_lens_3d,
            "shot_noise": lens_shot_noise,
            "dm_eff": dm_eff,
            "delta_pi_gg": delta_pi_gg,
            "z_min": z_min,
            "z_max": z_max,
            "z_center": z_center,
            "nz_lens": nz_lens,
        }

        self._lens_ingredient_cache[lens_bin_index] = ingredients
        return ingredients

    def source_ingredients(self, source_bin_index: int) -> dict[str, Any]:
        """Return cached covariance ingredients that only depend on the source bin.

        Args:
            source_bin_index: Index of the source tomographic bin.

        Returns:
            Dictionary containing source-only covariance ingredients.
        """
        source_bin_index = int(source_bin_index)

        if source_bin_index in self._source_ingredient_cache:
            return self._source_ingredient_cache[source_bin_index]

        nz_source = np.asarray(self.source_result.bins[source_bin_index], dtype=float)
        sigma_e = self.bin_value(
            self.sigma_e,
            source_bin_index,
            self.source_indices,
        )
        population = self.source_population_stats.get(
            "input_population_stats", self.source_population_stats
        )

        comoving = population.get("comoving_density_per_bin", {})
        counts = population.get("total_count_per_bin", {})
        angular = population.get("angular_density_per_bin", {})

        effective = population.get("effective_angular_density_per_bin", {})

        if source_bin_index in effective:
            n_eff_source_arcmin2 = float(effective[source_bin_index])
        elif source_bin_index in comoving:
            edges = self.source_meta.get("bins", {}).get("bin_edges")

            if edges is None:
                raise ValueError("Source comoving density requires nominal source bin_edges.")

            edges = np.asarray(edges, dtype=float)

            if (
                edges.ndim != 1
                or edges.size != len(self.source_indices) + 1
                or not np.all(np.isfinite(edges))
                or np.any(edges < 0.0)
                or not np.all(np.diff(edges) > 0.0)
            ):
                raise ValueError("Invalid source bin_edges.")

            position = self.source_indices.index(source_bin_index)

            volume = survey_volume_from_edges(
                self.cosmo,
                z_min=float(edges[position]),
                z_max=float(edges[position + 1]),
                area_deg2=self.area_deg2,
                h_ref=self.h_ref,
            )

            completed = complete_population_stats(
                self.source_population_stats,
                volume_per_bin={source_bin_index: volume},
                area_deg2=self.area_deg2,
                h_ref=self.h_ref,
                h_input=self.cosmo["h"],
            )

            n_eff_source_arcmin2 = float(completed["angular_density_per_bin"][source_bin_index])
        elif source_bin_index in counts:
            n_eff_source_arcmin2 = float(counts[source_bin_index]) / (self.area_deg2 * 3600.0)
        elif source_bin_index in angular:
            n_eff_source_arcmin2 = float(angular[source_bin_index])
        else:
            raise ValueError(
                f"No angular number density available for source bin {source_bin_index}."
            )
        validate_positive_scalar(n_eff_source_arcmin2, "n_eff_source_arcmin2")

        ingredients = {
            "nz_source": nz_source,
            "sigma_e": sigma_e,
            "n_eff_source_arcmin2": n_eff_source_arcmin2,
        }

        self._source_ingredient_cache[source_bin_index] = ingredients
        return ingredients

    def pair_ingredients(
        self,
        lens_bin_index: int,
        source_bin_index: int,
    ) -> dict[str, Any]:
        """Return the covariance ingredients for one lens-source bin pair.

        Args:
            lens_bin_index: Index of the lens tomographic bin.
            source_bin_index: Index of the source tomographic bin.

        Returns:
            Dictionary containing lens-averaged power spectra, survey volume,
            noise terms, galaxy bias (if applicable), redshift limits, and
            line-of-sight projection factors for the requested pair.
        """
        validate_bin_pair(lens_bin_index, source_bin_index, self.bin_pairs)

        lens = self.lens_ingredients(lens_bin_index)
        source = self.source_ingredients(source_bin_index)

        source_shape_noise = projected_shape_noise(
            sigma_e=source["sigma_e"],
            n_eff_arcmin2=source["n_eff_source_arcmin2"],
            dm_eff=lens["dm_eff"],
        )

        delta_pi_gm_squared_window, delta_pi_gm_gg = delta_pi_gm_factors(
            self.cosmo,
            z_lens=self.z_lens,
            nz_lens=lens["nz_lens"],
            z_source=self.z_source,
            nz_source=source["nz_source"],
            z_min=lens["z_min"],
            z_max=lens["z_max"],
            z_center=lens["z_center"],
            pi=self.pi,
            gm_window=self.gm_window,
            h_ref=self.h_ref,
        )

        sigma_crit_eff_squared = effective_squared_sigma_crit(
            self.cosmo,
            z_lens=self.z_lens,
            nz_lens=lens["nz_lens"],
            z_source=self.z_source,
            nz_source=source["nz_source"],
            h_ref=self.h_ref,
        )

        shape_noise_amplitude = source_shape_noise * sigma_crit_eff_squared

        if self.pair_weighted_noise:
            pair = (lens_bin_index, source_bin_index)

            if pair not in self._pair_noise_cache:
                geometry = np.zeros_like(self.z_lens)
                positive = self.z_lens > 0.0

                if np.any((~positive) & (lens["nz_lens"] > 0.0)):
                    raise ValueError("Active lens redshifts must be positive.")

                geometry[positive], _ = lens_pair_geometry(
                    self.cosmo,
                    self.z_lens[positive],
                )

                moments = tomographic_source_moments(
                    self.cosmo,
                    self.z_lens,
                    self.source_result,
                    source_bin_index,
                    h_ref=self.h_ref,
                    quadrature_order=self.quadrature_order,
                    assume_perfect_redshifts=self.assume_perfect_redshifts,
                )

                self._pair_noise_cache[pair] = pair_weighted_shape_noise(
                    sigma_e=source["sigma_e"],
                    n_eff_arcmin2=source["n_eff_source_arcmin2"],
                    z_lens=self.z_lens,
                    nz_lens=lens["nz_lens"],
                    geometry=geometry,
                    mean_squared_inverse=moments["mean_squared_inverse"],
                    h_ref=self.h_ref,
                )

            shape_noise_amplitude = self._pair_noise_cache[pair]

        return {
            "pk_gg": lens["pk_gg"],
            "pk_gm": lens["pk_gm"],
            "pk_mm": lens["pk_mm"],
            "volume": lens["volume"],
            "galaxy_bias": lens["galaxy_bias"],
            "sigma_e": source["sigma_e"],
            "n_lens_arcmin2": lens["n_lens_arcmin2"],
            "n_lens_3d": lens["n_lens_3d"],
            "shot_noise": lens["shot_noise"],
            "n_eff_source_arcmin2": source["n_eff_source_arcmin2"],
            "shape_noise": source_shape_noise,
            "shape_noise_amplitude": shape_noise_amplitude,
            "dm_eff": lens["dm_eff"],
            "delta_pi_gg": lens["delta_pi_gg"],
            "delta_pi_gm_squared_window": delta_pi_gm_squared_window,
            "delta_pi_gm_gg": delta_pi_gm_gg,
            "sigma_crit_eff_squared": sigma_crit_eff_squared,
            "z_min": lens["z_min"],
            "z_max": lens["z_max"],
            "z_center": lens["z_center"],
        }

    def hankel_transform(
        self,
        hankel_kwargs: Mapping[str, Any] | None = None,
    ) -> HankelTransform:
        """Return the Hankel transform used for radial covariance projections.

        Args:
            hankel_kwargs: Optional Hankel backend and numerical settings.

        Returns:
            Hankel transform object configured for the covariance Bessel orders.
        """
        kwargs = {} if hankel_kwargs is None else dict(hankel_kwargs)

        kwargs.setdefault("backend", "matrix_zeros")
        kwargs.setdefault("r_min", 0.6)
        kwargs.setdefault("r_max", 110.0)
        kwargs.setdefault("k_min", float(self.k[0]))
        kwargs.setdefault("k_max", float(self.k[-1]))
        kwargs.setdefault("radial_weight_method", "voronoi")
        kwargs["orders"] = tuple(sorted({self.order_gm, self.order_gg, self.order_cross}))
        if kwargs["backend"] == "matrix_direct":
            kwargs.setdefault("n_r", 3000)
            kwargs.setdefault("n_k", 3000)
        elif kwargs["backend"] == "matrix_zeros":
            kwargs.setdefault("n_zeros", 28000)
            kwargs.setdefault("n_zeros_step", 1000)
            kwargs.setdefault("prune_r", 0)
            kwargs.setdefault("verbose", False)
            kwargs.setdefault("max_iterations", 1000)

        return HankelTransform(**kwargs)

    def selected_pairs(
        self,
        bin_pairs: BinPairs | None = None,
    ) -> list[tuple[int, int]]:
        """Return selected pairs using original tomographic bin indices.

        Args:
            bin_pairs: Optional set of ``(lens_bin, source_bin)`` pairs. If
                omitted, the builder's stored bin pairs are used. Requested
                pairs must belong to the builder's selected bin pairs.

        Returns:
            List of integer ``(lens_bin, source_bin)`` pairs.
        """
        if bin_pairs is None:
            return list(self.bin_pairs)

        pairs = [(int(lens_bin), int(source_bin)) for lens_bin, source_bin in bin_pairs]

        for lens_bin, source_bin in pairs:
            validate_bin_pair(lens_bin, source_bin, self.bin_pairs)

        return pairs

    @staticmethod
    def bin_value(
        value: ScalarOrPerBin,
        bin_index: int,
        bin_indices: list[int],
    ) -> float:
        """Return the value associated with one tomographic bin.

        Args:
            value: Shared scalar, mapping keyed by bin labels, or sequence
                ordered by increasing bin label.
            bin_index: Tomographic bin label.
            bin_indices: All bin labels in increasing order.

        Returns:
            Scalar value for the requested bin.

        Raises:
            ValueError: If the bin label or parameter shape is invalid.
        """
        if bin_index not in bin_indices:
            raise ValueError(f"Unknown bin index {bin_index}.")

        if isinstance(value, Mapping):
            if bin_index not in value:
                raise ValueError(f"No parameter value for bin {bin_index}.")

            return float(value[bin_index])

        values = np.asarray(value, dtype=float)

        if values.ndim == 0:
            return float(values)

        if values.ndim != 1 or values.size != len(bin_indices):
            raise ValueError("Expected one parameter value per tomographic bin.")

        return float(values[bin_indices.index(bin_index)])

    def correlation_matrix(self, covariance: FloatArray) -> FloatArray:
        """Return the correlation matrix for a covariance matrix.

        Args:
            covariance: Covariance matrix.

        Returns:
            Correlation matrix with the same shape as ``covariance``.
        """
        return self.hankel.correlation_matrix(covariance)

    def diagonal_error(self, covariance: FloatArray) -> FloatArray:
        """Return one-sigma errors from a covariance matrix.

        Args:
            covariance: Covariance matrix.

        Returns:
            One-dimensional array containing the square root of the covariance
            diagonal.
        """
        return self.hankel.diagonal_error(covariance)
