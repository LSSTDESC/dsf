"""Forecast orchestration for galaxy-galaxy lensing.

Connects tomography, physical models, theoretical data vectors,
and covariance calculations. Fisher and DALI calculations are
delegated to DerivKit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pyccl as ccl
from derivkit import ForecastKit

from dsf.covariance.builder import Covariance
from dsf.data_vector.calculator import DataVector
from dsf.modelling import model as model_module
from dsf.modelling.cosmology import (
    _COSMOLOGY_PARAMETERS,
    make_ccl_cosmology,
)
from dsf.tomography.builder import Tomography
from dsf.utils.converters import resolve_h
from dsf.utils.types import ArrayLike, FloatArray, ScalarOrPerBin
from dsf.utils.validators import (
    validate_forecast_vector_and_covariance,
    validate_parameter_names,
    validate_positive_strictly_increasing_1d_array,
)

__all__ = [
    "Forecast",
]


class Forecast:
    """Prepare and evaluate theoretical Delta Sigma forecasts.

    Supports configured DSF models and custom power spectrum functions.
    Cosmological and physical model parameters are routed by name.

    Tomography, covariance, reference cosmology, and reference units
    remain fixed during parameter variations.

    The forecast currently uses the galaxy-matter Delta Sigma data
    vector and its matching covariance.
    """

    def __init__(
        self,
        *,
        cosmo: ccl.Cosmology,
        model: model_module.Model | None = None,
        pk2d_func: Callable[..., dict[str, ccl.Pk2D]] | None = None,
        theta0: Sequence[float],
        r: ArrayLike,
        rp_bin_edges: ArrayLike,
        area_deg2: float,
        sigma_e: ScalarOrPerBin = 0.26,
        pk2d_kwargs: Mapping[str, Any] | None = None,
        parameter_names: Sequence[str],
        tomography: Tomography | None = None,
        covariance_kwargs: Mapping[str, Any] | None = None,
        data_vector_kwargs: Mapping[str, Any] | None = None,
        verbose: bool = True,
    ) -> None:
        r"""Initialize the forecast configuration.

        Supply exactly one of ``model`` or ``pk2d_func``.

        Args:
            cosmo: Reference CCL cosmology. Cosmological parameters
                selected for the forecast override its corresponding values.
            model: Configured DSF physical model.
            pk2d_func: Custom function returning CCL ``Pk2D`` objects
                with keys ``pk_deltasigma``, ``pk_gm``, and ``pk_gg``.
                The first is the density-weighted galaxy-matter spectrum.
                An optional ``pk_gi`` supplies the galaxy-intrinsic spectrum.
                All spectra must use native CCL units.
            theta0: Fiducial parameter vector defining the expansion point.
            r: Representative projected comoving radii in
                :math:`\mathrm{Mpc}/h_{\rm ref}`.
                Each radius must lie within its corresponding radial bin.
            rp_bin_edges: Projected comoving radial bin edges in
                :math:`\mathrm{Mpc}/h_{\rm ref}`.
                Must contain ``len(r) + 1`` values.
            area_deg2: Survey overlap area in square degrees.
            sigma_e: Per-component source ellipticity dispersion,
                shared or specified per source bin.
            pk2d_kwargs: Fixed keyword arguments for the custom power
                spectrum function. Not supported with ``model``.
            parameter_names: Unique parameter names in the order of
                ``theta0``.
            tomography: Configured lens and source tomography.
                If None, use the default ``Tomography`` configuration.
            covariance_kwargs: Additional covariance builder settings.
                The reference Hubble parameter cannot be overridden.
            data_vector_kwargs: Additional numerical settings for
                ``DataVector``, including spectrum tapering.
            verbose: Whether to print forecast preparation progress.

        Raises:
            ValueError: If the modelling inputs, parameter names,
                radial bins, or configuration options are incompatible.
        """
        self.cosmo = cosmo
        if (model is None) == (pk2d_func is None):
            raise ValueError("Supply exactly one of model or pk2d_func.")

        if model is not None and pk2d_kwargs is not None:
            raise ValueError("Configure fixed physical parameters in Model instead of pk2d_kwargs.")

        self.physical_model = model
        self.pk2d_func = pk2d_func
        self.pk2d_kwargs = dict(pk2d_kwargs or {})
        self.theta0 = np.asarray(theta0, dtype=float)
        self.parameter_names = validate_parameter_names(parameter_names, self.theta0)
        names = set(self.parameter_names)

        if {"Omega_m", "Omega_c"} <= names:
            raise ValueError("Omega_m and Omega_c cannot be varied together.")

        if len(names & {"S8", "sigma8", "A_s"}) > 1:
            raise ValueError("S8, sigma8, and A_s cannot be varied together.")

        if model is not None:
            ambiguous = _COSMOLOGY_PARAMETERS & model.forecastable_parameters

            if ambiguous:
                raise ValueError(
                    f"Ambiguous cosmological and model parameters: {sorted(ambiguous)}."
                )

            model.validate_forecast_parameters(
                names - _COSMOLOGY_PARAMETERS,
            )

        self.r = validate_positive_strictly_increasing_1d_array(r, "r", min_size=1)
        self.rp_bin_edges = validate_positive_strictly_increasing_1d_array(
            rp_bin_edges, "rp_bin_edges"
        )

        if self.rp_bin_edges.size != self.r.size + 1:
            raise ValueError("rp_bin_edges must contain exactly len(r) + 1 values.")

        if np.any(self.r < self.rp_bin_edges[:-1]) or np.any(self.r > self.rp_bin_edges[1:]):
            raise ValueError("Each radius must lie within its corresponding radial bin.")

        self.area_deg2 = float(area_deg2)
        self.sigma_e = sigma_e

        self.verbose = bool(verbose)

        self.tomography = tomography if tomography is not None else Tomography()

        self.covariance_kwargs = dict(covariance_kwargs or {})
        self.data_vector_kwargs = dict(data_vector_kwargs or {})

        reserved = {"model", "pk2d", "pk_gi", "pk2d_func"}
        if reserved & self.data_vector_kwargs.keys():
            raise ValueError("Configure physical models and spectra through Forecast.")

        if "h_ref" in self.covariance_kwargs:
            raise ValueError("Forecast determines h_ref automatically from the fiducial cosmology.")

        self._forecast: dict[str, Any] | None = None

    def _log(self, message: str) -> None:
        """Print a progress message when verbose output is enabled.

        Args:
            message: Progress message.
        """
        if self.verbose:
            print(message)

    def prepare(self, covariance: FloatArray | None = None) -> dict[str, Any]:
        r"""Build and cache the fiducial forecast products.

        Constructs tomography, evaluates the fiducial spectra, and
        prepares the matching data vector and covariance. The reference
        cosmology and :math:`h_{\rm ref}` are determined from ``theta0``.

        Calling this method explicitly refreshes the cached products.

        Args:
            covariance: Precomputed covariance matrix. Must match the
                selected tomographic pair and radial ordering.
                If None, compute the block-diagonal gm covariance.

        Returns:
            Dictionary containing the model callable, fiducial parameters,
            parameter names, covariance, fiducial data vector, tomography,
            covariance builder, calculator, and shared forecast context.

        Raises:
            ValueError: If the supplied covariance or forecast products
                are invalid.
            RuntimeError: If the covariance and data vector pair ordering
                differ.
        """
        self._log("[1/5] Building lens and source tomography...")

        model_inputs = self._model_inputs(self.theta0)
        fiducial_cosmo = model_inputs["cosmo"]
        h_ref = resolve_h(fiducial_cosmo, None)

        tomography = self.tomography.prepare_bins(
            cosmo=fiducial_cosmo,
            area_deg2=self.area_deg2,
            h_ref=h_ref,
        )

        if self.physical_model is not None:
            pk2d_spectra = self.physical_model.tomographic_power_spectra(
                cosmo=fiducial_cosmo,
                tomography=tomography,
                h_ref=h_ref,
                **model_inputs["pk2d_kwargs"],
            )
        else:
            pk2d_spectra = self.pk2d_func(
                cosmo=fiducial_cosmo,
                **model_inputs["pk2d_kwargs"],
            )

        self._log(
            "[1/5] Done: tomography built "
            f"with {len(tomography['bin_pairs'])} selected lens-source pairs."
        )
        self._log(f"Selected bin pairs: {tomography['bin_pairs']}")

        self._log("[2/5] Initializing Delta Sigma covariance builder...")

        cov_builder = Covariance(
            cosmo=fiducial_cosmo,
            tomography=tomography,
            rp_bin_edges=self.rp_bin_edges,
            area_deg2=self.area_deg2,
            sigma_e=self.sigma_e,
            h_ref=h_ref,
            pk_gg=pk2d_spectra["pk_gg"],
            pk_gm=pk2d_spectra["pk_gm"],
            **self.covariance_kwargs,
        )

        self._log("[2/5] Done: covariance builder initialized.")

        data_pairs = [
            (int(lens_bin), int(source_bin)) for lens_bin, source_bin in tomography["bin_pairs"]
        ]

        if covariance is None:
            self._log("[3/5] Computing gm block-diagonal covariance...")

            cov_pairs, cov = cov_builder.gm_block_diagonal(bin_pairs=data_pairs)
            cov_pairs = list(cov_pairs)
            cov = np.asarray(cov, dtype=float)

            if list(cov_pairs) != data_pairs:
                raise RuntimeError(
                    "Covariance bin-pair ordering does not match the data-vector "
                    "bin-pair ordering. The data vector and covariance must use the "
                    "same selected lens-source pairs in the same order."
                )

            self._log(f"[3/5] Done: covariance computed with shape {np.shape(cov)}.")
        else:
            self._log("[3/5] Reusing supplied covariance matrix...")

            cov = np.asarray(covariance, dtype=float)
            cov_pairs = data_pairs

            if cov.ndim != 2:
                raise ValueError(
                    f"Supplied covariance must be a 2D matrix, but got shape {cov.shape}."
                )

            if cov.shape[0] != cov.shape[1]:
                raise ValueError(f"Supplied covariance must be square, but got shape {cov.shape}.")

            if not np.all(np.isfinite(cov)):
                raise ValueError("Supplied covariance contains non-finite values.")

            self._log(f"[3/5] Done: supplied covariance has shape {np.shape(cov)}.")

        self._log("[4/5] Preparing shared forecast context...")

        context = {
            "cosmo": fiducial_cosmo,
            "h_ref": h_ref,
            "r": self.r,
            "rp_bin_edges": self.rp_bin_edges,
            "tomography": tomography,
            "covariance_builder": cov_builder,
            "cov_pairs": list(cov_pairs),
            "covariance_kind": "gm",
            "observable": "delta_sigma",
        }

        self._log("[4/5] Done: forecast context prepared.")

        self._log(
            "[5/5] Computing fiducial Delta Sigma data vector in selected lens-source pair order..."
        )

        if self.physical_model is not None:
            calculator = DataVector(
                model=self.physical_model,
                **self.data_vector_kwargs,
            )
            evaluation_kwargs = {
                "spectra": pk2d_spectra,
                **model_inputs["pk2d_kwargs"],
            }
        else:
            calculator = DataVector(
                pk2d=pk2d_spectra["pk_deltasigma"],
                pk_gi=pk2d_spectra.get("pk_gi"),
                **self.data_vector_kwargs,
            )
            evaluation_kwargs = {}

        context["calculator"] = calculator

        data_vector = calculator.stacked_delta_sigma(
            r=self.r,
            tomography=tomography,
            cosmo=fiducial_cosmo,
            reference_cosmo=fiducial_cosmo,
            h_ref=h_ref,
            **evaluation_kwargs,
        )
        data_vector, cov = validate_forecast_vector_and_covariance(data_vector, cov)

        self._log(f"[5/5] Done: fiducial data vector computed with length {len(data_vector)}.")

        forecast: dict[str, Any] = {
            **context,
            "lens_result": tomography["lens_result"],
            "source_result": tomography["source_result"],
            "bin_pairs": list(tomography["bin_pairs"]),
            "lens_bin_centers": tomography["lens_bin_centers"],
            "source_bin_centers": tomography["source_bin_centers"],
            "lens_shape_stats": tomography["lens_shape_stats"],
            "source_shape_stats": tomography["source_shape_stats"],
            "model": self.model,
            "theta0": self.theta0,
            "parameter_names": self.parameter_names,
            "cov": cov,
            "data_vector": data_vector,
            "fiducial_data_vector": data_vector,
            "lens_population_stats": tomography["lens_population_stats"],
            "source_population_stats": tomography["source_population_stats"],
            "context": context,
        }

        self._forecast = forecast

        self._log("Forecast preparation complete.")

        return forecast

    def forecast(self, covariance: FloatArray | None = None) -> dict[str, Any]:
        """Return cached forecast products, preparing them if needed.

        Args:
            covariance: Precomputed covariance matrix to use during
                initial forecast preparation.

        Returns:
            Cached forecast products.

        Raises:
            RuntimeError: If a covariance is supplied after forecast
                products have already been cached.
        """
        if self._forecast is not None:
            if covariance is not None:
                raise RuntimeError(
                    "A forecast is already cached. Create a new "
                    "Forecast instance before supplying a new "
                    "covariance matrix."
                )
            return self._forecast

        return self.prepare(covariance=covariance)

    def model(
        self,
        theta: ArrayLike,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> FloatArray:
        r"""Evaluate the theoretical data vector at a parameter vector.

        Cosmological and physical model parameters are varied while
        tomography, covariance, reference cosmology, and reference
        units remain fixed.

        Args:
            theta: Parameter vector in the configured parameter order.
            context: Forecast context. If None, use the cached context.

        Returns:
            Stacked Delta Sigma data vector in
            :math:`h_{\rm ref} M_\odot/\mathrm{pc}^2`, ordered by
            tomographic pair with radii varying within each pair.
        """
        theta_arr = np.asarray(theta, dtype=float)

        if context is None:
            context = self.context()

        model_inputs = self._model_inputs(theta_arr)

        cosmo = model_inputs["cosmo"]
        pk2d_kwargs = model_inputs["pk2d_kwargs"]

        if self.physical_model is not None:
            calculator = DataVector(
                model=self.physical_model,
                **self.data_vector_kwargs,
            )
            evaluation_kwargs = pk2d_kwargs
        else:
            spectra = self.pk2d_func(cosmo=cosmo, **pk2d_kwargs)
            calculator = DataVector(
                pk2d=spectra["pk_deltasigma"],
                pk_gi=spectra.get("pk_gi"),
                **self.data_vector_kwargs,
            )
            evaluation_kwargs = {}

        return calculator.stacked_delta_sigma(
            r=self.r,
            tomography=context["tomography"],
            cosmo=cosmo,
            reference_cosmo=context["cosmo"],
            h_ref=context["h_ref"],
            **evaluation_kwargs,
        )

    def context(self) -> dict[str, Any]:
        """Return a shallow copy of the cached forecast context.

        Returns:
            Dictionary containing tomography, reference cosmology,
            reference Hubble parameter, radial grids, covariance builder,
            calculator, and observable metadata.
        """
        return dict(self.forecast()["context"])

    def forecast_inputs(
        self,
    ) -> tuple[Callable[[ArrayLike], FloatArray], FloatArray, FloatArray]:
        """Return the inputs required by derivative-based forecast tools.

        Uses cached forecast products when available.

        Returns:
            Model callable, fiducial parameter vector, and covariance matrix.
        """
        forecast = self.forecast()
        return forecast["model"], forecast["theta0"], forecast["cov"]

    def forecastkit(self) -> ForecastKit:
        """Initialize a DerivKit ForecastKit with the forecast inputs.

        Returns:
            ForecastKit configured with the model callable, fiducial
            parameter vector, and fixed covariance matrix.
        """
        model, theta0, cov = self.forecast_inputs()
        return ForecastKit(function=model, theta0=theta0, cov=cov)

    def fisher(self) -> FloatArray:
        """Compute the Fisher matrix using DerivKit defaults.

        Returns:
            Fisher information matrix in the configured parameter order.
        """
        return self.forecastkit().fisher()

    def dali(self) -> dict[str, FloatArray]:
        """Compute the DALI tensors using DerivKit defaults.

        Returns:
            Dictionary of DALI tensors in the configured parameter order.
        """
        return self.forecastkit().dali()

    def _model_inputs(
        self,
        theta: FloatArray,
    ) -> dict[str, Any]:
        """Route forecast parameters to the cosmology and physical model.

        Cosmological parameters are passed to the CCL cosmology builder.
        Remaining parameters override the physical model keyword arguments.

        Args:
            theta: Parameter vector in the configured parameter order.

        Returns:
            Dictionary containing the CCL cosmology and power spectrum
            keyword arguments.
        """
        theta = np.asarray(theta, dtype=float)
        validate_parameter_names(
            self.parameter_names,
            theta,
            theta0_name="theta",
        )

        cosmology_parameters = {}
        model_parameters = dict(self.pk2d_kwargs)

        for name, value in zip(self.parameter_names, theta, strict=True):
            if name in _COSMOLOGY_PARAMETERS:
                cosmology_parameters[name] = float(value)
            else:
                model_parameters[name] = float(value)

        cosmo = self.cosmo

        if cosmology_parameters:
            cosmo = make_ccl_cosmology(
                self.cosmo,
                **cosmology_parameters,
            )

        return {
            "cosmo": cosmo,
            "pk2d_kwargs": model_parameters,
        }
