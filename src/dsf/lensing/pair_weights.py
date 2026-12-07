"""Theoretical lens-source pair weighting for galaxy-galaxy lensing."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pyccl as ccl
from binny.binning import (
    photoz_assignment_probability,
    photoz_probability_density,
)
from binny.tomography.core import Tomography as BinnyTomography
from numpy.polynomial.legendre import leggauss
from scipy.integrate import trapezoid

from dsf.lensing.sigma_crit import _sigma_crit_inverse_grid
from dsf.utils.types import FloatArray

__all__ = [
    "lens_pair_geometry",
    "pair_weighted_delta_sigma",
    "source_lensing_moments",
    "tomographic_source_moments",
]


def _component_moments(
    cosmo: ccl.Cosmology,
    z_lens: FloatArray,
    z_source: FloatArray,
    bin_min: float,
    bin_max: float,
    *,
    scatter_scale: float,
    mean_offset: float,
    mean_scale: float,
    h_ref: float,
    quadrature_order: int,
) -> tuple[FloatArray, FloatArray]:
    r"""Compute conditional lensing moments for one photo-z component.

    Integrates the estimated inverse critical surface density and
    its square over the selected photometric redshift interval.
    Zero scatter is treated as deterministic redshift assignment.

    Args:
        cosmo: Reference cosmology.
        z_lens: Lens redshift grid.
        z_source: True source redshift grid.
        bin_min: Lower photometric redshift edge.
        bin_max: Upper photometric redshift edge.
        scatter_scale: Scatter divided by one plus true redshift.
        mean_offset: Offset subtracted from the scaled true redshift.
        mean_scale: Multiplicative scaling of true redshift.
        h_ref: Reference Hubble parameter defining the units.
        quadrature_order: Gauss-Legendre quadrature order.

    Returns:
        First and second conditional moments, with shape
        ``(n_lens, n_source)``, in
        :math:`\mathrm{pc}^2/(h_{\rm ref}M_\odot)` and its square.
        Both moments include the bin selection probability.
    """
    mean = mean_scale * z_source - mean_offset

    if scatter_scale == 0.0:
        selected = (mean >= bin_min) & (mean < bin_max) & (mean >= 0.0)

        q = _sigma_crit_inverse_grid(
            cosmo,
            z_lens,
            np.maximum(mean, 0.0),
            h_ref=h_ref,
        )

        first = q * selected[None, :]
        second = q**2 * selected[None, :]

        return first, second

    sigma = np.maximum(
        scatter_scale * (1.0 + z_source),
        1.0e-10,
    )

    nodes, weights = leggauss(quadrature_order)

    first = np.zeros((z_lens.size, z_source.size))
    second = np.zeros_like(first)

    upper = np.minimum(
        (bin_max - mean) / sigma,
        10.0,
    )

    for i, zl in enumerate(z_lens):
        if zl == 0.0:
            continue

        lower = np.maximum(
            (max(bin_min, zl) - mean) / sigma,
            -10.0,
        )

        valid = upper > lower

        if not np.any(valid):
            continue

        half_width = 0.5 * (upper[valid] - lower[valid])

        midpoint = 0.5 * (upper[valid] + lower[valid])

        x = midpoint[:, None] + half_width[:, None] * nodes[None, :]

        z_ph = mean[valid, None] + sigma[valid, None] * x

        probability = photoz_probability_density(
            z_source[valid, None],
            z_ph,
            scatter_scale,
            mean_offset,
            mean_scale=mean_scale,
        )

        integration_weights = (
            probability * sigma[valid, None] * half_width[:, None] * weights[None, :]
        )

        q = _sigma_crit_inverse_grid(
            cosmo,
            np.asarray([zl]),
            z_ph.ravel(),
            h_ref=h_ref,
        ).reshape(z_ph.shape)

        first[i, valid] = np.sum(
            integration_weights * q,
            axis=1,
        )

        second[i, valid] = np.sum(
            integration_weights * q**2,
            axis=1,
        )

    return first, second


def source_lensing_moments(
    cosmo: ccl.Cosmology,
    z_lens: FloatArray,
    z_source: FloatArray,
    nz_source: FloatArray,
    *,
    photoz_edges: tuple[float, float],
    photoz_params: Mapping[str, float | None],
    reference_cosmo: ccl.Cosmology | None = None,
    h_ref: float | None = None,
    quadrature_order: int = 32,
) -> dict[str, FloatArray | float]:
    r"""Compute theoretical lensing moments for a selected source population.

    Estimated inverse critical surface densities use photometric
    redshifts and the reference cosmology. True inverse critical
    surface densities use true redshifts and the evaluated cosmology.

    Conditional moments are integrated over the photometric bin
    using the Binny photo-z model, including outliers.

    Args:
        cosmo: Evaluated cosmology.
        z_lens: Nonnegative lens redshifts.
        z_source: Nonnegative, strictly increasing true source redshifts.
        nz_source: Parent source distribution evaluated on ``z_source``.
        photoz_edges: Lower and upper photometric redshift edges.
        photoz_params: Scalar Binny photo-z parameters for the bin.
        reference_cosmo: Cosmology defining estimated lensing weights.
            If None, use ``cosmo``.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the reference cosmology's h.
        quadrature_order: Gauss-Legendre quadrature order.

    Returns:
        Dictionary containing:

        - ``conditional_inverse``: Conditional first moment.
        - ``conditional_squared_inverse``: Conditional second moment.
        - ``weighted_source``: Parent source distribution weighted
          by the conditional first moment and divided by the
          selected population normalization.
        - ``mean_inverse``: Population average of the first moment.
        - ``mean_squared_inverse``: Population average of the second moment.
        - ``mean_mixed_inverse``: Population average of the product
          of estimated and true inverse critical surface densities.
        - ``intrinsic_kernel``: Limber intrinsic alignment kernel,
          evaluated at equal true lens and source redshifts.
        - ``normalization``: Integrated selected source population.

        Conditional moments and ``weighted_source`` have shape
        ``(n_lens, n_source)``. Population averages and the intrinsic
        alignment kernel have shape ``(n_lens,)``.

        First moments are in
        :math:`\mathrm{pc}^2/(h_{\rm ref}M_\odot)`.
        Second and mixed moments have squared units.
        The weighted source distribution and intrinsic alignment
        kernel carry an additional inverse redshift factor.

    Raises:
        ValueError: If the redshift grids, source distribution,
            bin edges, photo-z parameters, quadrature order,
            or population normalization are invalid.
    """
    z_lens = np.asarray(z_lens, dtype=float)
    z_source = np.asarray(z_source, dtype=float)
    nz_source = np.asarray(nz_source, dtype=float)

    if z_lens.ndim != 1 or z_lens.size == 0:
        raise ValueError("z_lens must be a nonempty 1D array.")

    if z_source.ndim != 1 or z_source.size < 2:
        raise ValueError("z_source must be a 1D array with at least two points.")

    if nz_source.shape != z_source.shape:
        raise ValueError("nz_source and z_source must have the same shape.")

    for name, values in (
        ("z_lens", z_lens),
        ("z_source", z_source),
        ("nz_source", nz_source),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite values.")

        if np.any(values < 0.0):
            raise ValueError(f"{name} must be nonnegative.")

    if np.any(np.diff(z_source) <= 0.0):
        raise ValueError("z_source must be strictly increasing.")

    edges = np.asarray(photoz_edges, dtype=float)

    if edges.shape != (2,) or not np.all(np.isfinite(edges)) or edges[0] >= edges[1]:
        raise ValueError("photoz_edges must contain two increasing finite values.")

    if (
        not isinstance(quadrature_order, (int, np.integer))
        or isinstance(quadrature_order, bool)
        or quadrature_order < 2
    ):
        raise ValueError("quadrature_order must be an integer of at least two.")

    bin_min, bin_max = edges

    reference_cosmo = cosmo if reference_cosmo is None else reference_cosmo

    if h_ref is None:
        h_ref = float(reference_cosmo["h"])

    params = dict(photoz_params)

    selection = photoz_assignment_probability(
        z_source,
        bin_min,
        bin_max,
        **params,
    )

    normalization = trapezoid(
        nz_source * selection,
        x=z_source,
    )

    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("The selected source population has zero or invalid normalization.")

    outlier_frac = float(params.get("outlier_frac", 0.0))

    components = (
        (
            1.0 - outlier_frac,
            params["scatter_scale"],
            params["mean_offset"],
            params.get("mean_scale", 1.0),
        ),
        (
            outlier_frac,
            params.get("outlier_scatter_scale"),
            params.get("outlier_mean_offset", 0.0),
            params.get("outlier_mean_scale", 1.0),
        ),
    )

    first = np.zeros((z_lens.size, z_source.size))
    second = np.zeros_like(first)

    for fraction, scatter, offset, scale in components:
        if fraction == 0.0:
            continue

        component_first, component_second = _component_moments(
            reference_cosmo,
            z_lens,
            z_source,
            bin_min,
            bin_max,
            scatter_scale=scatter,
            mean_offset=offset,
            mean_scale=scale,
            h_ref=h_ref,
            quadrature_order=quadrature_order,
        )

        first += fraction * component_first
        second += fraction * component_second

    intrinsic_inverse = np.zeros_like(z_lens)

    source_at_lens = np.interp(
        z_lens,
        z_source,
        nz_source,
        left=0.0,
        right=0.0,
    )

    active = (source_at_lens > 0.0) & (z_lens > 0.0)

    for fraction, scatter, offset, scale in components:
        if fraction == 0.0:
            continue

        if scatter == 0.0 and offset == 0.0 and scale == 1.0:
            continue

        for index in np.flatnonzero(active):
            redshift = z_lens[index : index + 1]

            diagonal, _ = _component_moments(
                reference_cosmo,
                redshift,
                redshift,
                bin_min,
                bin_max,
                scatter_scale=scatter,
                mean_offset=offset,
                mean_scale=scale,
                h_ref=h_ref,
                quadrature_order=quadrature_order,
            )

            intrinsic_inverse[index] += fraction * diagonal[0, 0]

    intrinsic_kernel = source_at_lens * intrinsic_inverse / normalization

    q_true = _sigma_crit_inverse_grid(
        cosmo,
        z_lens,
        z_source,
        h_ref=h_ref,
    )

    weighted_source = first * nz_source[None, :] / normalization

    mean_inverse = trapezoid(
        weighted_source,
        x=z_source,
        axis=1,
    )

    mean_squared_inverse = (
        trapezoid(
            second * nz_source[None, :],
            x=z_source,
            axis=1,
        )
        / normalization
    )

    mean_mixed_inverse = (
        trapezoid(
            first * q_true * nz_source[None, :],
            x=z_source,
            axis=1,
        )
        / normalization
    )

    return {
        "conditional_inverse": first,
        "weighted_source": weighted_source,
        "conditional_squared_inverse": second,
        "mean_inverse": mean_inverse,
        "mean_squared_inverse": mean_squared_inverse,
        "mean_mixed_inverse": mean_mixed_inverse,
        "intrinsic_kernel": intrinsic_kernel,
        "normalization": float(normalization),
    }


def tomographic_source_moments(
    cosmo: ccl.Cosmology,
    z_lens: FloatArray,
    source_result: BinnyTomography,
    source_bin: int,
    *,
    reference_cosmo: ccl.Cosmology | None = None,
    h_ref: float | None = None,
    quadrature_order: int = 32,
    assume_perfect_redshifts: bool = False,
) -> dict[str, FloatArray | float]:
    """Compute lensing moments for a Binny tomographic source population.

    Uses conditional photo-z information when available.
    Spectroscopic bins use true source redshifts for lensing weights.

    Args:
        cosmo: Evaluated cosmology.
        z_lens: Lens redshift grid.
        source_result: Binny source tomography.
        source_bin: Original source bin index.
        reference_cosmo: Cosmology defining estimated lensing weights.
            If None, use ``cosmo``.
        h_ref: Reference Hubble parameter defining the units.
            If None, use the reference cosmology's h.
        quadrature_order: Gauss-Legendre quadrature order.
        assume_perfect_redshifts: Use true source redshifts for
            lensing weights while preserving the selected population.

    Returns:
        Lensing moments and population normalization as described
        in :func:`source_lensing_moments`.

    Raises:
        ValueError: If the source bin or photo-z parameters are
            invalid, or conditional photo-z information is unavailable
            without the perfect redshift approximation.
    """
    source_bin = int(source_bin)
    indices = list(source_result.bin_indices)

    if source_bin not in indices:
        raise ValueError(f"Unknown source bin: {source_bin}.")

    metadata = source_result.metadata
    inputs = metadata.get("inputs", {})
    method = inputs.get("method", metadata.get("kind"))

    z_source = np.asarray(source_result.z, dtype=float)

    if method == "photoz" and not assume_perfect_redshifts:
        edges = np.asarray(
            metadata["bins"]["bin_edges"],
            dtype=float,
        )

        position = indices.index(source_bin)
        params = {}

        for name, value in inputs["params"].items():
            if value is None:
                params[name] = None
                continue

            values = np.asarray(value)

            if values.ndim == 0:
                params[name] = values.item()
            elif values.shape == (len(indices),):
                params[name] = values[position].item()
            else:
                raise ValueError(f"Invalid per-bin photo-z parameter: {name}.")

        return source_lensing_moments(
            cosmo,
            z_lens,
            z_source,
            source_result.nz,
            photoz_edges=(
                edges[position],
                edges[position + 1],
            ),
            photoz_params=params,
            reference_cosmo=reference_cosmo,
            h_ref=h_ref,
            quadrature_order=quadrature_order,
        )

    if method != "specz" and not assume_perfect_redshifts:
        raise ValueError(
            "The source tomography does not provide a conditional "
            "photo-z model. Set assume_perfect_redshifts=True "
            "only when that approximation is appropriate."
        )

    return source_lensing_moments(
        cosmo,
        z_lens,
        z_source,
        source_result.bins[source_bin],
        photoz_edges=(
            float(z_source[0]),
            np.nextafter(float(z_source[-1]), np.inf),
        ),
        photoz_params={
            "scatter_scale": 0.0,
            "mean_offset": 0.0,
        },
        reference_cosmo=reference_cosmo,
        h_ref=h_ref,
        quadrature_order=quadrature_order,
    )


def lens_pair_geometry(
    cosmo: ccl.Cosmology,
    z_lens: FloatArray,
    *,
    reference_cosmo: ccl.Cosmology | None = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Compute geometric factors for lens-source pair weighting.

    Uses CCL transverse comoving distances to determine the
    reference angular area factor and radial remapping.

    Args:
        cosmo: Evaluated cosmology.
        z_lens: Strictly positive lens redshifts.
        reference_cosmo: Cosmology defining reference projected radii.
            If None, use ``cosmo``.

    Returns:
        Reference angular area factor
        :math:`D_{M,\rm ref}^{-2}` in :math:`\mathrm{Mpc}^{-2}`
        and dimensionless radial remapping factor
        :math:`D_{M,\rm true}/D_{M,\rm ref}`.

    Raises:
        ValueError: If lens redshifts or transverse comoving
            distances are invalid.
    """
    z_lens = np.asarray(z_lens, dtype=float)

    if (
        z_lens.ndim != 1
        or z_lens.size == 0
        or not np.all(np.isfinite(z_lens))
        or np.any(z_lens <= 0.0)
    ):
        raise ValueError("z_lens must be a nonempty array of positive redshifts.")

    reference_cosmo = cosmo if reference_cosmo is None else reference_cosmo

    a = 1.0 / (1.0 + z_lens)

    dm_ref = np.asarray(
        ccl.comoving_angular_distance(reference_cosmo, a),
        dtype=float,
    )

    dm_true = np.asarray(
        ccl.comoving_angular_distance(cosmo, a),
        dtype=float,
    )

    if (
        not np.all(np.isfinite(dm_ref))
        or not np.all(np.isfinite(dm_true))
        or np.any(dm_ref <= 0.0)
        or np.any(dm_true <= 0.0)
    ):
        raise ValueError("Invalid transverse comoving distances.")

    return 1.0 / dm_ref**2, dm_true / dm_ref


def pair_weighted_delta_sigma(
    z_lens: FloatArray,
    nz_lens: FloatArray,
    delta_sigma: FloatArray,
    geometry: FloatArray,
    moments: Mapping[str, FloatArray | float],
    *,
    intrinsic: FloatArray | None = None,
    magnification: FloatArray | None = None,
) -> FloatArray:
    r"""Compute the expected pair-weighted excess surface density.

    The theoretical observable is

    .. math::

        \Delta\Sigma_{ij}(R) =
        \frac{
            \int \mathrm{d}z_l\,n_{l,i}G_{\rm ref}
            \left[
                M_{G,j}\Delta\Sigma_{\rm gm}
                + M_{I,j}\mathcal{I}
                + \mathcal{M}_j
            \right]
        }{
            \int \mathrm{d}z_l\,n_{l,i}G_{\rm ref}M_{2,j}
        }.

    Here :math:`M_G` and :math:`M_2` are the mixed and second
    inverse critical surface density moments, and :math:`M_I`
    is the intrinsic alignment kernel. The magnification term
    is already integrated over the weighted source distribution.

    Args:
        z_lens: Strictly increasing lens redshift integration grid.
        nz_lens: Lens redshift distribution.
        delta_sigma: Gravitational excess surface density evaluated
            at true projected comoving radii, in
            :math:`h_{\rm ref}M_\odot/\mathrm{pc}^2`.
        geometry: Reference angular area factors in
            :math:`\mathrm{Mpc}^{-2}`.
        moments: Source moments from :func:`source_lensing_moments`.
        intrinsic: Dimensionless intrinsic alignment profile,
            including the conversion
            :math:`\mathcal{I}=H(z_l)w_{gI}/(c h_{\rm ref})`.
            If None, omit intrinsic alignments.
        magnification: Source integrated magnification contribution
            in :math:`\mathrm{pc}^2/(h_{\rm ref}M_\odot)`.
            If None, omit magnification.

    Returns:
        Excess surface density at each projected radius in
        :math:`h_{\rm ref}M_\odot/\mathrm{pc}^2`.

    Raises:
        ValueError: If the integration inputs are invalid or the
            total pair weight is not finite and positive.
        FloatingPointError: If the result contains nonfinite values.

    Notes:
        All profile arrays have shape ``(n_lens, n_radii)``.
        Intrinsic alignments vanish for exact source redshifts
        under the adopted Limber weighting.
    """
    z_lens = np.asarray(z_lens, dtype=float)
    nz_lens = np.asarray(nz_lens, dtype=float)
    delta_sigma = np.asarray(delta_sigma, dtype=float)
    geometry = np.asarray(geometry, dtype=float)

    mixed = np.asarray(
        moments["mean_mixed_inverse"],
        dtype=float,
    )

    squared = np.asarray(
        moments["mean_squared_inverse"],
        dtype=float,
    )

    if (
        z_lens.ndim != 1
        or z_lens.size < 2
        or not np.all(np.isfinite(z_lens))
        or np.any(z_lens < 0.0)
        or np.any(np.diff(z_lens) <= 0.0)
    ):
        raise ValueError("Invalid lens-redshift integration grid.")

    for name, values in (
        ("nz_lens", nz_lens),
        ("geometry", geometry),
        ("mean_mixed_inverse", mixed),
        ("mean_squared_inverse", squared),
    ):
        if values.shape != z_lens.shape or not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(f"Invalid {name}.")

    if (
        delta_sigma.ndim != 2
        or delta_sigma.shape[0] != z_lens.size
        or delta_sigma.shape[1] == 0
        or not np.all(np.isfinite(delta_sigma))
    ):
        raise ValueError("Invalid Delta Sigma profile array.")

    if intrinsic is not None:
        intrinsic = np.asarray(intrinsic, dtype=float)
        intrinsic_kernel = np.asarray(
            moments["intrinsic_kernel"],
            dtype=float,
        )

        if intrinsic.shape != delta_sigma.shape or not np.all(np.isfinite(intrinsic)):
            raise ValueError("Invalid intrinsic alignment profile array.")

        if (
            intrinsic_kernel.shape != z_lens.shape
            or not np.all(np.isfinite(intrinsic_kernel))
            or np.any(intrinsic_kernel < 0.0)
        ):
            raise ValueError("Invalid intrinsic alignment kernel.")

    if magnification is not None:
        magnification = np.asarray(magnification, dtype=float)

        if magnification.shape != delta_sigma.shape or not np.all(np.isfinite(magnification)):
            raise ValueError("Invalid magnification profile array.")

    numerator_weights = nz_lens * geometry * mixed
    denominator_weights = nz_lens * geometry * squared

    denominator = trapezoid(
        denominator_weights,
        x=z_lens,
    )

    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("The lens-source pair has zero or invalid total weight.")

    numerator = trapezoid(
        numerator_weights[:, None] * delta_sigma,
        x=z_lens,
        axis=0,
    )

    if intrinsic is not None:
        intrinsic_weights = nz_lens * geometry * intrinsic_kernel

        numerator += trapezoid(
            intrinsic_weights[:, None] * intrinsic,
            x=z_lens,
            axis=0,
        )

    if magnification is not None:
        numerator += trapezoid(
            (nz_lens * geometry)[:, None] * magnification,
            x=z_lens,
            axis=0,
        )

    result = numerator / denominator

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Non-finite pair-weighted Delta Sigma.")

    return result
