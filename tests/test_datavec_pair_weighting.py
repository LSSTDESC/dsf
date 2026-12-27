"""Tests for the theoretical pair-weighted data vector."""

import numpy as np
import pyccl as ccl
import pytest
from binny.binning import photoz_probability_density
from binny.tomography.core import build_tomography
from scipy.integrate import trapezoid

from dsf import DataVector, Model, Projection, Tomography
from dsf.data_vector import calculator as calculator_module
from dsf.hankel.transform import HankelTransform
from dsf.lensing.sigma_crit import _sigma_crit_inverse_grid


@pytest.fixture(scope="module")
def cosmo():
    """Return the reference cosmology."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )


@pytest.fixture(scope="module")
def tomography():
    """Return theoretical lens and source populations."""
    zl = np.linspace(0.2, 0.8, 51)
    zs = np.linspace(0.8, 2.5, 171)

    lens = build_tomography(
        zl,
        np.exp(-zl),
        edges=[0.2, 0.8],
        method="specz",
        include_metadata=True,
    )

    source = build_tomography(
        zs,
        np.exp(-zs),
        edges=[0.8, 1.4, 2.5],
        method="specz",
        include_metadata=True,
    )

    return {
        "lens_result": lens,
        "source_result": source,
        "bin_pairs": [(0, 0), (0, 1)],
    }


@pytest.fixture
def calculator(monkeypatch, cosmo):
    """Return a calculator with an analytic gravitational profile."""
    pk2d = cosmo.get_linear_power()

    calculator = DataVector(pk2d=pk2d)

    def profile(self, profile, r, a, cosmo, h_ref):
        """Return an analytic redshift-dependent surface density."""
        return 100.0 / (a * r)

    monkeypatch.setattr(
        DataVector,
        "_delta_sigma_from_profile",
        profile,
    )

    return calculator


def test_source_dependent_profiles(cosmo, tomography, calculator):
    """Tests that distinct source populations produce distinct observables."""
    r = np.array([1.0, 2.0, 5.0])

    result = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    ).reshape(2, r.size)

    assert np.all(np.isfinite(result))
    assert not np.allclose(result[0], result[1])


def test_direct_gravitational_integral(cosmo, tomography, calculator):
    """Tests that the stacked observable agrees with direct integration."""
    r = np.array([1.0, 2.0, 5.0])

    lens = tomography["lens_result"]
    source = tomography["source_result"]

    zl = lens.z
    zs = source.z

    a = 1.0 / (1.0 + zl)

    dm = ccl.comoving_angular_distance(cosmo, a)

    q = _sigma_crit_inverse_grid(
        cosmo,
        zl,
        zs,
        h_ref=cosmo["h"],
    )

    profiles = 100.0 / (a[:, None] * r[None, :])

    expected = []

    for lens_bin, source_bin in tomography["bin_pairs"]:
        nz_source = source.bins[source_bin]

        second_moment = trapezoid(
            q**2 * nz_source[None, :],
            x=zs,
            axis=1,
        ) / trapezoid(nz_source, x=zs)

        weights = lens.bins[lens_bin] * second_moment / dm**2

        block = trapezoid(
            weights[:, None] * profiles,
            x=zl,
            axis=0,
        ) / trapezoid(weights, x=zl)

        expected.append(block)

    result = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    )

    np.testing.assert_allclose(
        result,
        np.concatenate(expected),
        rtol=1.0e-12,
        atol=0.0,
    )


def test_pair_ordering(cosmo, tomography, calculator):
    """Tests that the stacked observable preserves lens-source pair ordering."""
    r = np.array([1.0, 2.0, 5.0])

    original = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    ).reshape(2, r.size)

    tomography = {**tomography, "bin_pairs": [(0, 1), (0, 0)]}

    reordered = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    ).reshape(2, r.size)

    np.testing.assert_allclose(
        reordered,
        original[::-1],
        rtol=1.0e-12,
        atol=0.0,
    )


def test_reference_cosmology(cosmo, tomography, calculator):
    """Tests that the observable depends on the reference cosmology."""
    varied = ccl.Cosmology(
        Omega_c=0.35,
        Omega_b=0.05,
        h=0.75,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )

    r = np.array([1.0, 2.0, 5.0])

    fixed = calculator.stacked_delta_sigma(
        r,
        tomography,
        varied,
        reference_cosmo=cosmo,
    )

    varying = calculator.stacked_delta_sigma(
        r,
        tomography,
        varied,
        reference_cosmo=varied,
        h_ref=cosmo["h"],
    )

    assert not np.allclose(fixed, varying)


def test_projection_reuse(
    cosmo,
    tomography,
    calculator,
    monkeypatch,
):
    """Tests that gravitational profiles are shared across source bins."""
    calls = []

    def profile(self, profile, r, a, cosmo, h_ref):
        """Return a constant gravitational surface density."""
        calls.append(a)
        return np.full_like(r, 100.0)

    monkeypatch.setattr(
        DataVector,
        "_delta_sigma_from_profile",
        profile,
    )

    r = np.array([1.0, 2.0, 5.0])

    result = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    )

    lens = tomography["lens_result"]
    expected_calls = np.count_nonzero(lens.bins[0] > 0.0)

    assert len(calls) == expected_calls

    np.testing.assert_allclose(
        result,
        100.0,
        rtol=1.0e-12,
        atol=0.0,
    )


def test_default_survey_tomography(cosmo, calculator):
    """Tests that default survey tomography produces a finite observable."""
    tomography = Tomography().prepare_bins()

    r = np.array([1.0, 2.0, 5.0])

    result = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    )

    assert result.shape == (len(tomography["bin_pairs"]) * r.size,)

    assert np.all(np.isfinite(result))


def test_empty_bin_pairs(cosmo, tomography, calculator):
    """Tests that an empty lens-source pair selection is rejected."""
    tomography = {**tomography, "bin_pairs": []}

    with pytest.raises(ValueError, match="No lens-source bin pairs"):
        calculator.stacked_delta_sigma(
            np.array([1.0, 2.0]),
            tomography,
            cosmo,
        )


@pytest.fixture(scope="module")
def photoz_tomography(tomography):
    """Return overlapping theoretical lens and source populations."""
    zs = np.linspace(0.1, 2.5, 241)

    source = build_tomography(
        zs,
        zs**2 * np.exp(-3.0 * zs),
        edges=[0.5, 1.0, 2.5],
        method="photoz",
        params={
            "scatter_scale": 0.1,
            "mean_offset": 0.0,
        },
        include_metadata=True,
    )

    return {
        **tomography,
        "source_result": source,
    }


@pytest.mark.parametrize("prebuilt", [False, True])
def test_calculator_reuses_hankel_backend(cosmo, photoz_tomography, monkeypatch, prebuilt):
    """Check that single-redshift, lens-bin, and stacked projections share a transform."""
    config = {"backend": "matrix_direct", "n_r": 64, "n_k": 128}
    hankel = HankelTransform(**config, k_min=1e-3, k_max=30.0) if prebuilt else config
    pk2d = cosmo.get_linear_power()
    calc = DataVector(pk2d=pk2d, pk_gi=pk2d, hankel=hankel)
    projections = []

    def record_projection(**kwargs):
        """Record each projection built by the calculator."""
        projection = Projection(**kwargs)
        projections.append(projection)
        return projection

    monkeypatch.setattr(calculator_module, "Projection", record_projection)

    k = np.geomspace(1e-3, 30.0, 128)
    r = np.array([1.0, 2.0, 5.0])
    calc.delta_sigma(r, 0.7, cosmo, k=k)
    narrower_k = np.geomspace(1e-2, 10.0, 64)
    calc.delta_sigma_lens_bin(r, (np.array([0.2, 0.5, 0.8]), np.ones(3)), cosmo, k=narrower_k)
    calc.stacked_delta_sigma(r, photoz_tomography, cosmo, k=k)

    assert len(projections) == 4
    assert all(projection.hankel is calc.hankel for projection in projections)
    assert calc.hankel.backend_name == "matrix_direct"
    assert calc.hankel.backend.n_r == 64
    np.testing.assert_array_equal(calc.hankel.backend.k[2][[0, -1]], k[[0, -1]])
    sampling_k = projections[1].k
    inside = (sampling_k >= narrower_k[0]) & (sampling_k <= narrower_k[-1])
    np.testing.assert_array_equal(sampling_k[inside], narrower_k)
    if prebuilt:
        assert calc.hankel is hankel


@pytest.mark.parametrize("amplitude", [-2.0, -1.0, 0.0, 1.0, 2.0])
def test_intrinsic_observable_amplitude(
    cosmo,
    photoz_tomography,
    calculator,
    monkeypatch,
    amplitude,
):
    """Tests that the tomographic IA response scales linearly with amplitude."""
    r = np.array([1.0, 2.0, 5.0])
    pk2d = cosmo.get_linear_power()

    baseline = calculator.stacked_delta_sigma(
        r,
        photoz_tomography,
        cosmo,
    )

    ia_calculator = DataVector(
        pk2d=pk2d,
        pk_gi=pk2d,
    )

    def intrinsic(self, cosmo, r, a, *, h_ref=None):
        """Return a controlled negative projected IA correlation."""
        return -10.0 / (a * r)

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        intrinsic,
    )

    reference = ia_calculator.stacked_delta_sigma(
        r,
        photoz_tomography,
        cosmo,
    )

    response = reference - baseline

    assert np.all(response < 0.0)

    def scaled_intrinsic(self, cosmo, r, a, *, h_ref=None):
        """Return the amplitude-scaled projected IA correlation."""
        return -10.0 * amplitude / (a * r)

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        scaled_intrinsic,
    )

    actual = ia_calculator.stacked_delta_sigma(
        r,
        photoz_tomography,
        cosmo,
    )

    np.testing.assert_allclose(
        actual - baseline,
        amplitude * response,
        rtol=1e-10,
        atol=1e-12,
    )


def test_intrinsic_observable_perfect_redshifts(
    cosmo,
    tomography,
    calculator,
    monkeypatch,
):
    """Tests that perfect source redshifts recover the gravitational observable."""
    r = np.array([1.0, 2.0, 5.0])
    pk2d = cosmo.get_linear_power()

    def unexpected_projection(self, *args, **kwargs):
        """Reject unnecessary IA projections."""
        pytest.fail("IA projection should not be evaluated.")

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        unexpected_projection,
    )

    baseline = calculator.stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    )

    actual = DataVector(
        pk2d=pk2d,
        pk_gi=pk2d,
    ).stacked_delta_sigma(
        r,
        tomography,
        cosmo,
    )

    np.testing.assert_array_equal(actual, baseline)


def test_intrinsic_observable_source_dependence(
    cosmo,
    photoz_tomography,
    calculator,
    monkeypatch,
):
    """Tests that distinct source populations have distinct IA contamination."""
    r = np.array([1.0, 2.0, 5.0])
    pk2d = cosmo.get_linear_power()

    def intrinsic(self, cosmo, r, a, *, h_ref=None):
        """Return a controlled projected IA correlation."""
        return -10.0 / (a * r)

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        intrinsic,
    )

    baseline = calculator.stacked_delta_sigma(
        r,
        photoz_tomography,
        cosmo,
    )

    actual = DataVector(
        pk2d=pk2d,
        pk_gi=pk2d,
    ).stacked_delta_sigma(
        r,
        photoz_tomography,
        cosmo,
    )

    response = (actual - baseline).reshape(2, r.size)

    assert np.all(response < 0.0)
    assert not np.allclose(response[0], response[1])


def test_intrinsic_projection_reuse(
    cosmo,
    photoz_tomography,
    calculator,
    monkeypatch,
):
    """Tests that IA projections are shared across source bins."""
    calls = []
    pk2d = cosmo.get_linear_power()

    def intrinsic(self, cosmo, r, a, *, h_ref=None):
        """Record each projected IA correlation evaluation."""
        calls.append(a)
        return -10.0 / (a * r)

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        intrinsic,
    )

    DataVector(
        pk2d=pk2d,
        pk_gi=pk2d,
    ).stacked_delta_sigma(
        np.array([1.0, 2.0, 5.0]),
        photoz_tomography,
        cosmo,
    )

    assert len(calls) > 0
    assert len(calls) == len(set(calls))


@pytest.mark.parametrize("vary_cosmology", [False, True])
def test_direct_intrinsic_observable_integral(
    cosmo,
    photoz_tomography,
    calculator,
    monkeypatch,
    vary_cosmology,
):
    """Tests that the combined observable agrees with independent integration."""
    evaluated = cosmo

    if vary_cosmology:
        evaluated = ccl.Cosmology(
            Omega_c=0.35,
            Omega_b=0.05,
            h=0.75,
            n_s=0.96,
            sigma8=0.8,
            transfer_function="eisenstein_hu",
        )

    h_ref = cosmo["h"]
    r = np.array([1.0, 2.0, 5.0])

    lens = photoz_tomography["lens_result"]
    source = photoz_tomography["source_result"]

    zl = lens.z
    zs = source.z
    a = 1.0 / (1.0 + zl)

    dm_ref = ccl.comoving_angular_distance(cosmo, a)
    dm_true = ccl.comoving_angular_distance(evaluated, a)

    radii = r[None, :] * (dm_true / dm_ref)[:, None]

    gravitational = 100.0 / (a[:, None] * radii)
    projected_intrinsic = -10.0 / (a[:, None] * radii)

    expansion = (
        100000.0
        * evaluated["h"]
        * ccl.h_over_h0(evaluated, a)
        / ccl.physical_constants.CLIGHT
        / h_ref
    )

    intrinsic = expansion[:, None] * projected_intrinsic

    q_true = _sigma_crit_inverse_grid(
        evaluated,
        zl,
        zs,
        h_ref=h_ref,
    )

    expected = []

    for lens_bin, source_bin in photoz_tomography["bin_pairs"]:
        edges = [0.5, 1.0, 2.5]
        lower = edges[source_bin]
        upper = edges[source_bin + 1]

        first = np.zeros((zl.size, zs.size))
        second = np.zeros_like(first)
        diagonal = np.zeros_like(zl)

        for index, redshift in enumerate(zl):
            if redshift >= upper:
                continue

            zph = np.linspace(
                max(lower, redshift),
                upper,
                2001,
            )

            probability = photoz_probability_density(
                zs[:, None],
                zph[None, :],
                scatter_scale=0.1,
                mean_offset=0.0,
            )

            q_obs = _sigma_crit_inverse_grid(
                cosmo,
                np.array([redshift]),
                zph,
                h_ref=h_ref,
            )[0]

            first[index] = trapezoid(
                probability * q_obs[None, :],
                x=zph,
                axis=1,
            )

            second[index] = trapezoid(
                probability * q_obs[None, :] ** 2,
                x=zph,
                axis=1,
            )

            diagonal_probability = photoz_probability_density(
                redshift,
                zph,
                scatter_scale=0.1,
                mean_offset=0.0,
            )

            diagonal[index] = trapezoid(
                diagonal_probability * q_obs,
                x=zph,
            )

        mixed = trapezoid(
            source.nz[None, :] * first * q_true,
            x=zs,
            axis=1,
        )

        squared = trapezoid(
            source.nz[None, :] * second,
            x=zs,
            axis=1,
        )

        intrinsic_kernel = np.interp(zl, zs, source.nz) * diagonal

        geometry = lens.bins[lens_bin] / dm_ref**2

        numerator = trapezoid(
            geometry[:, None]
            * (mixed[:, None] * gravitational + intrinsic_kernel[:, None] * intrinsic),
            x=zl,
            axis=0,
        )

        denominator = trapezoid(
            geometry * squared,
            x=zl,
        )

        expected.append(numerator / denominator)

    def intrinsic_profile(self, cosmo, r, a, *, h_ref=None):
        """Return a controlled projected intrinsic correlation."""
        return -10.0 / (a * r)

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        intrinsic_profile,
    )

    pk2d = evaluated.get_linear_power()

    actual = DataVector(
        pk2d=pk2d,
        pk_gi=pk2d,
    ).stacked_delta_sigma(
        r,
        photoz_tomography,
        evaluated,
        reference_cosmo=cosmo,
        h_ref=h_ref,
    )

    np.testing.assert_allclose(
        actual,
        np.concatenate(expected),
        rtol=1e-5,
        atol=0.0,
    )


@pytest.fixture(scope="module")
def physical_model():
    """Return a physical HOD model with intrinsic alignments."""
    return Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
        intrinsic_alignments={"A_IA": 1.0},
    )


def test_tomographic_intrinsic_projection_reuse(
    cosmo,
    photoz_tomography,
    physical_model,
    monkeypatch,
):
    """Tests that independent source-bin amplitudes reuse the unit IA projection."""
    calls = []

    def intrinsic(self, cosmo, r, a, *, h_ref=None):
        """Record each projected IA correlation evaluation."""
        calls.append(a)
        return -10.0 / (a * r)

    monkeypatch.setattr(
        Projection,
        "projected_galaxy_intrinsic",
        intrinsic,
    )

    result = DataVector(model=physical_model).stacked_delta_sigma(
        np.array([1.0, 2.0, 5.0]),
        photoz_tomography,
        cosmo,
        k=np.geomspace(1e-4, 1e2, 4096),
        A_IA=[1.0, 2.0],
    )

    assert np.all(np.isfinite(result))
    assert len(calls) > 0
    assert len(calls) == len(set(calls))


@pytest.fixture(scope="module")
def magnification_model():
    """Provide a physical model with lens magnification enabled."""
    return Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
        magnification={"alpha_lens": 2.0},
    )


def test_neutral_magnification_skips_projection(
    cosmo,
    photoz_tomography,
    magnification_model,
    monkeypatch,
):
    """Tests that neutral magnification requires no angular spectrum calculation."""

    def unexpected_projection(*args, **kwargs):
        """Reject unnecessary magnification projections."""
        pytest.fail("Neutral magnification must not require a projection.")

    monkeypatch.setattr(
        "dsf.data_vector.calculator.magnification_shear",
        unexpected_projection,
    )

    result = DataVector(model=magnification_model).stacked_delta_sigma(
        np.array([1.0, 2.0, 5.0, 10.0]),
        photoz_tomography,
        cosmo,
        k=np.geomspace(1e-4, 1e2, 4096),
        alpha_lens=1.0,
    )

    assert np.all(np.isfinite(result))


@pytest.fixture(scope="module")
def overlapping_lens_tomography(photoz_tomography):
    """Provide two theoretical lens populations with overlapping support."""
    z = np.linspace(0.2, 0.8, 51)

    lens_result = build_tomography(
        z,
        np.exp(-z),
        edges=[0.2, 0.5, 0.8],
        method="photoz",
        params={
            "scatter_scale": 0.05,
            "mean_offset": 0.0,
        },
    )

    return {
        **photoz_tomography,
        "lens_result": lens_result,
        "bin_pairs": [(0, 0), (1, 0), (0, 1), (1, 1)],
    }


def test_tomographic_magnification_projection_reuse(
    cosmo,
    overlapping_lens_tomography,
    magnification_model,
    monkeypatch,
):
    """Tests that lens populations reuse unit magnification projections."""
    calls = []

    def shear(cosmo, *, theta, z_lens, nz_source, **kwargs):
        """Record the lens plane and weighted source population."""
        calls.append(
            (
                float(np.mean(z_lens)),
                nz_source.tobytes(),
            )
        )
        return np.full_like(theta, 1e-5)

    monkeypatch.setattr(
        "dsf.data_vector.calculator.magnification_shear",
        shear,
    )

    result = DataVector(model=magnification_model).stacked_delta_sigma(
        np.array([1.0, 2.0, 5.0]),
        overlapping_lens_tomography,
        cosmo,
        k=np.geomspace(1e-4, 1e2, 4096),
        alpha_lens=[1.5, 2.0],
    )

    assert np.all(np.isfinite(result))
    assert len(calls) > 0
    assert len(calls) == len(set(calls))


def test_precomputed_tomographic_spectra_equivalence(
    cosmo,
    photoz_tomography,
    physical_model,
    monkeypatch,
):
    """Tests that precomputed spectra preserve the tomographic observable."""
    from unittest.mock import Mock

    calculator = DataVector(model=physical_model)

    source_indices = list(photoz_tomography["source_result"].bin_indices)

    parameters = {
        f"A_IA_{source_indices[0]}": 1.5,
        f"A_IA_{source_indices[1]}": -0.5,
    }

    kwargs = {
        "r": np.array([1.0, 2.0, 5.0, 10.0]),
        "tomography": photoz_tomography,
        "cosmo": cosmo,
        "reference_cosmo": cosmo,
        "h_ref": cosmo["h"],
        "k": np.geomspace(1e-4, 1e2, 4096),
    }

    original_power_spectra = physical_model.power_spectra

    spectrum_evaluator = Mock(wraps=original_power_spectra)

    monkeypatch.setattr(
        physical_model,
        "power_spectra",
        spectrum_evaluator,
    )

    expected = calculator.stacked_delta_sigma(
        **kwargs,
        **parameters,
    )

    assert spectrum_evaluator.call_count == 1

    spectra = physical_model.tomographic_power_spectra(
        cosmo=cosmo,
        tomography=photoz_tomography,
        h_ref=cosmo["h"],
        **parameters,
    )

    assert spectrum_evaluator.call_count == 2
    assert "pk_gi" in spectra

    original_spectra = dict(spectra)

    actual = calculator.stacked_delta_sigma(
        **kwargs,
        spectra=spectra,
        **parameters,
    )

    assert spectrum_evaluator.call_count == 2

    assert actual.shape == expected.shape
    assert np.all(np.isfinite(actual))

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=0.0,
    )

    assert spectra.keys() == original_spectra.keys()

    for name in spectra:
        assert spectra[name] is original_spectra[name]

    repeated = calculator.stacked_delta_sigma(
        **kwargs,
        **parameters,
    )

    assert spectrum_evaluator.call_count == 3

    np.testing.assert_allclose(
        repeated,
        expected,
        rtol=1e-12,
        atol=0.0,
    )
