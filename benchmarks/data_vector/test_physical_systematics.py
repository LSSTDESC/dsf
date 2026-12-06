"""Tests for the theoretical pair-weighted data vector."""

import numpy as np
import pyccl as ccl
import pytest
from binny.tomography.core import build_tomography

from dsf import DataVector, Model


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


@pytest.fixture(scope="module")
def physical_model():
    """Return a physical HOD model with intrinsic alignments."""
    return Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
        intrinsic_alignments={"A_IA": 1.0},
    )


@pytest.fixture(scope="module")
def physical_spectra(cosmo, physical_model):
    """Return physical spectra for several intrinsic alignment amplitudes."""
    return {
        amplitude: physical_model.power_spectra(
            cosmo,
            A_IA=amplitude,
        )
        for amplitude in (-1.0, 0.0, 1.0, 2.0)
    }


@pytest.fixture(scope="module")
def physical_observables(cosmo, photoz_tomography, physical_spectra):
    """Return theoretical observables without mocked projections."""
    r = np.array([1.0, 2.0, 5.0, 10.0])
    k = np.geomspace(1e-4, 1e2, 4096)

    return {
        amplitude: DataVector(
            pk2d=spectra["pk_deltasigma"],
            pk_gi=spectra.get("pk_gi"),
        ).stacked_delta_sigma(
            r,
            photoz_tomography,
            cosmo,
            k=k,
        )
        for amplitude, spectra in physical_spectra.items()
    }


def test_physical_intrinsic_observable_finite(physical_observables):
    """Tests that the physical HOD and NLA observables are finite."""
    for observable in physical_observables.values():
        assert observable.shape == (8,)
        assert np.all(np.isfinite(observable))

    assert np.all(physical_observables[0.0] > 0.0)


def test_physical_intrinsic_observable_nonzero(physical_observables):
    """Tests that physical intrinsic alignments modify the observable."""
    baseline = physical_observables[0.0]
    response = physical_observables[1.0] - baseline

    assert not np.allclose(response, 0.0)
    assert np.any(response < 0.0)


def test_physical_intrinsic_observable_sign(physical_observables):
    """Tests that reversing the NLA amplitude reverses the observable response."""
    baseline = physical_observables[0.0]

    np.testing.assert_allclose(
        physical_observables[-1.0] - baseline,
        -(physical_observables[1.0] - baseline),
        rtol=1e-6,
        atol=1e-10,
    )


def test_physical_intrinsic_observable_linearity(physical_observables):
    """Tests that the physical observable responds linearly to the NLA amplitude."""
    baseline = physical_observables[0.0]

    np.testing.assert_allclose(
        physical_observables[2.0] - baseline,
        2.0 * (physical_observables[1.0] - baseline),
        rtol=1e-6,
        atol=1e-10,
    )


def test_physical_intrinsic_observable_perfect_redshifts(
    cosmo,
    tomography,
    physical_spectra,
):
    """Tests that physical Limber IA vanishes for perfect source redshifts."""
    r = np.array([1.0, 2.0, 5.0, 10.0])
    k = np.geomspace(1e-4, 1e2, 4096)

    spectra = physical_spectra[1.0]

    baseline = DataVector(
        pk2d=spectra["pk_deltasigma"],
    ).stacked_delta_sigma(
        r,
        tomography,
        cosmo,
        k=k,
    )

    actual = DataVector(
        pk2d=spectra["pk_deltasigma"],
        pk_gi=spectra["pk_gi"],
    ).stacked_delta_sigma(
        r,
        tomography,
        cosmo,
        k=k,
    )

    np.testing.assert_array_equal(actual, baseline)


def test_physical_model_observable_consistency(
    cosmo,
    photoz_tomography,
    physical_model,
    physical_observables,
):
    """Tests that model-based and precomputed spectra give identical observables."""
    actual = DataVector(
        model=physical_model,
    ).stacked_delta_sigma(
        np.array([1.0, 2.0, 5.0, 10.0]),
        photoz_tomography,
        cosmo,
        k=np.geomspace(1e-4, 1e2, 4096),
        A_IA=1.0,
    )

    np.testing.assert_allclose(
        actual,
        physical_observables[1.0],
        rtol=1e-10,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "amplitude, expected_amplitudes",
    [
        (0.0, [0.0, 0.0]),
        (2.0, [2.0, 2.0]),
        ([1.0, 0.0], [1.0, 0.0]),
        ([0.0, 1.0], [0.0, 1.0]),
        ([-1.0, 2.0], [-1.0, 2.0]),
        ({0: 2.0, 1: -1.0}, [2.0, -1.0]),
        (
            {
                0: ([0.0, 2.5], [2.0, 2.0]),
                1: ([0.0, 2.5], [-1.0, -1.0]),
            },
            [2.0, -1.0],
        ),
    ],
)
def test_physical_tomographic_intrinsic_amplitudes(
    cosmo,
    photoz_tomography,
    physical_model,
    physical_observables,
    amplitude,
    expected_amplitudes,
):
    """Tests that source bins respond independently to their configured IA amplitudes."""
    r = np.array([1.0, 2.0, 5.0, 10.0])
    k = np.geomspace(1e-4, 1e2, 4096)

    baseline = physical_observables[0.0].reshape(2, r.size)
    unit = physical_observables[1.0].reshape(2, r.size)

    actual = (
        DataVector(model=physical_model)
        .stacked_delta_sigma(
            r,
            photoz_tomography,
            cosmo,
            k=k,
            A_IA=amplitude,
        )
        .reshape(2, r.size)
    )

    expected = baseline + np.asarray(expected_amplitudes)[:, None] * (unit - baseline)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-8,
        atol=1e-10,
    )

    for index, value in enumerate(expected_amplitudes):
        if value == 0.0:
            np.testing.assert_allclose(
                actual[index],
                baseline[index],
                rtol=1e-12,
                atol=0.0,
            )


def test_physical_tomographic_intrinsic_redshift_evolution(
    cosmo,
    photoz_tomography,
    physical_model,
):
    """Tests that evolving per-bin IA agrees with independently constructed spectra."""
    r = np.array([1.0, 2.0, 5.0, 10.0])
    k = np.geomspace(1e-4, 1e2, 4096)

    amplitudes = {
        0: ([0.0, 1.5], [0.5, 2.0]),
        1: ([0.0, 1.5], [2.0, 0.5]),
    }

    actual = (
        DataVector(model=physical_model)
        .stacked_delta_sigma(
            r,
            photoz_tomography,
            cosmo,
            k=k,
            A_IA=amplitudes,
        )
        .reshape(2, r.size)
    )

    expected = []

    for lens_bin, source_bin in photoz_tomography["bin_pairs"]:
        spectra = physical_model.power_spectra(
            cosmo,
            A_IA=amplitudes[source_bin],
        )

        selected = {
            **photoz_tomography,
            "bin_pairs": [(lens_bin, source_bin)],
        }

        block = DataVector(
            pk2d=spectra["pk_deltasigma"],
            pk_gi=spectra["pk_gi"],
        ).stacked_delta_sigma(
            r,
            selected,
            cosmo,
            k=k,
        )

        expected.append(block)

    np.testing.assert_allclose(
        actual,
        np.asarray(expected),
        rtol=1e-4,
        atol=1e-10,
    )


@pytest.fixture(scope="module")
def magnification_model():
    """Provide a physical model with lens magnification enabled."""
    return Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
        magnification={"alpha_lens": 2.0},
    )


@pytest.fixture(scope="module")
def magnification_observables(cosmo, photoz_tomography, magnification_model):
    """Provide theoretical observables with neutral and nonzero magnification."""
    r = np.array([1.0, 2.0, 5.0, 10.0])
    k = np.geomspace(1e-4, 1e2, 4096)

    calculator = DataVector(model=magnification_model)

    return {
        alpha: calculator.stacked_delta_sigma(
            r,
            photoz_tomography,
            cosmo,
            k=k,
            alpha_lens=alpha,
        )
        for alpha in (0.0, 1.0, 1.5, 2.0)
    }


def test_physical_magnification_finite(magnification_observables):
    """Tests that physical magnification produces finite nonzero corrections."""
    baseline = magnification_observables[1.0]
    correction = magnification_observables[2.0] - baseline

    assert np.all(np.isfinite(correction))
    assert np.any(correction != 0.0)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, 2.0])
def test_physical_magnification_linearity(magnification_observables, alpha):
    """Tests that the magnification correction scales with the number-count slope."""
    baseline = magnification_observables[1.0]
    unit = magnification_observables[2.0] - baseline

    np.testing.assert_allclose(
        magnification_observables[alpha] - baseline,
        (alpha - 1.0) * unit,
        rtol=1e-8,
        atol=1e-10,
    )


def test_physical_magnification_neutral(
    cosmo,
    photoz_tomography,
    magnification_observables,
):
    """Tests that neutral magnification reproduces the gravitational observable."""
    model = Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
    )

    expected = DataVector(model=model).stacked_delta_sigma(
        np.array([1.0, 2.0, 5.0, 10.0]),
        photoz_tomography,
        cosmo,
        k=np.geomspace(1e-4, 1e2, 4096),
    )

    np.testing.assert_allclose(
        magnification_observables[1.0],
        expected,
        rtol=1e-12,
        atol=0.0,
    )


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


@pytest.fixture(scope="module")
def tomographic_magnification_observables(
    cosmo,
    overlapping_lens_tomography,
    magnification_model,
):
    """Provide neutral and unit magnification for two lens populations."""
    calculator = DataVector(model=magnification_model)

    return {
        alpha: calculator.stacked_delta_sigma(
            np.array([1.0, 2.0, 5.0, 10.0]),
            overlapping_lens_tomography,
            cosmo,
            k=np.geomspace(1e-4, 1e2, 4096),
            alpha_lens=alpha,
        ).reshape(4, 4)
        for alpha in (1.0, 2.0)
    }


@pytest.mark.parametrize(
    ("slope", "response"),
    [
        ([1.0, 2.0], [0.0, 1.0]),
        ([2.0, 1.0], [1.0, 0.0]),
        ([0.0, 3.0], [-1.0, 2.0]),
        ({0: 1.5, 1: 0.0}, [0.5, -1.0]),
        (
            {
                0: ([0.0, 2.0], [2.0, 2.0]),
                1: ([0.0, 2.0], [0.0, 0.0]),
            },
            [1.0, -1.0],
        ),
    ],
)
def test_tomographic_magnification_slopes(
    cosmo,
    overlapping_lens_tomography,
    magnification_model,
    tomographic_magnification_observables,
    slope,
    response,
):
    """Tests that lens bins respond independently to magnification slopes."""
    baseline = tomographic_magnification_observables[1.0]
    unit = tomographic_magnification_observables[2.0] - baseline

    actual = (
        DataVector(model=magnification_model)
        .stacked_delta_sigma(
            np.array([1.0, 2.0, 5.0, 10.0]),
            overlapping_lens_tomography,
            cosmo,
            k=np.geomspace(1e-4, 1e2, 4096),
            alpha_lens=slope,
        )
        .reshape(4, 4)
    )

    factors = np.asarray([response[i] for i, _ in overlapping_lens_tomography["bin_pairs"]])

    np.testing.assert_allclose(
        actual - baseline,
        factors[:, None] * unit,
        rtol=1e-8,
        atol=1e-10,
    )


@pytest.fixture(scope="module")
def combined_systematics_model():
    """Provide a physical model with intrinsic alignments and magnification."""
    return Model(
        k_array=np.geomspace(1e-4, 1e2, 256),
        a_array=np.linspace(0.4, 1.0, 32),
        intrinsic_alignments={"A_IA": 1.0},
        magnification={"alpha_lens": 2.0},
    )


@pytest.fixture(scope="module")
def combined_systematics_observables(
    cosmo,
    photoz_tomography,
    combined_systematics_model,
):
    """Provide theoretical observables for independent systematic amplitudes."""
    calculator = DataVector(model=combined_systematics_model)

    return {
        (alpha, amplitude): calculator.stacked_delta_sigma(
            np.array([1.0, 2.0, 5.0, 10.0]),
            photoz_tomography,
            cosmo,
            k=np.geomspace(1e-4, 1e2, 4096),
            alpha_lens=alpha,
            A_IA=amplitude,
        )
        for alpha, amplitude in (
            (1.0, 0.0),
            (1.0, 1.0),
            (2.0, 0.0),
            (2.0, 1.0),
            (0.0, 2.0),
            (1.5, -1.0),
            (2.0, 2.0),
        )
    }


def test_combined_systematics_components(combined_systematics_observables):
    """Tests that all four physical lensing contributions are finite and nonzero."""
    values = combined_systematics_observables

    gg = values[1.0, 0.0]
    gi = values[1.0, 1.0] - gg
    mg = values[2.0, 0.0] - gg
    mi = values[2.0, 1.0] - gg - gi - mg

    for component in (gg, gi, mg, mi):
        assert np.all(np.isfinite(component))
        assert np.any(component != 0.0)


@pytest.mark.parametrize(
    ("alpha", "amplitude"),
    [
        (0.0, 2.0),
        (1.5, -1.0),
        (2.0, 2.0),
    ],
)
def test_combined_systematics_response(
    combined_systematics_observables,
    alpha,
    amplitude,
):
    """Tests that the combined observable preserves the physical amplitude response."""
    values = combined_systematics_observables

    gg = values[1.0, 0.0]
    gi = values[1.0, 1.0] - gg
    mg = values[2.0, 0.0] - gg
    mi = values[2.0, 1.0] - gg - gi - mg

    expected = gg + amplitude * gi + (alpha - 1.0) * mg + (alpha - 1.0) * amplitude * mi

    np.testing.assert_allclose(
        values[alpha, amplitude] - gg,
        expected - gg,
        rtol=1e-4,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "amplitudes",
    [
        [0.0, 1.0],
        [1.0, 0.0],
        [-1.0, 2.0],
        {0: 2.0, 1: -1.0},
    ],
)
def test_combined_tomographic_intrinsic_response(
    cosmo,
    photoz_tomography,
    combined_systematics_model,
    combined_systematics_observables,
    amplitudes,
):
    """Tests that source-bin IA remains independent with magnification enabled."""
    values = combined_systematics_observables

    baseline = values[2.0, 0.0].reshape(2, 4)
    unit = values[2.0, 1.0].reshape(2, 4) - baseline

    actual = (
        DataVector(
            model=combined_systematics_model,
        )
        .stacked_delta_sigma(
            np.array([1.0, 2.0, 5.0, 10.0]),
            photoz_tomography,
            cosmo,
            k=np.geomspace(1e-4, 1e2, 4096),
            alpha_lens=2.0,
            A_IA=amplitudes,
        )
        .reshape(2, 4)
    )

    factors = np.asarray([amplitudes[0], amplitudes[1]])

    np.testing.assert_allclose(
        actual - baseline,
        factors[:, None] * unit,
        rtol=1e-4,
        atol=1e-10,
    )
