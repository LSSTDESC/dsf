"""Unit tests for ``dsf.data_vector.calculator``."""

import numpy as np
import pyccl as ccl
import pytest
from binny.tomography.core import Tomography as BinnyTomography

from dsf.data_vector import calculator
from dsf.data_vector.calculator import (
    DataVector,
    stellar_point_mass_delta_sigma,
)
from dsf.hankel import levin
from dsf.lensing.sigma_crit import _sigma_crit_inverse_grid


class DummyProfile:
    """Small stand-in for the standalone Delta Sigma projection."""

    def __init__(self, pk2d, **kwargs):
        """Store the projection inputs."""
        self.pk2d = pk2d
        self.hankel = kwargs.get("hankel")
        self.kwargs = kwargs
        self.calls = []

    def delta_sigma(self, cosmo, r, a, *, h_ref=None):
        """Return a deterministic excess surface density."""
        self.calls.append((cosmo, np.asarray(r, dtype=float), a, h_ref))
        h_ref = cosmo["h"] if h_ref is None else h_ref
        return a * np.full_like(np.asarray(r, dtype=float), 2.0) / h_ref


class NonFiniteProfile:
    """Small projection backend that returns non-finite values."""

    def delta_sigma(self, cosmo, r, a, *, h_ref=None):
        """Return one non-finite excess surface density value."""
        values = np.ones_like(np.asarray(r, dtype=float))
        values[1] = np.nan
        return values


class DummyPk2DFunction:
    """Small callable stand-in for a Pk2D factory."""

    def __init__(self):
        """Initialize an empty call log."""
        self.calls = []

    def __call__(self, **kwargs):
        """Record inputs and return a dummy Pk2D object."""
        self.calls.append(kwargs)
        return {"pk2d_kwargs": kwargs}


@pytest.fixture
def patch_delta_sigma(monkeypatch):
    """Patch the standalone Delta Sigma projection with a lightweight fake."""
    monkeypatch.setattr(calculator, "Projection", DummyProfile)


@pytest.fixture(scope="module")
def stacking_cosmo():
    """Return the cosmology for tomographic stacking tests."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )


@pytest.fixture
def stacking_sources():
    """Return theoretical source populations with exact redshifts."""
    z = np.linspace(2.1, 3.5, 141)

    near = np.exp(-0.5 * ((z - 2.4) / 0.15) ** 2)
    far = np.exp(-0.5 * ((z - 3.1) / 0.15) ** 2)

    return BinnyTomography(
        z=z,
        nz=near + far,
        bins={
            0: near,
            1: far,
            2: near,
            4: far,
            5: near,
        },
        metadata={"kind": "specz"},
    )


def _expected_stacked_profile(
    cosmo,
    z,
    nz,
    source_result,
    source_bin,
):
    """Calculate the expected pair-weighted analytic profile.

    Args:
        cosmo: Cosmology defining the lensing geometry.
        z: Lens redshifts.
        nz: Lens redshift distribution.
        source_result: Theoretical source tomography.
        source_bin: Selected source bin index.

    Returns:
        Pair-weighted excess surface density.
    """
    a = 1.0 / (1.0 + z)
    dm = ccl.comoving_angular_distance(cosmo, a)

    q = _sigma_crit_inverse_grid(
        cosmo,
        z,
        source_result.z,
        h_ref=cosmo["h"],
    )

    nz_source = source_result.bins[source_bin]

    second_moment = np.trapezoid(
        q**2 * nz_source[None, :],
        x=source_result.z,
        axis=1,
    ) / np.trapezoid(nz_source, x=source_result.z)

    weights = np.zeros_like(z)
    positive = z > 0.0

    weights[positive] = nz[positive] * second_moment[positive] / dm[positive] ** 2

    profile = 2.0 * a / cosmo["h"]

    return np.trapezoid(weights * profile, x=z) / np.trapezoid(weights, x=z)


def test_delta_sigma_calculator_stores_pk2d_function():
    """Tests that the calculator stores the supplied Pk2D factory."""
    pk2d_func = DummyPk2DFunction()

    calculator = DataVector(pk2d_func=pk2d_func)

    assert calculator.pk2d_func is pk2d_func


def test_delta_sigma_from_profile_preserves_projection_units():
    """Tests that the calculator preserves the projection output units."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())
    profile = DummyProfile(pk2d=None)

    r = np.array([1.0, 2.0, 4.0])
    result = calculator._delta_sigma_from_profile(
        profile=profile,
        r=r,
        a=0.5,
        cosmo={"h": 1.0},
        h_ref=1.0,
    )

    expected = np.full_like(r, 0.5 * 2.0)

    np.testing.assert_allclose(result, expected)


def test_delta_sigma_from_profile_forwards_projection_arguments():
    """Tests that cosmology, radii, and scale factor reach the projection."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())
    profile = DummyProfile(pk2d=None)

    r = np.array([1.0, 2.0])
    calculator._delta_sigma_from_profile(
        profile=profile,
        r=r,
        a=0.75,
        cosmo={"h": 1.0},
        h_ref=1.0,
    )

    called_cosmo, called_r, called_a, called_h_ref = profile.calls[-1]

    assert called_cosmo == {"h": 1.0}
    np.testing.assert_allclose(called_r, r)
    assert called_a == 0.75
    assert called_h_ref == 1.0


@pytest.mark.parametrize("a", [-0.1, 0.0, 1.1])
def test_delta_sigma_from_profile_rejects_invalid_scale_factor(a):
    """Tests that invalid scale factors are rejected."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    with pytest.raises(ValueError):
        calculator._delta_sigma_from_profile(
            profile=DummyProfile(pk2d=None),
            r=np.array([1.0, 2.0]),
            a=a,
            cosmo={"h": 1.0},
            h_ref=1.0,
        )


def test_delta_sigma_from_profile_rejects_non_finite_values():
    """Tests that non-finite Delta Sigma values raise an error."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    with pytest.raises(FloatingPointError, match="Non-finite Delta Sigma values"):
        calculator._delta_sigma_from_profile(
            profile=NonFiniteProfile(),
            r=np.array([1.0, 2.0, 3.0]),
            a=0.5,
            cosmo={"h": 1.0},
            h_ref=1.0,
        )


def test_delta_sigma_validates_radius_and_uses_generated_profile(patch_delta_sigma):
    """Tests that single-redshift Delta Sigma validates radii and uses a profile."""
    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    result = calculator.delta_sigma(
        r=np.array([1.0, 2.0, 3.0]),
        a=0.5,
        cosmo={"h": 1.0},
        pk2d_kwargs={"tag": "abc"},
    )

    np.testing.assert_allclose(result, np.ones(3))
    assert pk2d_func.calls == [{"cosmo": {"h": 1.0}, "tag": "abc"}]


@pytest.mark.parametrize(
    "r",
    [
        np.array([0.0, 1.0]),
        np.array([-1.0, 1.0]),
        np.array([[1.0, 2.0]]),
    ],
)
def test_delta_sigma_rejects_invalid_radius_arrays(patch_delta_sigma, r):
    """Tests that single-redshift Delta Sigma rejects invalid radial arrays."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    with pytest.raises(ValueError):
        calculator.delta_sigma(
            r=r,
            a=0.5,
            cosmo={"h": 1.0},
        )


def test_delta_sigma_lens_bin_averages_over_redshift_distribution(
    patch_delta_sigma,
):
    """Tests that lens-bin Delta Sigma averages over the redshift distribution."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 1.0, 2.0])
    nz = np.array([1.0, 1.0, 1.0])

    result = calculator.delta_sigma_lens_bin(
        r=r,
        lens_dndz=(z, nz),
        cosmo={"h": 1.0},
    )

    a = 1.0 / (1.0 + z)
    expected = np.full(r.size, np.trapezoid(a * 2.0, z) / np.trapezoid(nz, z))

    np.testing.assert_allclose(result, expected)


def test_delta_sigma_lens_bin_applies_redshift_window(patch_delta_sigma):
    """Tests that lens-bin Delta Sigma applies redshift window limits."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.5, 1.0, 1.5])
    nz = np.ones_like(z)

    result = calculator.delta_sigma_lens_bin(
        r=r,
        lens_dndz=(z, nz),
        cosmo={"h": 1.0},
        z_min=0.5,
        z_max=1.0,
    )

    z_use = np.array([0.5, 1.0])
    a_use = 1.0 / (1.0 + z_use)
    nz_use = np.ones_like(z_use)

    expected = np.full(
        r.size,
        np.trapezoid(nz_use * a_use * 2.0, z_use) / np.trapezoid(nz_use, z_use),
    )

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("z_min", "z_max"),
    [
        (-0.1, 1.0),
        (0.1, -1.0),
        (1.0, 0.5),
    ],
)
def test_delta_sigma_lens_bin_rejects_invalid_redshift_window(
    patch_delta_sigma,
    z_min,
    z_max,
):
    """Tests that invalid redshift window inputs are rejected."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    with pytest.raises(ValueError):
        calculator.delta_sigma_lens_bin(
            r=np.array([1.0, 2.0]),
            lens_dndz=(np.array([0.1, 0.2, 0.3]), np.ones(3)),
            cosmo={"h": 1.0},
            z_min=z_min,
            z_max=z_max,
        )


def test_delta_sigma_lens_bin_raises_before_integration_for_non_finite_values(
    monkeypatch,
    patch_delta_sigma,
):
    """Tests that non-finite redshift-dependent Delta Sigma values are rejected."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    def bad_delta_sigma_from_profile(**kwargs):
        """Return one non-finite value before redshift integration."""
        return np.array([1.0, np.nan])

    monkeypatch.setattr(
        calculator,
        "_delta_sigma_from_profile",
        bad_delta_sigma_from_profile,
    )

    with pytest.raises(FloatingPointError, match="before redshift integration"):
        calculator.delta_sigma_lens_bin(
            r=np.array([1.0, 2.0]),
            lens_dndz=(np.array([0.1, 0.2, 0.3]), np.ones(3)),
            cosmo={"h": 1.0},
        )


def test_delta_sigma_lens_bin_raises_after_integration_for_non_finite_values(
    monkeypatch,
    patch_delta_sigma,
):
    """Tests that non-finite integrated Delta Sigma values are rejected."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    def finite_then_infinite_delta_sigma_from_profile(**kwargs):
        """Return infinite values that survive to the integration check."""
        return np.array([1.0, np.inf])

    monkeypatch.setattr(
        calculator,
        "_delta_sigma_from_profile",
        finite_then_infinite_delta_sigma_from_profile,
    )

    with pytest.raises(FloatingPointError, match="before redshift integration"):
        calculator.delta_sigma_lens_bin(
            r=np.array([1.0, 2.0]),
            lens_dndz=(np.array([0.1, 0.2, 0.3]), np.ones(3)),
            cosmo={"h": 1.0},
        )


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_stellar_point_mass_delta_sigma_matches_expected_profile(h_ref):
    """Tests that the stellar point-mass term follows M over pi R squared."""
    r = np.array([1.0, 2.0, 4.0])
    log10_mstellar = 12.0

    result = stellar_point_mass_delta_sigma(
        r=r,
        log10_mstellar=log10_mstellar,
    )

    r_mpc = r / h_ref
    mass_msun = 10.0**log10_mstellar / h_ref
    expected_native = mass_msun / (np.pi * r_mpc**2)
    expected = expected_native / (1.0e12 * h_ref)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "r",
    [
        np.array([0.0, 1.0]),
        np.array([-1.0, 1.0]),
        np.array([[1.0, 2.0]]),
    ],
)
def test_stellar_point_mass_delta_sigma_rejects_invalid_radii(r):
    """Tests that the stellar point-mass term rejects invalid radii."""
    with pytest.raises(ValueError):
        stellar_point_mass_delta_sigma(
            r=r,
            log10_mstellar=11.0,
        )


@pytest.mark.parametrize("log10_mstellar", [np.nan, np.inf, -np.inf])
def test_stellar_point_mass_delta_sigma_rejects_non_finite_mass(
    log10_mstellar,
):
    """Tests that the stellar point-mass term rejects non-finite mass values."""
    with pytest.raises(ValueError):
        stellar_point_mass_delta_sigma(
            r=np.array([1.0, 2.0]),
            log10_mstellar=log10_mstellar,
        )


def test_delta_sigma_rebuilds_projection_between_calls(patch_delta_sigma):
    """Tests that successive evaluations rebuild the power-spectrum projection."""
    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    first = calculator.delta_sigma(
        r=np.array([1.0, 2.0]),
        a=0.5,
        cosmo={"h": 1.0},
        pk2d_kwargs={"model": "first"},
    )

    second = calculator.delta_sigma(
        r=np.array([1.0, 2.0]),
        a=0.5,
        cosmo={"h": 1.0},
        pk2d_kwargs={"model": "second"},
    )

    np.testing.assert_allclose(first, second)
    assert pk2d_func.calls == [
        {"cosmo": {"h": 1.0}, "model": "first"},
        {"cosmo": {"h": 1.0}, "model": "second"},
    ]


def test_delta_sigma_reuses_pylevin_calculator(monkeypatch):
    """Reuse one pylevin calculator while evaluating different spectra on the same grid."""
    pylevin_factory = levin.levin.pylevin
    calculators = []

    def record_calculator(*args, **kwargs):
        """Record each pylevin calculator created by the backend."""
        instance = pylevin_factory(*args, **kwargs)
        calculators.append(instance)
        return instance

    def spectrum(k, a):
        """Return a density-weighted Gaussian with scale-factor-dependent amplitude."""
        return 1e12 * a * np.exp(-(k**2))

    monkeypatch.setattr(levin.levin, "pylevin", record_calculator)
    calc = DataVector(pk2d=spectrum, hankel={"backend": "levin"})
    k = np.geomspace(1e-3, 15.0, 128)
    r = np.array([0.5, 1.0, 2.0])

    first = calc.delta_sigma(r, 0.5, {"h": 1.0}, k=k)
    second = calc.delta_sigma(r, 1.0, {"h": 1.0}, k=k.copy())

    assert len(calculators) == 1
    np.testing.assert_allclose(second, 2.0 * first)


def test_delta_sigma_lens_bin_builds_projection_once(patch_delta_sigma):
    """Tests that lens-bin integration reuses one projection across redshifts."""
    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    calculator.delta_sigma_lens_bin(
        r=np.array([1.0, 2.0]),
        lens_dndz=(np.array([0.0, 0.5, 1.0]), np.ones(3)),
        cosmo={"h": 1.0},
    )

    assert len(pk2d_func.calls) == 1


def test_delta_sigma_lens_bin_uses_normalized_nonuniform_distribution(
    patch_delta_sigma,
):
    """Tests redshift weighting with nonuniform sampling and lens weights."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.2, 0.7, 1.5])
    nz = np.array([1.0, 3.0, 2.0, 1.0])

    result = calculator.delta_sigma_lens_bin(
        r=r,
        lens_dndz=(z, nz),
        cosmo={"h": 1.0},
    )

    a = 1.0 / (1.0 + z)
    expected = np.trapezoid(nz * 2.0 * a, z) / np.trapezoid(nz, z)

    np.testing.assert_allclose(result, np.full(r.size, expected))


def test_delta_sigma_lens_bin_forwards_pk2d_kwargs(patch_delta_sigma):
    """Tests that lens-bin projection forwards power-spectrum parameters."""
    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    calculator.delta_sigma_lens_bin(
        r=np.array([1.0, 2.0]),
        lens_dndz=(np.array([0.0, 0.5, 1.0]), np.ones(3)),
        cosmo={"h": 1.0},
        pk2d_kwargs={"model": "nonlinear", "amplitude": 2.0},
    )

    assert pk2d_func.calls == [{"cosmo": {"h": 1.0}, "model": "nonlinear", "amplitude": 2.0}]


def test_stacked_delta_sigma_builds_projection_once(
    patch_delta_sigma,
    stacking_cosmo,
    stacking_sources,
):
    """Tests that stacked tomography builds one projection for all lens bins."""
    from types import SimpleNamespace

    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    lens_result = SimpleNamespace(
        z=np.array([0.0, 0.5, 1.0, 1.5, 2.0]),
        bins={
            0: np.array([0.0, 1.0, 1.0, 0.0, 0.0]),
            1: np.array([0.0, 0.0, 1.0, 1.0, 1.0]),
        },
        metadata={"bins": {"bin_edges": [0.0, 1.0, 2.0]}},
    )

    tomography = {
        "lens_result": lens_result,
        "source_result": stacking_sources,
        "bin_pairs": [(0, 0), (0, 1), (1, 1)],
    }

    result = calculator.stacked_delta_sigma(
        r=np.array([1.0, 2.0]),
        tomography=tomography,
        cosmo=stacking_cosmo,
    )

    assert len(pk2d_func.calls) == 1
    assert result.shape == (6,)
    assert np.all(np.isfinite(result))
    assert not np.allclose(result[:2], result[2:4])


def test_stacked_delta_sigma_rebuilds_projection_between_calls(
    patch_delta_sigma,
    stacking_cosmo,
    stacking_sources,
):
    """Tests that separate model evaluations rebuild the power spectrum."""
    from types import SimpleNamespace

    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    lens_result = SimpleNamespace(
        z=np.array([0.0, 0.5, 1.0]),
        bins={0: np.array([0.0, 1.0, 1.0])},
        metadata={"bins": {"bin_edges": [0.0, 1.0]}},
    )

    tomography = {
        "lens_result": lens_result,
        "source_result": stacking_sources,
        "bin_pairs": [(0, 0)],
    }

    calculator.stacked_delta_sigma(
        r=np.array([1.0, 2.0]),
        tomography=tomography,
        cosmo=stacking_cosmo,
        pk2d_kwargs={"amplitude": 1.0},
    )

    calculator.stacked_delta_sigma(
        r=np.array([1.0, 2.0]),
        tomography=tomography,
        cosmo=stacking_cosmo,
        pk2d_kwargs={"amplitude": 1.1},
    )

    assert pk2d_func.calls == [
        {"cosmo": stacking_cosmo, "amplitude": 1.0},
        {"cosmo": stacking_cosmo, "amplitude": 1.1},
    ]


@pytest.mark.parametrize(
    "nz",
    [
        [0.0, 1.0, 2.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 2.0, 1.0],
        [0.0, 2.0, 1.0, 1.0],
        [1.0, 2.0, 1.0, 0.0],
    ],
)
@pytest.mark.parametrize("factor", [0.01, 1.0, 100.0])
def test_delta_sigma_lens_bin_preserves_full_integration_grid(
    patch_delta_sigma,
    nz,
    factor,
):
    """Tests that zero weights and distribution scaling preserve the average."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.2, 0.7, 1.5])
    nz = factor * np.asarray(nz, dtype=float)

    result = calculator.delta_sigma_lens_bin(
        r=r,
        lens_dndz=(z, nz),
        cosmo={"h": 1.0},
    )

    expected = np.trapezoid(2.0 * nz / (1.0 + z), z) / np.trapezoid(nz, z)

    np.testing.assert_allclose(
        result,
        np.full(r.size, expected),
        rtol=1e-12,
    )


def test_delta_sigma_lens_bin_rejects_zero_distribution(
    patch_delta_sigma,
):
    """Tests that a zero-integral lens distribution is rejected."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    with pytest.raises(ValueError, match="Distribution integral must be positive"):
        calculator.delta_sigma_lens_bin(
            r=np.array([1.0, 2.0]),
            lens_dndz=(np.array([0.1, 0.2, 0.3]), np.zeros(3)),
            cosmo={"h": 1.0},
        )


def test_delta_sigma_lens_bin_skips_zero_weight_projections(
    patch_delta_sigma,
):
    """Tests that projections are evaluated only at positive-weight redshifts."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())
    profile = DummyProfile(pk2d=None)

    z = np.array([0.0, 0.2, 0.7, 1.5])
    nz = np.array([0.0, 1.0, 0.0, 2.0])

    calculator.delta_sigma_lens_bin(
        r=np.array([1.0, 2.0]),
        lens_dndz=(z, nz),
        cosmo={"h": 1.0},
        profile=profile,
    )

    assert len(profile.calls) == 2

    np.testing.assert_allclose(
        [call[2] for call in profile.calls],
        1.0 / (1.0 + z[nz > 0.0]),
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"bins": {"bin_edges": [0.5, 1.0]}},
    ],
)
def test_stacked_delta_sigma_uses_full_true_redshift_distribution(
    patch_delta_sigma,
    stacking_cosmo,
    stacking_sources,
    metadata,
):
    """Tests that stacking preserves the full true-redshift distribution."""
    from types import SimpleNamespace

    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    nz = np.array([0.0, 1.0, 2.0, 1.0, 0.5])

    tomography = {
        "lens_result": SimpleNamespace(
            z=z,
            bins={0: nz},
            metadata=metadata,
        ),
        "source_result": stacking_sources,
        "bin_pairs": [(0, 0), (0, 1)],
    }

    result = calculator.stacked_delta_sigma(
        r=r,
        tomography=tomography,
        cosmo=stacking_cosmo,
    )

    expected = np.concatenate(
        [
            np.full(
                r.size,
                _expected_stacked_profile(
                    stacking_cosmo,
                    z,
                    nz,
                    stacking_sources,
                    source_bin,
                ),
            )
            for _, source_bin in tomography["bin_pairs"]
        ]
    )

    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_stacked_delta_sigma_supports_nonconsecutive_bin_indices(
    patch_delta_sigma,
    stacking_cosmo,
    stacking_sources,
):
    """Tests that stacking preserves arbitrary bin labels and pair order."""
    from types import SimpleNamespace

    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.5, 1.0])

    bins = {
        3: np.array([0.0, 2.0, 1.0]),
        7: np.array([0.0, 1.0, 2.0]),
    }

    pairs = [(7, 2), (3, 4), (7, 5)]

    tomography = {
        "lens_result": SimpleNamespace(z=z, bins=bins),
        "source_result": stacking_sources,
        "bin_pairs": pairs,
    }

    result = calculator.stacked_delta_sigma(
        r=r,
        tomography=tomography,
        cosmo=stacking_cosmo,
    )

    expected = np.concatenate(
        [
            np.full(
                r.size,
                _expected_stacked_profile(
                    stacking_cosmo,
                    z,
                    bins[lens_bin],
                    stacking_sources,
                    source_bin,
                ),
            )
            for lens_bin, source_bin in pairs
        ]
    )

    np.testing.assert_allclose(result, expected, rtol=1e-12)
    assert len(pk2d_func.calls) == 1


@pytest.mark.parametrize(
    ("lower", "upper", "expected_z"),
    [
        (0.2, 1.2, [0.2, 0.5, 1.0, 1.2]),
        (0.6, 0.8, [0.6, 0.8]),
        (0.2, None, [0.2, 0.5, 1.0, 1.5]),
        (None, 1.2, [0.0, 0.5, 1.0, 1.2]),
        (0.5, 1.2, [0.5, 1.0, 1.2]),
    ],
)
@pytest.mark.parametrize("factor", [0.01, 1.0, 100.0])
def test_delta_sigma_lens_bin_uses_exact_redshift_boundaries(
    patch_delta_sigma,
    lower,
    upper,
    expected_z,
    factor,
):
    """Tests that lens-bin averaging uses exact redshift integration boundaries."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.5, 1.0, 1.5])
    nz = factor * (1.0 + 2.0 * z)

    result = calculator.delta_sigma_lens_bin(
        r=r,
        lens_dndz=(z, nz),
        cosmo={"h": 1.0},
        z_min=lower,
        z_max=upper,
    )

    z_expected = np.asarray(expected_z)
    nz_expected = 1.0 + 2.0 * z_expected
    profile_expected = 2.0 / (1.0 + z_expected)

    expected = np.trapezoid(nz_expected * profile_expected, z_expected) / np.trapezoid(
        nz_expected, z_expected
    )

    np.testing.assert_allclose(
        result,
        np.full(r.size, expected),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("h", [0.5, 0.7, 0.9])
def test_delta_sigma_uses_cosmology_h_by_default(patch_delta_sigma, h):
    """Tests that default surface-density units use the cosmology's h."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    result = calculator.delta_sigma(
        r=np.array([1.0, 2.0]),
        a=0.5,
        cosmo={"h": h},
    )

    np.testing.assert_allclose(result, np.full(2, 1.0 / h))


@pytest.mark.parametrize("h_model", [0.5, 0.7, 0.9])
@pytest.mark.parametrize("h_ref", [0.6, 0.8])
def test_delta_sigma_projection_uses_fixed_reference_units(h_model, h_ref):
    """Tests that projection units depend on reference h rather than model h."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())
    profile = DummyProfile(pk2d=None)

    r = np.array([1.0, 2.0, 4.0])
    cosmo = {"h": h_model}

    result = calculator._delta_sigma_from_profile(
        profile=profile,
        r=r,
        a=0.5,
        cosmo=cosmo,
        h_ref=h_ref,
    )

    called_cosmo, called_r, called_a, called_h_ref = profile.calls[-1]

    assert called_cosmo is cosmo
    assert called_a == 0.5

    np.testing.assert_array_equal(called_r, r)
    assert called_h_ref == h_ref
    np.testing.assert_allclose(result, np.full(r.size, 1.0 / h_ref))


@pytest.mark.parametrize("h_ref", [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_delta_sigma_rejects_invalid_reference_h(patch_delta_sigma, h_ref):
    """Tests that invalid reference Hubble parameters are rejected."""
    pk2d_func = DummyPk2DFunction()
    calculator = DataVector(pk2d_func=pk2d_func)

    with pytest.raises(ValueError, match="h"):
        calculator.delta_sigma(
            r=np.array([1.0, 2.0]),
            a=0.5,
            cosmo={"h": 0.7},
            h_ref=h_ref,
        )

    assert pk2d_func.calls == []


def test_datavector_uses_configured_model(patch_delta_sigma):
    """Tests that DataVector forwards parameters to the configured model."""
    from unittest.mock import Mock

    model = Mock()
    model.power_spectra.return_value = {"pk_deltasigma": object()}

    calculator = DataVector(model=model)
    cosmo = {"h": 1.0}

    result = calculator.delta_sigma(
        r=np.array([1.0, 2.0]),
        a=0.5,
        cosmo=cosmo,
        log10Mmin_0=12.5,
    )

    model.power_spectra.assert_called_once_with(
        cosmo,
        h_ref=1.0,
        log10Mmin_0=12.5,
        compute_gm=True,
        compute_gg=False,
    )

    np.testing.assert_allclose(result, np.ones(2))


def test_datavector_uses_precomputed_spectrum(patch_delta_sigma):
    """Tests that DataVector accepts a precomputed density spectrum."""
    pk2d = object()
    calculator = DataVector(pk2d=pk2d)

    assert calculator._power_spectrum({"h": 1.0}) is pk2d

    result = calculator.delta_sigma(
        r=np.array([1.0, 2.0]),
        a=0.5,
        cosmo={"h": 1.0},
    )

    np.testing.assert_allclose(result, np.ones(2))


@pytest.mark.parametrize(
    "configuration",
    [
        {},
        {"model": object(), "pk2d": object()},
        {"model": object(), "pk2d_func": DummyPk2DFunction()},
        {"pk2d": object(), "pk2d_func": DummyPk2DFunction()},
    ],
)
def test_datavector_rejects_ambiguous_configuration(configuration):
    """Tests that exactly one density profile input is required."""
    with pytest.raises(ValueError, match="Supply exactly one"):
        DataVector(**configuration)


def test_datavector_rejects_precomputed_parameter_overrides():
    """Tests that precomputed spectra cannot accept parameter overrides."""
    calculator = DataVector(pk2d=object())

    with pytest.raises(ValueError, match="Cannot override"):
        calculator.delta_sigma(
            r=np.array([1.0, 2.0]),
            a=0.5,
            cosmo={"h": 1.0},
            f_c=0.8,
        )


def test_datavector_rejects_duplicate_parameter_overrides():
    """Tests that duplicate model parameter overrides are rejected."""
    calculator = DataVector(pk2d_func=DummyPk2DFunction())

    with pytest.raises(ValueError, match="Duplicate"):
        calculator.delta_sigma(
            r=np.array([1.0, 2.0]),
            a=0.5,
            cosmo={"h": 1.0},
            pk2d_kwargs={"f_c": 0.8},
            f_c=1.2,
        )


def test_datavector_stacked_model_evaluated_once(
    patch_delta_sigma,
    stacking_cosmo,
    stacking_sources,
):
    """Tests that tomography evaluates the configured model only once."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    model = Mock()
    model.resolve_parameters.side_effect = lambda tomography, **parameters: parameters
    model.intrinsic_alignments = None
    model.magnification = None
    model.power_spectra.return_value = {"pk_deltasigma": object()}

    calculator = DataVector(model=model)

    tomography = {
        "lens_result": SimpleNamespace(
            z=np.array([0.0, 0.5, 1.0]),
            bins={
                0: np.array([0.0, 1.0, 1.0]),
                1: np.array([0.0, 1.0, 2.0]),
            },
        ),
        "source_result": stacking_sources,
        "bin_pairs": [(0, 0), (0, 1), (1, 1)],
    }

    result = calculator.stacked_delta_sigma(
        r=np.array([1.0, 2.0]),
        tomography=tomography,
        cosmo=stacking_cosmo,
        f_c=0.8,
    )

    model.power_spectra.assert_called_once_with(
        stacking_cosmo,
        h_ref=stacking_cosmo["h"],
        unit_ia=False,
        compute_gm=True,
        compute_gg=False,
        f_c=0.8,
    )

    assert result.shape == (6,)
    assert np.all(np.isfinite(result))
    assert not np.allclose(result[:2], result[2:4])


def test_datavector_rejects_precomputed_projection_overrides():
    """Tests that precomputed projections reject parameter overrides."""
    calculator = DataVector(pk2d=object())

    with pytest.raises(ValueError, match="Cannot override"):
        calculator.delta_sigma_lens_bin(
            r=np.array([1.0, 2.0]),
            lens_dndz=(np.array([0.1, 0.2, 0.3]), np.ones(3)),
            cosmo={"h": 1.0},
            profile=DummyProfile(pk2d=None),
            f_c=0.8,
        )


@pytest.mark.parametrize("h_model", [0.5, 0.67, 0.8])
@pytest.mark.parametrize("h_ref", [0.6, 0.9])
def test_datavector_forwards_reference_h_to_model(
    patch_delta_sigma,
    h_model,
    h_ref,
):
    """Tests that DataVector forwards fixed reference units to Model."""
    from unittest.mock import Mock

    model = Mock()
    model.power_spectra.return_value = {"pk_deltasigma": object()}

    calculator = DataVector(model=model)
    cosmo = {"h": h_model}

    result = calculator.delta_sigma(
        r=np.array([1.0, 2.0]),
        a=0.5,
        cosmo=cosmo,
        h_ref=h_ref,
        log10Mmin_0=12.5,
    )

    model.power_spectra.assert_called_once_with(
        cosmo,
        h_ref=h_ref,
        log10Mmin_0=12.5,
        compute_gm=True,
        compute_gg=False,
    )

    np.testing.assert_allclose(
        result,
        np.full(2, 1.0 / h_ref),
    )
