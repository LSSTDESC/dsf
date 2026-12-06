"""Unit tests for ``dsf.lensing.sigma_crit``."""

import numpy as np
import pyccl as ccl
import pytest

from dsf.lensing.sigma_crit import (
    effective_sigma_crit_squared,
    effective_squared_sigma_crit,
    sigma_crit_inverse_comoving,
    sigma_crit_inverse_source_average,
    sigma_crit_squared_average,
    sigma_crit_squared_inverse_source_average,
)


def test_sigma_crit_inverse_comoving_masks_sources_in_front_of_lens():
    """Tests that only sources behind the lens contribute to SigmaCrit inverse."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = 0.5
    z_source = np.array([0.1, 0.5, 1.0, 2.0])

    result = sigma_crit_inverse_comoving(
        cosmo,
        z_lens,
        z_source,
    )

    expected = np.zeros_like(z_source)
    behind = z_source > z_lens
    a_lens = 1.0 / (1.0 + z_lens)
    a_source = 1.0 / (1.0 + z_source[behind])

    expected[behind] = (
        1.0e12
        * cosmo["h"]
        / (
            a_lens**2
            * ccl.sigma_critical(
                cosmo,
                a_lens=a_lens,
                a_source=a_source,
            )
        )
    )

    np.testing.assert_allclose(result, expected)


def test_sigma_crit_inverse_comoving_returns_zero_for_sources_at_lens():
    """Tests that sources exactly at the lens redshift get zero efficiency."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = 0.5
    z_source = np.array([0.5])

    result = sigma_crit_inverse_comoving(
        cosmo,
        z_lens,
        z_source,
    )

    np.testing.assert_allclose(result, np.array([0.0]))


def test_sigma_crit_inverse_source_average_integrates_over_source_distribution():
    """Tests that source-averaged SigmaCrit inverse integrates over n(z_source)."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = 0.5
    z_source = np.array([0.0, 1.0, 2.0])
    nz_source = np.array([1.0, 2.0, 1.0])

    result = sigma_crit_inverse_source_average(
        cosmo,
        z_lens=z_lens,
        z_source=z_source,
        nz_source=nz_source,
    )

    sigma_inv = sigma_crit_inverse_comoving(
        cosmo,
        z_lens,
        z_source,
    )
    expected = np.trapezoid(sigma_inv * nz_source, z_source) / np.trapezoid(nz_source, z_source)

    np.testing.assert_allclose(result, expected)


def test_effective_sigma_crit_squared_averages_over_lens_distribution():
    """Tests that effective SigmaCrit squared averages over lens n(z)."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = np.array([0.2, 0.5, 0.8])
    nz_lens = np.array([1.0, 2.0, 1.0])
    z_source = np.array([0.0, 1.0, 2.0])
    nz_source = np.array([1.0, 2.0, 1.0])

    result = effective_sigma_crit_squared(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
    )

    sigma_inv_source_avg = np.array(
        [
            sigma_crit_inverse_source_average(
                cosmo,
                z_lens=z_value,
                z_source=z_source,
                nz_source=nz_source,
            )
            for z_value in z_lens
        ]
    )
    sigma_inv_avg = np.trapezoid(sigma_inv_source_avg * nz_lens, z_lens) / np.trapezoid(
        nz_lens, z_lens
    )
    expected = 1.0 / sigma_inv_avg**2

    np.testing.assert_allclose(result, expected)


def test_effective_sigma_crit_squared_raises_when_no_sources_are_behind_lenses():
    """Tests that effective SigmaCrit squared fails for zero lensing efficiency."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = np.array([1.0, 2.0])
    nz_lens = np.array([1.0, 1.0])
    z_source = np.array([0.0, 0.5])
    nz_source = np.array([1.0, 1.0])

    with pytest.raises(
        ValueError,
        match="Average SigmaCrit inverse must be finite and positive",
    ):
        effective_sigma_crit_squared(
            cosmo,
            z_lens=z_lens,
            nz_lens=nz_lens,
            z_source=z_source,
            nz_source=nz_source,
        )


def test_sigma_crit_squared_average_is_alias_for_effective_sigma_crit_squared():
    """Tests that sigma_crit_squared_average preserves the effective function result."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = np.array([0.2, 0.5])
    nz_lens = np.array([1.0, 1.0])
    z_source = np.array([1.0, 2.0])
    nz_source = np.array([1.0, 1.0])

    direct = effective_sigma_crit_squared(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
    )
    alias = sigma_crit_squared_average(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
    )

    np.testing.assert_allclose(alias, direct)


@pytest.mark.parametrize("z_lens", [-1.0, -0.1])
def test_sigma_crit_inverse_comoving_rejects_negative_lens_redshift(z_lens):
    """Tests that SigmaCrit inverse rejects negative lens redshifts."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_source = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="z_lens must be non-negative"):
        sigma_crit_inverse_comoving(
            cosmo,
            z_lens,
            z_source,
        )


@pytest.mark.parametrize(
    "z_source",
    [
        np.array([-0.1, 1.0]),
        np.array([[0.0, 1.0]]),
    ],
)
def test_sigma_crit_inverse_comoving_rejects_invalid_source_grid(z_source):
    """Tests that SigmaCrit inverse rejects invalid source redshift grids."""
    cosmo = ccl.CosmologyVanillaLCDM()

    with pytest.raises(ValueError):
        sigma_crit_inverse_comoving(
            cosmo,
            0.5,
            z_source,
        )


@pytest.mark.parametrize(
    ("z_source", "nz_source"),
    [
        (np.array([0.0, 1.0]), np.array([1.0])),
        (np.array([[0.0, 1.0]]), np.array([1.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([[1.0, 1.0]])),
        (np.array([1.0, 0.0]), np.array([1.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([1.0, -1.0])),
    ],
)
def test_sigma_crit_inverse_source_average_rejects_invalid_source_distribution(
    z_source,
    nz_source,
):
    """Tests that source-averaged SigmaCrit inverse rejects invalid source n(z)."""
    cosmo = ccl.CosmologyVanillaLCDM()

    with pytest.raises(ValueError):
        sigma_crit_inverse_source_average(
            cosmo,
            z_lens=0.5,
            z_source=z_source,
            nz_source=nz_source,
        )


@pytest.mark.parametrize(
    ("z_lens", "nz_lens"),
    [
        (np.array([0.0, 1.0]), np.array([1.0])),
        (np.array([[0.0, 1.0]]), np.array([1.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([[1.0, 1.0]])),
        (np.array([1.0, 0.0]), np.array([1.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([1.0, -1.0])),
    ],
)
def test_effective_sigma_crit_squared_rejects_invalid_lens_distribution(
    z_lens,
    nz_lens,
):
    """Tests that effective SigmaCrit squared rejects invalid lens n(z)."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_source = np.array([1.0, 2.0])
    nz_source = np.array([1.0, 1.0])

    with pytest.raises(ValueError):
        effective_sigma_crit_squared(
            cosmo,
            z_lens=z_lens,
            nz_lens=nz_lens,
            z_source=z_source,
            nz_source=nz_source,
        )


@pytest.mark.parametrize(
    ("z_source", "nz_source"),
    [
        (np.array([0.0, 1.0]), np.array([1.0])),
        (np.array([[0.0, 1.0]]), np.array([1.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([[1.0, 1.0]])),
        (np.array([1.0, 0.0]), np.array([1.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([1.0, -1.0])),
    ],
)
def test_effective_sigma_crit_squared_rejects_invalid_source_distribution(
    z_source,
    nz_source,
):
    """Tests that effective SigmaCrit squared rejects invalid source n(z)."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = np.array([0.2, 0.5])
    nz_lens = np.array([1.0, 1.0])

    with pytest.raises(ValueError):
        effective_sigma_crit_squared(
            cosmo,
            z_lens=z_lens,
            nz_lens=nz_lens,
            z_source=z_source,
            nz_source=nz_source,
        )


@pytest.mark.parametrize(
    "average",
    [
        sigma_crit_inverse_source_average,
        sigma_crit_squared_inverse_source_average,
    ],
)
@pytest.mark.parametrize("factor", [0.01, 0.5, 2.0, 100.0])
def test_source_average_is_normalization_invariant(average, factor):
    """Tests that rescaling source weights preserves critical density averages."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z = np.array([0.1, 0.4, 0.9, 1.7])
    nz = np.array([0.2, 0.8, 1.0, 0.3])

    reference = average(cosmo, z_lens=0.5, z_source=z, nz_source=nz)
    actual = average(cosmo, z_lens=0.5, z_source=z, nz_source=factor * nz)

    assert actual == pytest.approx(reference, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "average",
    [
        effective_sigma_crit_squared,
        effective_squared_sigma_crit,
    ],
)
@pytest.mark.parametrize(
    ("lens_factor", "source_factor"),
    [
        (0.01, 1.0),
        (1.0, 100.0),
        (2.0, 0.5),
        (100.0, 100.0),
    ],
)
def test_effective_sigma_crit_is_normalization_invariant(average, lens_factor, source_factor):
    """Tests that independent lens and source rescaling preserves effective density."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = np.array([0.1, 0.3, 0.8])
    nz_lens = np.array([0.2, 1.0, 0.3])
    z_source = np.array([0.1, 0.4, 0.9, 1.7])
    nz_source = np.array([0.2, 0.8, 1.0, 0.3])

    reference = average(
        cosmo,
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
    )
    actual = average(
        cosmo,
        z_lens=z_lens,
        nz_lens=lens_factor * nz_lens,
        z_source=z_source,
        nz_source=source_factor * nz_source,
    )

    assert actual == pytest.approx(reference, rel=1e-12, abs=0.0)


def test_effective_sigma_crit_prescriptions_match_direct_integration():
    """Tests that both effective density prescriptions match direct integration."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = np.array([0.1, 0.3, 0.8])
    nz_lens = np.array([0.2, 1.0, 0.3])
    z_source = np.array([0.1, 0.4, 0.9, 1.7])
    nz_source = np.array([0.2, 0.8, 1.0, 0.3])

    sigma_inv = np.zeros((z_lens.size, z_source.size))

    for i, zl in enumerate(z_lens):
        behind = z_source > zl
        a_lens = 1.0 / (1.0 + zl)
        a_source = 1.0 / (1.0 + z_source[behind])

        sigma_inv[i, behind] = (
            1.0e12
            * cosmo["h"]
            / (
                a_lens**2
                * ccl.sigma_critical(
                    cosmo,
                    a_lens=a_lens,
                    a_source=a_source,
                )
            )
        )

    norm = np.trapezoid(nz_lens, z_lens) * np.trapezoid(nz_source, z_source)

    weights = nz_lens[:, None] * nz_source[None, :]

    mean_inverse = (
        np.trapezoid(
            np.trapezoid(sigma_inv * weights, z_source, axis=1),
            z_lens,
        )
        / norm
    )

    mean_squared_inverse = (
        np.trapezoid(
            np.trapezoid(sigma_inv**2 * weights, z_source, axis=1),
            z_lens,
        )
        / norm
    )

    kwargs = {
        "z_lens": z_lens,
        "nz_lens": nz_lens,
        "z_source": z_source,
        "nz_source": nz_source,
    }

    first = effective_sigma_crit_squared(cosmo, **kwargs)
    second = effective_squared_sigma_crit(cosmo, **kwargs)

    assert first == pytest.approx(1.0 / mean_inverse**2, rel=1e-12)
    assert second == pytest.approx(1.0 / mean_squared_inverse, rel=1e-12)
    assert second < first


@pytest.mark.parametrize("omega_k", [-0.1, -0.01, 0.0, 0.01, 0.1])
@pytest.mark.parametrize("z_lens", [0.0, 0.2, 0.5, 0.8])
def test_sigma_crit_inverse_comoving_curved_cosmology(omega_k, z_lens):
    """Tests that comoving critical density uses curvature-aware CCL geometry."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        Omega_k=omega_k,
        transfer_function="eisenstein_hu",
    )

    z_source = np.array([0.0, 0.2, 0.5, 0.8, 1.0, 1.5])
    actual = sigma_crit_inverse_comoving(cosmo, z_lens, z_source)

    expected = np.zeros_like(z_source)
    behind = z_source > z_lens

    if z_lens > 0.0:
        a_lens = 1.0 / (1.0 + z_lens)
        a_source = 1.0 / (1.0 + z_source[behind])

        expected[behind] = (
            1.0e12
            * cosmo["h"]
            / (
                a_lens**2
                * ccl.sigma_critical(
                    cosmo,
                    a_lens=a_lens,
                    a_source=a_source,
                )
            )
        )

    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_sigma_crit_inverse_comoving_reference_units(h_ref):
    """Tests that inverse critical surface density uses reference units."""
    cosmo = ccl.CosmologyVanillaLCDM()
    z_lens = 0.5
    z_source = np.array([0.1, 0.5, 0.8, 1.5])

    a_lens = 1.0 / (1.0 + z_lens)
    behind = z_source > z_lens
    a_source = 1.0 / (1.0 + z_source[behind])

    expected = np.zeros_like(z_source)
    expected[behind] = (
        1.0e12
        * h_ref
        / (
            a_lens**2
            * ccl.sigma_critical(
                cosmo,
                a_lens=a_lens,
                a_source=a_source,
            )
        )
    )

    actual = sigma_crit_inverse_comoving(
        cosmo,
        z_lens,
        z_source,
        h_ref=h_ref,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("average", "power"),
    [
        (sigma_crit_inverse_source_average, 1),
        (sigma_crit_squared_inverse_source_average, 2),
    ],
)
@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_source_average_reference_units(average, power, h_ref):
    """Tests that source averages preserve the expected reference-unit scaling."""
    cosmo = ccl.CosmologyVanillaLCDM()

    kwargs = {
        "z_lens": 0.5,
        "z_source": np.array([0.1, 0.5, 0.9, 1.7]),
        "nz_source": np.array([0.2, 0.8, 1.0, 0.3]),
    }

    reference = average(cosmo, h_ref=1.0, **kwargs)
    actual = average(cosmo, h_ref=h_ref, **kwargs)

    assert actual == pytest.approx(
        reference * h_ref**power,
        rel=1e-12,
        abs=0.0,
    )


@pytest.mark.parametrize(
    "average",
    [
        effective_sigma_crit_squared,
        effective_squared_sigma_crit,
        sigma_crit_squared_average,
    ],
)
@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_effective_sigma_crit_reference_units(average, h_ref):
    """Tests that effective squared critical densities scale inversely with h squared."""
    cosmo = ccl.CosmologyVanillaLCDM()

    kwargs = {
        "z_lens": np.array([0.1, 0.3, 0.8]),
        "nz_lens": np.array([0.2, 1.0, 0.3]),
        "z_source": np.array([0.1, 0.4, 0.9, 1.7]),
        "nz_source": np.array([0.2, 0.8, 1.0, 0.3]),
    }

    reference = average(cosmo, h_ref=1.0, **kwargs)
    actual = average(cosmo, h_ref=h_ref, **kwargs)

    assert actual == pytest.approx(
        reference / h_ref**2,
        rel=1e-12,
        abs=0.0,
    )


@pytest.mark.parametrize("h_ref", [0.0, -0.1, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("z_lens", [0.5, 2.0])
def test_sigma_crit_inverse_rejects_invalid_reference_h(h_ref, z_lens):
    """Tests that invalid reference units are rejected regardless of source overlap."""
    cosmo = ccl.CosmologyVanillaLCDM()

    with pytest.raises(ValueError, match="h"):
        sigma_crit_inverse_comoving(
            cosmo,
            z_lens,
            np.array([0.8, 1.0, 1.5]),
            h_ref=h_ref,
        )


@pytest.fixture(scope="module")
def cosmo():
    """Return a fixed physical cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )


@pytest.mark.parametrize(
    "z_lens",
    [0.028056112224448895, 0.50501002004008011, 0.89779559118236463],
)
def test_coincident_scale_factor_lensing(cosmo, z_lens):
    """Tests that numerically coincident lens and source planes have zero efficiency."""
    z_source = np.nextafter(z_lens, np.inf)

    assert z_source > z_lens
    assert 1.0 / (1.0 + z_source) == 1.0 / (1.0 + z_lens)

    with np.errstate(divide="raise", invalid="raise"):
        result = sigma_crit_inverse_comoving(
            cosmo,
            z_lens,
            np.array([z_source, z_lens + 0.5]),
        )

    assert result[0] == 0.0
    assert np.isfinite(result[1])
    assert result[1] > 0.0


@pytest.mark.parametrize("omega_k", [-0.05, 0.0, 0.05])
def test_nearly_coincident_lensing_distances(omega_k):
    """Tests that nearly coincident lensing distances remain numerically stable."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        Omega_k=omega_k,
        h=0.7,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="eisenstein_hu",
    )

    z_lens = 0.5
    a_lens = 1.0 / (1.0 + z_lens)

    a_source = a_lens - np.spacing(a_lens) * np.arange(1, 65)
    z_source = 1.0 / a_source - 1.0
    z_source = np.concatenate((z_source, [1.0]))

    with np.errstate(divide="raise", invalid="raise"):
        result = sigma_crit_inverse_comoving(
            cosmo,
            z_lens,
            z_source,
        )

    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
    assert result[-1] > 0.0
    assert np.max(result[:-1]) < 1e-10 * result[-1]

    expected = (
        1.0e12
        * cosmo["h"]
        / (
            a_lens**2
            * ccl.sigma_critical(
                cosmo,
                a_lens=a_lens,
                a_source=0.5,
            )
        )
    )

    assert result[-1] == pytest.approx(expected, rel=1e-12)
