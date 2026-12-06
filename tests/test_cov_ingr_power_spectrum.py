"""Unit tests for ``dsf.covariance.ingredients.power_spectrum``."""

import numpy as np
import pytest

from dsf.covariance.ingredients.power_spectrum import lens_averaged_power_spectrum


def test_lens_averaged_power_spectrum_uses_weighted_redshift_average():
    """Tests that the power spectrum is weighted over lens redshift."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 1.0, 10.0])
    z_lens = np.array([0.0, 1.0, 2.0])
    nz_lens = np.array([1.0, 2.0, 1.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        z = 1.0 / scale_factor - 1.0
        return (1.0 + z) * k_mpc**2

    result = lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    h = cosmo["h"]
    pk_z0 = (1.0 + z_lens[0]) * (k * h) ** 2 * h**3
    pk_z1 = (1.0 + z_lens[1]) * (k * h) ** 2 * h**3
    pk_z2 = (1.0 + z_lens[2]) * (k * h) ** 2 * h**3

    pk_of_z = np.array([pk_z0, pk_z1, pk_z2])
    expected = np.trapezoid(pk_of_z * nz_lens[:, None], z_lens, axis=0) / np.trapezoid(
        nz_lens, z_lens
    )

    np.testing.assert_allclose(result, expected)


def test_lens_averaged_power_spectrum_uses_cosmology_h():
    """Tests that h is read directly from the cosmology."""
    cosmo = {"h": 0.5}
    k = np.array([0.1, 1.0, 10.0])
    z_lens = np.array([0.0, 1.0])
    nz_lens = np.array([1.0, 1.0])

    called_k_values = []

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        called_k_values.append(np.array(k_mpc, copy=True))
        return np.ones_like(k_mpc)

    result = lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    h = cosmo["h"]

    assert len(called_k_values) == z_lens.size

    for called_k in called_k_values:
        np.testing.assert_allclose(called_k, k * h)

    expected = np.trapezoid(
        np.ones((z_lens.size, k.size)) * h**3 * nz_lens[:, None],
        z_lens,
        axis=0,
    )

    np.testing.assert_allclose(result, expected)


def test_lens_averaged_power_spectrum_converts_power_to_mpc_over_h_units():
    """Tests that power values are multiplied by h cubed."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 1.0, 10.0])
    z_lens = np.array([0.0, 1.0])
    nz_lens = np.array([1.0, 1.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.full_like(k_mpc, 2.0)

    result = lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    expected = np.full_like(k, 2.0 * cosmo["h"] ** 3)

    np.testing.assert_allclose(result, expected)


def test_lens_averaged_power_spectrum_uses_supplied_power():
    """Tests that the supplied power spectrum is evaluated."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 1.0])
    z_lens = np.array([0.0, 1.0])
    nz_lens = np.array([1.0, 1.0])

    calls = {"supplied": 0}

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        calls["supplied"] += 1
        return np.ones_like(k_mpc)

    lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    assert calls["supplied"] == z_lens.size


def test_lens_averaged_power_spectrum_returns_one_value_per_k_mode():
    """Tests that the averaged power spectrum matches the k-grid shape."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
    z_lens = np.array([0.0, 0.5, 1.0])
    nz_lens = np.array([1.0, 2.0, 1.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.ones_like(k_mpc)

    result = lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    assert result.shape == k.shape


def test_lens_averaged_power_spectrum_passes_correct_scale_factors():
    """Tests that lens redshifts are converted to CCL scale factors."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 1.0])
    z_lens = np.array([0.0, 1.0, 3.0])
    nz_lens = np.array([1.0, 1.0, 1.0])

    called_scale_factors = []

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        called_scale_factors.append(scale_factor)
        return np.ones_like(k_mpc)

    lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    expected = 1.0 / (1.0 + z_lens)

    np.testing.assert_allclose(called_scale_factors, expected)


def test_lens_averaged_power_spectrum_normalizes_lens_weights():
    """Tests that lens weights are normalized before averaging."""
    cosmo = {"h": 1.0}
    k = np.array([0.1, 1.0])
    z_lens = np.array([0.0, 1.0])
    nz_lens = np.array([2.0, 2.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.ones_like(k_mpc)

    result = lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)

    expected = np.ones_like(k)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "k",
    [
        np.array([0.0, 1.0]),
        np.array([-0.1, 1.0]),
        np.array([1.0, 1.0]),
        np.array([1.0, 0.1]),
        np.array([[0.1, 1.0]]),
    ],
)
def test_lens_averaged_power_spectrum_rejects_invalid_k_grid(k):
    """Tests that invalid k grids are rejected."""
    cosmo = {"h": 0.7}
    z_lens = np.array([0.0, 1.0])
    nz_lens = np.array([1.0, 1.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.ones_like(k_mpc)

    with pytest.raises(ValueError):
        lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)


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
def test_lens_averaged_power_spectrum_rejects_invalid_lens_distribution(z_lens, nz_lens):
    """Tests that invalid lens redshift distributions are rejected."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 1.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.ones_like(k_mpc)

    with pytest.raises(ValueError):
        lens_averaged_power_spectrum(cosmo, fake_power, k, z_lens, nz_lens)


@pytest.mark.parametrize("factor", [0.01, 0.5, 2.0, 100.0])
def test_lens_averaged_power_spectrum_is_normalization_invariant(factor):
    """Tests that rescaling the lens distribution preserves averaged power."""
    cosmo = {"h": 0.7}
    k = np.array([0.1, 1.0, 10.0])
    z = np.array([0.1, 0.3, 0.8, 1.2])
    nz = np.array([0.2, 1.0, 0.7, 0.1])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return k_mpc**2 / scale_factor

    reference = lens_averaged_power_spectrum(cosmo, fake_power, k, z, nz)
    actual = lens_averaged_power_spectrum(cosmo, fake_power, k, z, factor * nz)

    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_lens_averaged_power_spectrum_uses_reference_h(h_ref):
    """Tests that wavenumbers and power values use reference units."""
    cosmology = {"h": 0.67}
    k = np.array([0.1, 1.0, 10.0])
    z = np.array([0.0, 0.5, 1.0])
    nz = np.array([1.0, 2.0, 1.0])

    calls = []

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        calls.append((k_mpc.copy(), scale_factor, cosmo))
        return k_mpc**2 / scale_factor

    actual = lens_averaged_power_spectrum(
        cosmology,
        fake_power,
        k,
        z,
        nz,
        h_ref=h_ref,
    )

    mean_redshift_factor = np.trapezoid((1.0 + z) * nz, z) / np.trapezoid(nz, z)

    expected = k**2 * h_ref**5 * mean_redshift_factor

    np.testing.assert_allclose(actual, expected, rtol=1e-12)

    assert len(calls) == z.size

    for (called_k, called_a, called_cosmo), redshift in zip(calls, z, strict=True):
        np.testing.assert_allclose(called_k, k * h_ref)
        assert called_a == pytest.approx(1.0 / (1.0 + redshift))
        assert called_cosmo is cosmology

    assert cosmology["h"] == 0.67


@pytest.mark.parametrize("h_ref", [0.5, 0.7, 0.9, 1.0])
def test_lens_averaged_power_spectrum_preserves_physical_modes(h_ref):
    """Tests that equivalent physical modes preserve native power values."""
    cosmo = {"h": 0.67}
    k_physical = np.geomspace(0.01, 10.0, 20)
    z = np.array([0.1, 0.3, 0.8, 1.2])
    nz = np.array([0.2, 1.0, 0.7, 0.1])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.exp(-k_mpc) / scale_factor

    reference = lens_averaged_power_spectrum(
        cosmo,
        fake_power,
        k_physical,
        z,
        nz,
        h_ref=1.0,
    )

    actual = lens_averaged_power_spectrum(
        cosmo,
        fake_power,
        k_physical / h_ref,
        z,
        nz,
        h_ref=h_ref,
    )

    np.testing.assert_allclose(
        actual / h_ref**3,
        reference,
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("h_ref", [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_lens_averaged_power_spectrum_rejects_invalid_reference_h(h_ref):
    """Tests that invalid reference units are rejected."""
    cosmo = {"h": 0.67}
    k = np.array([0.1, 1.0])
    z = np.array([0.0, 1.0])
    nz = np.array([1.0, 1.0])

    def fake_power(k_mpc, scale_factor, *, cosmo=None):
        return np.ones_like(k_mpc)

    with pytest.raises(ValueError, match="h"):
        lens_averaged_power_spectrum(
            cosmo,
            fake_power,
            k,
            z,
            nz,
            h_ref=h_ref,
        )
