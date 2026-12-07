"""Unit tests for ``dsf.modelling.intrinsic_alignments``."""

import numpy as np
import pyccl as ccl
import pytest

import dsf.modelling.intrinsic_alignments as ia


@pytest.fixture
def cosmo():
    """Construct a CCL cosmology for NLA calculations."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        sigma8=0.8,
        n_s=0.96,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )


@pytest.fixture
def grids():
    """Construct wavenumber and scale-factor grids."""
    return {
        "k_array": np.geomspace(1.0e-3, 5.0, 30),
        "a_array": np.linspace(0.5, 1.0, 15),
    }


def test_pk2d_nla_returns_expected_keys(cosmo, grids):
    """Tests that NLA returns the expected power-spectrum keys."""
    result = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)

    assert set(result) == {"pk_gi"}


def test_pk2d_nla_returns_pk2d(cosmo, grids):
    """Tests that the galaxy-intrinsic spectrum is a CCL Pk2D."""
    result = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)

    assert isinstance(result["pk_gi"], ccl.Pk2D)


def test_pk2d_nla_matches_analytic_model(
    cosmo,
    grids,
):
    """Tests numerical agreement with the nonlinear alignment model."""
    A_IA = 1.5
    C1rhocrit = 0.0134
    b_g = 1.8

    result = ia.pk2d_nla(cosmo, **grids, A_IA=A_IA, C1rhocrit=C1rhocrit, b_g=b_g)

    k_array = grids["k_array"]
    a_array = grids["a_array"]

    growth = cosmo.growth_factor(a_array)
    pk_mm = cosmo.get_nonlin_power()(k_array, a_array, cosmo=cosmo)

    amplitude = A_IA * C1rhocrit * cosmo["Omega_m"] / growth
    expected = -b_g * amplitude[:, None] * pk_mm

    actual = result["pk_gi"](k_array, a_array, cosmo=cosmo)

    np.testing.assert_allclose(actual, expected, rtol=1.0e-8)


@pytest.mark.parametrize("A_IA", [0.0, 0.5, 1.0, 2.0, -1.0])
def test_pk2d_nla_amplitude_scaling(
    cosmo,
    grids,
    A_IA,
):
    """Tests linear scaling with intrinsic alignment amplitude."""
    reference = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)
    result = ia.pk2d_nla(cosmo, **grids, A_IA=A_IA)

    k = grids["k_array"]
    a = grids["a_array"]

    expected = A_IA * reference["pk_gi"](k, a, cosmo=cosmo)
    actual = result["pk_gi"](k, a, cosmo=cosmo)

    np.testing.assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-12)


@pytest.mark.parametrize("b_g", [0.0, 0.5, 1.0, 2.0, -1.0])
def test_pk2d_nla_galaxy_bias_scaling(
    cosmo,
    grids,
    b_g,
):
    """Tests linear scaling with galaxy bias."""
    reference = ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=1.0)
    result = ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=b_g)

    k = grids["k_array"]
    a = grids["a_array"]

    expected = b_g * reference["pk_gi"](k, a, cosmo=cosmo)
    actual = result["pk_gi"](k, a, cosmo=cosmo)

    np.testing.assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-12)


@pytest.mark.parametrize("C1rhocrit", [0.0, 0.005, 0.0134, 0.02, -0.01])
def test_pk2d_nla_normalization_scaling(
    cosmo,
    grids,
    C1rhocrit,
):
    """Tests linear scaling with the NLA normalization."""
    reference = ia.pk2d_nla(cosmo, **grids, A_IA=1.0, C1rhocrit=0.0134)
    result = ia.pk2d_nla(cosmo, **grids, A_IA=1.0, C1rhocrit=C1rhocrit)

    k = grids["k_array"]
    a = grids["a_array"]

    expected = (C1rhocrit / 0.0134) * reference["pk_gi"](k, a, cosmo=cosmo)

    actual = result["pk_gi"](k, a, cosmo=cosmo)

    np.testing.assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-12)


def test_pk2d_nla_negative_sign(cosmo, grids):
    """Tests that positive IA amplitude produces negative GI power."""
    result = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)

    pk_gi = result["pk_gi"](grids["k_array"], grids["a_array"], cosmo=cosmo)

    assert np.all(pk_gi < 0.0)


def test_pk2d_nla_negative_amplitude(cosmo, grids):
    """Tests that negative IA amplitude produces positive GI power."""
    result = ia.pk2d_nla(cosmo, **grids, A_IA=-1.0)

    pk_gi = result["pk_gi"](grids["k_array"], grids["a_array"], cosmo=cosmo)

    assert np.all(pk_gi > 0.0)


def test_pk2d_nla_zero_amplitude(cosmo, grids):
    """Tests that zero IA amplitude produces zero GI power."""
    result = ia.pk2d_nla(cosmo, **grids, A_IA=0.0)

    pk_gi = result["pk_gi"](grids["k_array"], grids["a_array"], cosmo=cosmo)

    np.testing.assert_allclose(pk_gi, 0.0, atol=1.0e-12)


def test_pk2d_nla_default_normalization(
    cosmo,
    grids,
):
    """Tests that the default NLA normalization is 0.0134."""
    default = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)
    explicit = ia.pk2d_nla(cosmo, **grids, A_IA=1.0, C1rhocrit=0.0134)

    k = grids["k_array"]
    a = grids["a_array"]

    np.testing.assert_allclose(
        default["pk_gi"](k, a, cosmo=cosmo),
        explicit["pk_gi"](k, a, cosmo=cosmo),
    )


def test_pk2d_nla_default_galaxy_bias(
    cosmo,
    grids,
):
    """Tests that the default galaxy bias is unity."""
    default = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)
    explicit = ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=1.0)

    k = grids["k_array"]
    a = grids["a_array"]

    np.testing.assert_allclose(
        default["pk_gi"](k, a, cosmo=cosmo),
        explicit["pk_gi"](k, a, cosmo=cosmo),
    )


@pytest.mark.parametrize("A_IA", [np.nan, np.inf, -np.inf])
def test_pk2d_nla_rejects_invalid_amplitude(
    cosmo,
    grids,
    A_IA,
):
    """Tests that nonfinite IA amplitudes are rejected."""
    with pytest.raises(ValueError):
        ia.pk2d_nla(cosmo, **grids, A_IA=A_IA)


@pytest.mark.parametrize("C1rhocrit", [np.nan, np.inf, -np.inf])
def test_pk2d_nla_rejects_invalid_normalization(
    cosmo,
    grids,
    C1rhocrit,
):
    """Tests that nonfinite NLA normalizations are rejected."""
    with pytest.raises(ValueError):
        ia.pk2d_nla(cosmo, **grids, A_IA=1.0, C1rhocrit=C1rhocrit)


@pytest.mark.parametrize("b_g", [np.nan, np.inf, -np.inf])
def test_pk2d_nla_rejects_invalid_galaxy_bias(
    cosmo,
    grids,
    b_g,
):
    """Tests that nonfinite galaxy biases are rejected."""
    with pytest.raises(ValueError):
        ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=b_g)


@pytest.mark.parametrize(
    "k_array",
    [
        np.array([0.0, 0.1, 1.0]),
        np.array([-1.0, 0.1, 1.0]),
        np.array([0.1, np.nan, 1.0]),
        np.array([0.1, np.inf, 1.0]),
        np.array([1.0, 0.1, 10.0]),
    ],
)
def test_pk2d_nla_rejects_invalid_wavenumbers(
    cosmo,
    grids,
    k_array,
):
    """Tests that invalid wavenumber grids are rejected."""
    with pytest.raises((ValueError, TypeError)):
        ia.pk2d_nla(
            cosmo,
            k_array=k_array,
            a_array=grids["a_array"],
            A_IA=1.0,
        )


@pytest.mark.parametrize(
    "a_array",
    [
        np.array([0.0, 0.5, 1.0]),
        np.array([-0.1, 0.5, 1.0]),
        np.array([0.5, np.nan, 1.0]),
        np.array([0.5, np.inf, 1.0]),
        np.array([0.9, 0.7, 1.0]),
        np.array([0.5, 0.8, 1.1]),
    ],
)
def test_pk2d_nla_rejects_invalid_scale_factors(
    cosmo,
    grids,
    a_array,
):
    """Tests that invalid scale-factor grids are rejected."""
    with pytest.raises((ValueError, TypeError)):
        ia.pk2d_nla(
            cosmo,
            k_array=grids["k_array"],
            a_array=a_array,
            A_IA=1.0,
        )


def test_pk2d_nla_evolving_galaxy_bias(cosmo, grids):
    """Tests that NLA supports scale-factor-dependent galaxy bias."""
    k = grids["k_array"]
    a = grids["a_array"]
    bias = 1.0 + 1.0 / a

    reference = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=1.0,
        b_g=1.0,
    )

    result = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=1.0,
        b_g=bias,
    )

    expected = bias[:, None] * reference["pk_gi"](
        k,
        a,
        cosmo=cosmo,
    )

    np.testing.assert_allclose(
        result["pk_gi"](k, a, cosmo=cosmo),
        expected,
        rtol=1e-10,
        atol=0.0,
    )


@pytest.mark.parametrize("bias", [-1.0, 0.0, 1.0, 2.0])
def test_pk2d_nla_constant_bias_array(cosmo, grids, bias):
    """Tests that constant bias arrays recover scalar galaxy bias."""
    k = grids["k_array"]
    a = grids["a_array"]

    scalar = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=1.0,
        b_g=bias,
    )

    array = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=1.0,
        b_g=np.full(a.shape, bias),
    )

    np.testing.assert_allclose(
        array["pk_gi"](k, a, cosmo=cosmo),
        scalar["pk_gi"](k, a, cosmo=cosmo),
        rtol=1e-10,
        atol=0.0,
    )


def test_pk2d_nla_rejects_incorrect_bias_length(cosmo, grids):
    """Tests that galaxy bias must match the scale-factor grid."""
    bias = np.ones(grids["a_array"].size + 1)

    with pytest.raises(ValueError, match="b_g"):
        ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=bias)


def test_pk2d_nla_rejects_multidimensional_bias(cosmo, grids):
    """Tests that multidimensional galaxy bias arrays are rejected."""
    bias = np.ones((grids["a_array"].size, 1))

    with pytest.raises(ValueError, match="b_g"):
        ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=bias)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_pk2d_nla_rejects_nonfinite_bias_array(cosmo, grids, value):
    """Tests that nonfinite values in galaxy bias arrays are rejected."""
    bias = np.ones_like(grids["a_array"])
    bias[0] = value

    with pytest.raises(ValueError, match="b_g"):
        ia.pk2d_nla(cosmo, **grids, A_IA=1.0, b_g=bias)


@pytest.mark.parametrize("amplitude", [-1.0, 0.0, 1.0, 2.0])
def test_pk2d_nla_constant_tabulated_amplitude(cosmo, grids, amplitude):
    """Tests that constant tabulated IA amplitudes recover scalar amplitudes."""
    z = np.linspace(0.0, 1.0, 20)

    scalar = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=amplitude,
    )

    tabulated = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=(z, np.full_like(z, amplitude)),
    )

    k = grids["k_array"]
    a = grids["a_array"]

    np.testing.assert_allclose(
        tabulated["pk_gi"](k, a, cosmo=cosmo),
        scalar["pk_gi"](k, a, cosmo=cosmo),
        rtol=1e-10,
        atol=1e-12,
    )


def test_pk2d_nla_evolving_amplitude(cosmo, grids):
    """Tests that NLA supports redshift-dependent IA amplitudes."""
    z = np.linspace(0.0, 1.0, 100)
    amplitude = 1.0 + 2.0 * z

    reference = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)

    result = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=(z, amplitude),
    )

    k = grids["k_array"]
    a = grids["a_array"]

    expected_amplitude = 1.0 + 2.0 * (1.0 / a - 1.0)

    expected = expected_amplitude[:, None] * reference["pk_gi"](k, a, cosmo=cosmo)

    np.testing.assert_allclose(
        result["pk_gi"](k, a, cosmo=cosmo),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_pk2d_nla_amplitude_sign_change(cosmo, grids):
    """Tests that evolving IA amplitudes can change sign with redshift."""
    result = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=(
            np.array([0.0, 1.0]),
            np.array([-1.0, 1.0]),
        ),
    )

    power = result["pk_gi"](
        grids["k_array"],
        grids["a_array"],
        cosmo=cosmo,
    )

    assert np.all(power[0] < 0.0)
    assert np.all(power[-1] > 0.0)


def test_pk2d_nla_amplitude_endpoint_continuation(cosmo, grids):
    """Tests that IA amplitudes remain constant outside the tabulated grid."""
    z = np.array([0.25, 0.75])
    amplitude = np.array([1.0, 2.0])

    result = ia.pk2d_nla(
        cosmo,
        **grids,
        A_IA=(z, amplitude),
    )

    reference = ia.pk2d_nla(cosmo, **grids, A_IA=1.0)

    k = grids["k_array"]
    a = grids["a_array"]

    expected_amplitude = np.clip(
        0.5 + 2.0 * (1.0 / a - 1.0),
        1.0,
        2.0,
    )

    expected = expected_amplitude[:, None] * reference["pk_gi"](k, a, cosmo=cosmo)

    np.testing.assert_allclose(
        result["pk_gi"](k, a, cosmo=cosmo),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "amplitude",
    [
        (),
        ([0.0, 1.0],),
        ([0.0], [1.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0, 2.0]),
        ([0.0, 0.0], [1.0, 2.0]),
        ([-0.1, 1.0], [1.0, 2.0]),
        ([0.0, np.nan], [1.0, 2.0]),
        ([0.0, np.inf], [1.0, 2.0]),
        ([0.0, 1.0], [1.0, np.nan]),
        ([0.0, 1.0], [1.0, np.inf]),
        ([[0.0, 1.0]], [[1.0, 2.0]]),
        ([0.0, 1.0], [[1.0], [2.0]]),
    ],
)
def test_pk2d_nla_rejects_invalid_tabulated_amplitude(
    cosmo,
    grids,
    amplitude,
):
    """Tests that invalid tabulated IA amplitudes are rejected."""
    with pytest.raises(ValueError, match="A_IA"):
        ia.pk2d_nla(cosmo, **grids, A_IA=amplitude)
