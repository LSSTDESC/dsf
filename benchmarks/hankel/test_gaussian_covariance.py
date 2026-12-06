"""Independent analytical benchmarks for Hankel covariance projections."""

import numpy as np
import pytest
from scipy.special import ive

from dsf.hankel.matrix_zeros import HankelMatrixZeros


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "alpha_1, alpha_2",
    [(0.5, 0.5), (0.25, 1.0), (2.0, 3.0)],
)
def test_gaussian_covariance(order, alpha_1, alpha_2):
    """Tests that projected covariance matches the exact Gaussian integral."""
    hankel = HankelMatrixZeros(
        r_min=0.5,
        r_max=10.0,
        k_min=0.01,
        k_max=20.0,
        orders=(order,),
        n_zeros=5000,
    )

    k = hankel.k[order]

    amplitude_1 = 2.0
    amplitude_2 = 3.0

    pk_1 = amplitude_1 * np.exp(-alpha_1 * k**2)
    pk_2 = amplitude_2 * np.exp(-alpha_2 * k**2)

    r, actual = hankel.projected_covariance(
        k_pk=k,
        pk1=pk_1,
        pk2=pk_2,
        order=order,
        taper=False,
    )

    beta = alpha_1 + alpha_2

    r1 = r[:, None]
    r2 = r[None, :]

    argument = r1 * r2 / (2.0 * beta)

    expected = (
        amplitude_1
        * amplitude_2
        / (4.0 * np.pi * beta)
        * np.exp(-((r1 - r2) ** 2) / (4.0 * beta))
        * ive(order, argument)
    )

    scale = np.max(np.abs(expected))
    residual = actual - expected

    print(f"\norder={order}, alpha_1={alpha_1}, alpha_2={alpha_2}")
    print(
        "Maximum normalized absolute error:",
        np.max(np.abs(residual)) / scale,
    )
    print(
        "Relative Frobenius error:",
        np.linalg.norm(residual) / np.linalg.norm(expected),
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-8 * scale,
    )
