"""Scientific benchmark for the pure shape-noise covariance limit."""

import numpy as np
import pytest

from dsf import HankelTransform
from dsf.covariance.ingredients.cov_blocks import (
    delta_sigma_gm_covariance,
)


@pytest.mark.parametrize("k_max", [50.0, 100.0, 200.0])
@pytest.mark.parametrize("pair_noise_scale", [None, 1.0, 1.5])
def test_shape_noise_limit(k_max, pair_noise_scale):
    """Tests that the covariance recovers independent galaxy-pair shape noise."""
    volume = 1e8
    n_lens = 5e-4
    n_source_arcmin2 = 10.0
    dm = 1000.0
    sigma_e = 0.26
    sigma_crit_squared = 1e6

    n_lens_total = n_lens * volume

    n_source_sr = n_source_arcmin2 * (60.0 * 180.0 / np.pi) ** 2
    n_source_2d = n_source_sr / dm**2

    shot_noise = 1.0 / n_lens
    shape_noise = sigma_e**2 / n_source_2d
    legacy_amplitude = shape_noise * sigma_crit_squared

    pair_amplitude = None if pair_noise_scale is None else pair_noise_scale * legacy_amplitude

    edges = np.array([1.0, 2.0, 4.0, 8.0, 16.0])

    hankel = HankelTransform(
        backend="matrix_zeros",
        r_min=edges[0],
        r_max=edges[-1],
        k_min=0.05,
        k_max=k_max,
        orders=(2,),
        n_zeros=int(10 * k_max),
        n_zeros_step=int(10 * k_max),
    )

    k = hankel.backend.k[2]
    pk = np.zeros_like(k)

    _, actual = delta_sigma_gm_covariance(
        hankel,
        k,
        pk,
        pk,
        pk,
        omega_m=0.3,
        rho_crit=0.2775,
        delta_pi_gm_squared_window=500.0,
        sigma_crit_eff_squared=sigma_crit_squared,
        shape_noise=shape_noise,
        shot_noise=shot_noise,
        volume=volume,
        rp_bin_edges=edges,
        analytical_binning=False,
        analytical_noise=False,
        taper=False,
        gkgk_taper=False,
        pair_shape_noise_amplitude=pair_amplitude,
    )

    annular_area = np.pi * np.diff(edges**2)

    expected_amplitude = legacy_amplitude if pair_amplitude is None else pair_amplitude

    expected = expected_amplitude / (n_lens_total * annular_area)

    diagonal_ratio = np.diag(actual) / expected

    normalized = actual / np.sqrt(np.outer(expected, expected))
    off_diagonal = normalized - np.diag(np.diag(normalized))

    print(f"\nk_max={k_max}, pair_noise_scale={pair_noise_scale}")
    print("Expected diagonal:", expected)
    print("Computed diagonal:", np.diag(actual))
    print("Diagonal ratios:", diagonal_ratio)
    print("Maximum diagonal error:", np.max(np.abs(diagonal_ratio - 1.0)))
    print("Maximum normalized off-diagonal:", np.max(np.abs(off_diagonal)))

    assert np.all(np.isfinite(actual))
    assert np.all(np.diag(actual) > 0.0)

    if k_max == 200.0:
        np.testing.assert_allclose(
            np.diag(actual),
            expected,
            rtol=0.02,
            atol=0.0,
        )
        assert np.max(np.abs(off_diagonal)) < 0.02
