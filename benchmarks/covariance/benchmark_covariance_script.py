import time
from pathlib import Path

import numpy as np
import pyccl as ccl

from dsf import Covariance, Tomography

# The fractional difference allowed between the legacy and dsf implementation.
diff_tol = 10**(-2)

DATA_DIR = Path(__file__).resolve().parent


def is_symmetric(a, tol = 10**(-14)):
    return np.all(np.abs(a - a.T) <= tol)

def is_pos_semi_def(x, tol=1e-12):
    """Test that a symmetric matrix is positive semidefinite."""
    eigenvalues = np.linalg.eigvalsh(x)
    scale = np.max(np.abs(eigenvalues))

    if scale == 0.0:
        return True

    return np.min(eigenvalues) >= -tol * scale


z = np.linspace(0.0, 5.0, 1000)

tomography = Tomography(
    lens={
        "survey": "desi",
        "sample": "lrg",
        "role": "lens",
        "overrides": {"bins": {"edges": [0.4, 1.0]}},
    },
    source={
        "survey": "lsst",
        "fraction_mode": "selected",
        "year": "1",
        "role": "source",
    },
    overlap_threshold=0.1,
    source_behind_lens=True,
)

tomo_inputs = tomography.prepare_bins()

# Load the bin edges from the legacy code (Mpc/h)
rp_bin_edges = np.loadtxt(DATA_DIR / "rp_bin_edges.dat")

# Make a CCL cosmology object with the parameters at which we have run the legacy code.
h=0.69
OmB = 0.022/h**2
params = {'OmB':OmB, 'h':h, 'n_s':0.965, 'A_s':2.115 * 10**(-9),'b':2.333, 'OmM': 0.292} 
cosmo = ccl.Cosmology(
    Omega_c=params["OmM"] - params["OmB"],
    Omega_b=params["OmB"],
    h=params["h"],
    A_s=params["A_s"],
    n_s=params["n_s"],
    transfer_function="boltzmann_camb",
    matter_power_spectrum="halofit",
)

# Specifics here are set to match what was provided for the legacy code.
covariance_builder = Covariance(
    cosmo=cosmo,
    tomography=tomo_inputs,
    rp_bin_edges=rp_bin_edges,
    area_deg2=5000.0,
    sigma_e=0.26,
    galaxy_bias=params['b'],
    k=np.geomspace(8e-5, 30.0, 5000),
    # projection={"pi": pi_grid},
    hankel={
        "r_min": 0.6,
        "r_max": 110,
        "k_min": 10**(-4),
        "k_max": 30.0,
        "orders": {"gm": 2, "gg": 2, "cross": 2},
        "n_zeros": 490000, # Starting here after some trial and error.
        "n_zeros_step": 1000,
        "prune_r": 0,
        "verbose": True,
        "max_iterations": 1000,
        "radial_weight_method": "gradient",
        "analytical_binning": False,
        "analytical_noise": False,
        "taper": True,
        "taper_kwargs": {
            "large_k_lower": 10.0,
            "large_k_upper": 30.0,
            "low_k_lower": 8e-5,
            "low_k_upper": 8e-5 * 1.2,
        },
    },
)

start = time.perf_counter()

dsf_cov_dict = covariance_builder.covariance_for_pair(
    lens_bin_index=0,
    source_bin_index=4,
)

elapsed = time.perf_counter() - start

print(f"DSF covariance computation: {elapsed:.3f} s")


# Get the dsf covariance
cov_gm_gm_dsf = dsf_cov_dict['cov_gm_gm']
cov_gg_gg_dsf = dsf_cov_dict['cov_gg_gg']
cov_gm_gg_dsf = dsf_cov_dict['cov_gm_gg']
cov_joint_dsf = dsf_cov_dict['cov_joint']

# Get the diagonal errors.
errors_gm_gm_dsf = covariance_builder.diagonal_error(cov_gm_gm_dsf)
errors_gg_gg_dsf = covariance_builder.diagonal_error(cov_gg_gg_dsf)
errors_gm_gg_dsf = covariance_builder.diagonal_error(cov_gm_gg_dsf)
errors_joint_dsf = covariance_builder.diagonal_error(cov_joint_dsf)

# Start checks
Fail = False # Set this to True if anything is failed.

#### Do basic matrix sanity checks

# Check matrices do not contains NaNs or infs
def test_finite():
   assert np.all(np.isfinite(cov_gm_gm_dsf)) 
   assert np.all(np.isfinite(cov_gg_gg_dsf))
   assert np.all(np.isfinite(cov_gm_gg_dsf))
   assert np.all(np.isfinite(cov_joint_dsf))

# Make sure the covariances are symmetric
# Note we don't use diff_tol here because this
# is a basic numerical check.

def test_symmetric():
    """Test that auto-covariance and joint covariance matrices are symmetric."""
    assert is_symmetric(cov_gm_gm_dsf, tol=1e-12)
    assert is_symmetric(cov_gg_gg_dsf, tol=1e-12)
    assert is_symmetric(cov_joint_dsf, tol=1e-12)

# Make sure the covariances are positive semi-definite.

def test_pos_semi_def():
    assert is_pos_semi_def(cov_gm_gm_dsf)
    assert is_pos_semi_def(cov_gg_gg_dsf)
    assert is_pos_semi_def(cov_joint_dsf)

### Now compare some ingredients:

shot_noise_dsf = dsf_cov_dict['ingredients']['shot_noise'] # (Mpc / h)^3
shape_noise_dsf = dsf_cov_dict['ingredients']['shape_noise'] # (h / Mpc)^2

shot_noise_leg = np.loadtxt(DATA_DIR / "shot_noise_LSSTY1Bin5_DESILRG_legacy.dat")
shape_noise_leg = np.loadtxt(DATA_DIR / "shape_noise_LSSTY1Bin5_DESILRG_legacy.dat")

def test_shot_shape_noise():
   assert np.abs((shot_noise_leg - shot_noise_dsf)/shot_noise_leg)<diff_tol
   assert np.abs((shape_noise_leg - shape_noise_dsf)/shape_noise_leg)<diff_tol

### Now directly compare the legacy and dsf covariance matrices

# We know that there is a slightly different approximatin used
# in calculating the volume associated with the lens sample
# in the legacy code vs DSF, so we need to correct for that.

vol_dsf = dsf_cov_dict['ingredients']['volume'] # (Mpc/h)^3
vol_leg = np.loadtxt(DATA_DIR / "vol_LSSTY1Bin5_DESILRG_legacy.dat")

leg_vol_to_dsf = vol_leg / vol_dsf

cov_gm_gm_leg = leg_vol_to_dsf * np.loadtxt(DATA_DIR / "cov_gmgm_LSSTY1Bin5_DESILRG_legacy.dat")
cov_gg_gg_leg = leg_vol_to_dsf * np.loadtxt(DATA_DIR / "cov_gggg_LSSTY1Bin5_DESILRG_legacy.dat")
cov_gm_gg_leg = leg_vol_to_dsf * np.loadtxt(DATA_DIR / "cov_gmgg_LSSTY1Bin5_DESILRG_legacy.dat")
cov_joint_leg = leg_vol_to_dsf * np.loadtxt(DATA_DIR / "cov_joint_LSSTY1Bin5_DESILRG_legacy.dat")

# Get diagonal errors of the legacy code:
errors_gm_gm_leg = np.sqrt(np.diag(cov_gm_gm_leg))
errors_gg_gg_leg = np.sqrt(np.diag(cov_gg_gg_leg))
errors_gm_gg_leg = np.sqrt(np.diag(cov_gm_gg_leg))
errors_joint_leg = np.sqrt(np.diag(cov_joint_leg))

# Check shapes match
def test_array_shapes():
   assert cov_gm_gm_dsf.shape == cov_gm_gm_leg.shape
   assert cov_gm_gg_dsf.shape == cov_gm_gg_leg.shape
   assert cov_gg_gg_dsf.shape == cov_gg_gg_leg.shape
   assert cov_joint_dsf.shape == cov_joint_leg.shape

# Check diagonal errors
fracdiff_gmgm_error = np.abs((errors_gm_gm_dsf - errors_gm_gm_leg) / errors_gm_gm_leg)
fracdiff_gggg_error = np.abs((errors_gg_gg_dsf - errors_gg_gg_leg) / errors_gg_gg_leg)
fracdiff_gmgg_error = np.abs((errors_gm_gg_dsf - errors_gm_gg_leg) / errors_gm_gg_leg)
fracdiff_joint_error = np.abs((errors_joint_dsf - errors_joint_leg) / errors_joint_leg)

print("\nMaximum fractional differences in diagonal errors:")
print(f"gm-gm: {np.max(fracdiff_gmgm_error):.3e}")
print(f"gg-gg: {np.max(fracdiff_gggg_error):.3e}")
print(f"gm-gg: {np.max(fracdiff_gmgg_error):.3e}")
print(f"joint: {np.max(fracdiff_joint_error):.3e}")

def test_diag_errors_agree():
   assert np.all(fracdiff_gmgm_error<diff_tol)
   assert np.all(fracdiff_gggg_error<diff_tol)
   assert np.all(fracdiff_gmgg_error<diff_tol)
   assert np.all(fracdiff_joint_error<diff_tol)


if __name__ == "__main__":
    tests = [
        test_finite,
        test_symmetric,
        test_pos_semi_def,
        test_shot_shape_noise,
        test_array_shapes,
        test_diag_errors_agree,
    ]

    for test in tests:
        test()
        print(f"PASS: {test.__name__}")

    print("\nAll covariance benchmark checks passed.")
