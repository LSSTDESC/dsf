"""Validate analytical covariance convergence for realistic surveys."""

import argparse
import time
from pathlib import Path

import numpy as np
import pyccl as ccl

from dsf import Covariance, Tomography

path = Path(__file__).resolve().parent
output = path / "figures" / "convergence"
output.mkdir(parents=True, exist_ok=True)

# Match the DESI LRG x LSST Y1 reference configuration.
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
rp_bin_edges = np.loadtxt(path / "rp_bin_edges.dat")

h = 0.69
omega_b = 0.022 / h**2
omega_m = 0.292
galaxy_bias = 2.333

cosmo = ccl.Cosmology(
    Omega_c=omega_m - omega_b,
    Omega_b=omega_b,
    h=h,
    A_s=2.115e-9,
    n_s=0.965,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="halofit",
)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reuse", action="store_true")
parser.add_argument("--extended", action="store_true")
args = parser.parse_args()

# Vary one numerical parameter at a time.
configurations = [
    ("annular", 1e-3, 30.0, 10000),
    ("annular", 1e-3, 60.0, 10000),
    ("analytical", 1e-3, 10.0, 10000),
    ("analytical", 1e-3, 30.0, 10000),
    ("analytical", 1e-3, 60.0, 10000),
    ("analytical", 1e-3, 100.0, 10000),
    ("analytical", 1e-3, 200.0, 10000),
]

if args.extended:
    configurations.extend([
        ("analytical", 3e-4, 100.0, 20000),
        ("analytical", 1e-3, 30.0, 5000),
        ("analytical", 1e-3, 30.0, 20000),
        ("analytical", 3e-4, 30.0, 10000),
        ("analytical", 1e-4, 30.0, 10000),
    ])

blocks = (
    "cov_gm_gm",
    "cov_gg_gg",
    "cov_gm_gg",
    "cov_joint",
)

results = {}

for configuration in configurations:
    method, k_min, k_max, n_k = configuration

    filename = output / (
        f"{method}_kmin{k_min:.0e}_"
        f"kmax{k_max:g}_nk{n_k}.npz"
    )

    if args.reuse or (args.extended and filename.exists()):
        with np.load(filename) as saved:
            results[configuration] = {
                key: saved[key].copy() for key in blocks
            }

        print(f"Loaded: {filename}")
        continue

    n_zeros = int(np.ceil(1.64 * k_max / k_min))

    print(
        f"\n{method}: k_min={k_min:g}, "
        f"k_max={k_max:g}, n_k={n_k}, "
        f"n_zeros={n_zeros}",
        flush=True,
    )

    start = time.perf_counter()

    builder = Covariance(
        cosmo=cosmo,
        tomography=tomo_inputs,
        rp_bin_edges=rp_bin_edges,
        area_deg2=5000.0,
        sigma_e=0.26,
        galaxy_bias=galaxy_bias,
        k=np.geomspace(k_min, k_max, n_k),
        hankel={
            "backend": "matrix_zeros",
            "r_min": 0.6,
            "r_max": 110.0,
            "k_min": k_min,
            "k_max": k_max,
            "orders": {"gm": 2, "gg": 2, "cross": 2},
            "n_zeros": n_zeros,
            "n_zeros_step": 1000,
            "prune_r": 0,
            "verbose": False,
            "max_iterations": 100,
            "analytical_binning": True,
            "analytical_noise": method == "analytical",
            "taper": False,
        },
    )

    initialization_time = time.perf_counter() - start

    start = time.perf_counter()

    result = builder.covariance_for_pair(
        lens_bin_index=0,
        source_bin_index=4,
    )

    projection_time = time.perf_counter() - start

    matrices = {
        key: result[key].copy()
        for key in blocks
    }

    results[configuration] = matrices

    backend = builder.hankel.backend

    pointwise_bytes = sum(
        kernel.nbytes for kernel in backend.j.values()
    )

    annular_bytes = sum(
        edges.nbytes + kernel.nbytes
        for edges, kernel in backend._annular_kernels.values()
    )

    joint = matrices["cov_joint"]
    eigenvalues = np.linalg.eigvalsh(joint)

    finite = all(
        np.isfinite(matrix).all()
        for matrix in matrices.values()
    )

    symmetric = np.allclose(
        joint, joint.T, rtol=1e-12, atol=1e-12
    )

    psd = (
        eigenvalues.min()
        >= -1e-12 * np.abs(eigenvalues).max()
    )

    print(f"Initialization: {initialization_time:.4f} s")
    print(f"Covariance:     {projection_time:.4f} s")
    print(
        f"Total:          "
        f"{initialization_time + projection_time:.4f} s"
    )
    print(f"Actual k_min:   {backend.k[2][0]:.8e}")
    print(f"Actual k_max:   {backend.k[2][-1]:.8e}")
    print(f"Fourier nodes:  {backend.k[2].size}")
    print(f"Pointwise cache: {pointwise_bytes / 2**20:.4f} MiB")
    print(f"Annular cache:   {annular_bytes / 2**20:.4f} MiB")
    print(f"Finite:         {finite}")
    print(f"Symmetric:      {symmetric}")
    print(f"PSD:            {psd}")
    print(f"Min eigenvalue: {eigenvalues.min():.8e}")

    assert finite
    assert symmetric
    assert psd
    assert np.all(np.diag(joint) > 0)
    assert pointwise_bytes == 0
    assert len(backend._annular_kernels) == 1

    np.savez_compressed(
        filename,
        **matrices,
        rp_bin_edges=rp_bin_edges,
        k_min=k_min,
        k_max=k_max,
        actual_k_min=backend.k[2][0],
        actual_k_max=backend.k[2][-1],
        n_k=n_k,
        n_zeros=backend.k[2].size,
        analytical_binning=True,
        analytical_noise=method == "analytical",
        initialization_time=initialization_time,
        projection_time=projection_time,
        pointwise_bytes=pointwise_bytes,
        annular_bytes=annular_bytes,
        eigenvalues=eigenvalues,
    )

    del backend, builder, result


# Compare the high-k sensitivity of each numerical prescription.
comparisons = [
    (
        "Annular_30_vs_60",
        ("annular", 1e-3, 30.0, 10000),
        ("annular", 1e-3, 60.0, 10000),
    ),
    (
        "Analytical_30_vs_60",
        ("analytical", 1e-3, 30.0, 10000),
        ("analytical", 1e-3, 60.0, 10000),
    ),
]

reference = ("analytical", 1e-3, 200.0, 10000)

for k_max in (10.0, 30.0, 60.0, 100.0):
    comparisons.append((
        f"Analytical_{k_max:g}_vs_200",
        ("analytical", 1e-3, k_max, 10000),
        reference,
    ))

if args.extended:
    comparisons.extend([
        (
            "Combined_convergence",
            ("analytical", 1e-3, 30.0, 5000),
            ("analytical", 3e-4, 100.0, 20000),
        ),
        (
            "Sampling_5000_vs_20000",
            ("analytical", 1e-3, 30.0, 5000),
            ("analytical", 1e-3, 30.0, 20000),
        ),
        (
            "Sampling_10000_vs_20000",
            ("analytical", 1e-3, 30.0, 10000),
            ("analytical", 1e-3, 30.0, 20000),
        ),
        (
            "Low_k_1e-3_vs_1e-4",
            ("analytical", 1e-3, 30.0, 10000),
            ("analytical", 1e-4, 30.0, 10000),
        ),
        (
            "Low_k_3e-4_vs_1e-4",
            ("analytical", 3e-4, 30.0, 10000),
            ("analytical", 1e-4, 30.0, 10000),
        ),
    ])

diagnostics = []

print("\nCONVERGENCE DIAGNOSTICS")

for label, current_config, reference_config in comparisons:
    print(f"\n{label}")

    for key in blocks:
        current = results[current_config][key]
        target = results[reference_config][key]
        difference = current - target

        max_error = (
            np.max(np.abs(difference))
            / np.max(np.abs(target))
        )

        frobenius_error = (
            np.linalg.norm(difference)
            / np.linalg.norm(target)
        )

        diagonal_error = np.nan

        if key != "cov_gm_gg":
            diagonal_error = np.max(np.abs(
                np.sqrt(np.diag(current) / np.diag(target))
                - 1.0
            ))

        print(
            f"{key:15s}: "
            f"max normalized={max_error:.8e}, "
            f"Frobenius={frobenius_error:.8e}, "
            f"sigma difference={100 * diagonal_error:.8e}%"
        )

        diagnostics.append((
            label,
            key,
            max_error,
            frobenius_error,
            diagonal_error,
        ))

np.savetxt(
    output / "covariance_convergence.txt",
    np.asarray(diagnostics, dtype=object),
    fmt=["%s", "%s", "%.10e", "%.10e", "%.10e"],
    header=(
        "comparison block max_normalized_error "
        "frobenius_error fractional_sigma_error"
    ),
)

print("\nCovariance convergence benchmark completed.")
