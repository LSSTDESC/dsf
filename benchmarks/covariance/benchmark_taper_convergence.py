"""Validate untapered covariance convergence for realistic survey inputs."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from dsf import Covariance, Tomography, style

path = Path(__file__).resolve().parent
output = path / "figures"
output.mkdir(exist_ok=True)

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
parser.add_argument(
    "--reuse",
    action="store_true",
    help="Reuse previously saved covariance matrices.",
)
args = parser.parse_args()

k_min = 1e-3

configurations = (
    ("gradient", 30.0, 5000),
    ("gradient", 30.0, 10000),
    ("gradient", 60.0, 10000),
    ("voronoi", 30.0, 10000),
    ("voronoi", 60.0, 10000),
)

blocks = (
    "cov_gm_gm",
    "cov_gg_gg",
    "cov_gm_gg",
    "cov_joint",
)

results = {}

for method, k_max, n_k in configurations:
    prefix = "untapered" if method == "gradient" else method
    filename = output / (
        f"covariance_{prefix}_kmax{int(k_max)}_nk{n_k}.npz"
    )

    if args.reuse:
        with np.load(filename) as saved:
            results[(method, k_max, n_k)] = {
                key: saved[key].copy() for key in blocks
            }
        print(f"Loaded: {filename}")
        continue

    n_zeros = int(np.ceil(1.64 * k_max / k_min))

    print(
        f"\nmethod={method}, k_max={k_max}, n_k={n_k}, n_zeros={n_zeros}",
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
            "r_min": 0.6,
            "r_max": 110,
            "k_min": k_min,
            "k_max": k_max,
            "orders": {"gm": 2, "gg": 2, "cross": 2},
            "n_zeros": n_zeros,
            "n_zeros_step": 1000,
            "prune_r": 0,
            "verbose": False,
            "max_iterations": 100,
            "radial_weight_method": method,
            "analytical_binning": False,
            "analytical_noise": False,
            "taper": False,
        },
    )

    result = builder.covariance_for_pair(
        lens_bin_index=0,
        source_bin_index=4,
    )

    elapsed = time.perf_counter() - start

    matrices = {
        key: result[key].copy()
        for key in blocks
    }

    results[(method, k_max, n_k)] = matrices

    joint = matrices["cov_joint"]

    finite = all(
        np.isfinite(matrix).all()
        for matrix in matrices.values()
    )

    symmetric = np.allclose(
        joint, joint.T, rtol=0, atol=1e-12
    )

    eigenvalues = np.linalg.eigvalsh(joint)
    psd = eigenvalues.min() >= -1e-12 * np.abs(eigenvalues).max()

    print(f"Runtime: {elapsed:.3f} s")
    print(f"Finite: {finite}")
    print(f"Symmetric: {symmetric}")
    print(f"PSD: {psd}")
    print(f"Minimum eigenvalue: {eigenvalues.min():.8e}")

    np.savez_compressed(
        filename,
        **matrices,
        rp_bin_edges=rp_bin_edges,
        k_min=k_min,
        k_max=k_max,
        n_k=n_k,
        n_zeros=n_zeros,
        taper=False,
        radial_weight_method=method,
        runtime=elapsed,
        eigenvalues=eigenvalues,
    )

    print(f"Saved: {filename}", flush=True)

    assert finite
    assert symmetric
    assert psd

    del builder, result

print("\nCOVARIANCE CONVERGENCE")

comparisons = (
    ("Gradient sampling", configurations[0], configurations[1]),
    ("Gradient boundary", configurations[1], configurations[2]),
    ("Voronoi boundary", configurations[3], configurations[4]),
)

diagnostics = []

for label, configuration, reference in comparisons:
    print(f"\n{label}: {configuration} vs {reference}")

    for key in blocks:
        current = results[configuration][key]
        target = results[reference][key]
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
            diagonal_error = np.max(
                np.abs(
                    np.sqrt(np.diag(current))
                    / np.sqrt(np.diag(target))
                    - 1.0
                )
            )

        print(
            f"{key:15s}: "
            f"max normalized = {max_error:.8e}, "
            f"Frobenius = {frobenius_error:.8e}, "
            f"diagonal = {diagonal_error:.8e}"
        )

        diagnostics.append(
            (
                label.replace(" ", "_"),
                key,
                max_error,
                frobenius_error,
                diagonal_error,
            )
        )

np.savetxt(
    output / "covariance_taper_convergence.txt",
    np.asarray(diagnostics, dtype=object),
    fmt=["%s", "%s", "%.10e", "%.10e", "%.10e"],
    header=(
        "comparison block max_normalized_error "
        "frobenius_error diagonal_error"
    ),
)

print("\nCovariance convergence diagnostics completed.")


# Compare the radial dependence of the boundary sensitivity.
style.apply()

radii = np.sqrt(rp_bin_edges[:-1] * rp_bin_edges[1:])
columns = [radii]
headers = ["R"]

fig, axes = plt.subplots(
    2, 1, figsize=(8, 7), sharex=True,
    constrained_layout=True,
)

for method in ("gradient", "voronoi"):
    low = results[(method, 30.0, 10000)]
    high = results[(method, 60.0, 10000)]

    for ax, key, label in zip(
        axes,
        ("cov_gm_gm", "cov_gg_gg"),
        ("Galaxy-galaxy lensing", "Galaxy clustering"),
        strict=True,
    ):
        error = 100 * (
            np.sqrt(np.diag(low[key]) / np.diag(high[key])) - 1
        )

        ax.plot(radii, error, marker="o", label=method.capitalize())
        ax.set_title(label)
        ax.set_xscale("log")
        ax.set_ylabel("Uncertainty difference [%]")

        columns.append(error)
        headers.append(f"{method}_{key}")

for ax in axes:
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(-1, color="gray", linestyle="--", linewidth=0.8)
    ax.legend()

axes[-1].set_xlabel(r"$R\,[h^{-1}\mathrm{Mpc}]$")

fig.savefig(
    output / "covariance_radial_weight_convergence.png",
    dpi=200,
)

np.savetxt(
    output / "covariance_radial_weight_convergence.txt",
    np.column_stack(columns),
    header=" ".join(headers),
)

plt.close(fig)
