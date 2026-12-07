"""Benchmark covariance runtime and peak resident memory."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyccl as ccl

from dsf import Covariance, Tomography

METHODS = {
    "gradient": (False, False, "gradient"),
    "voronoi": (False, False, "voronoi"),
    "annular": (True, False, "voronoi"),
    "analytical": (True, True, "voronoi"),
}


def peak_memory_mib():
    """Return peak resident process memory in MiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def run_case(method, repeats):
    """Measure one covariance prescription."""
    path = Path(__file__).resolve().parent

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

    analytical_binning, analytical_noise, radial_method = METHODS[method]

    k_min = 1e-3
    k_max = 30.0
    n_k = 5000
    n_zeros = int(np.ceil(1.64 * k_max / k_min))

    baseline_rss = peak_memory_mib()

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
            "radial_weight_method": radial_method,
            "analytical_binning": analytical_binning,
            "analytical_noise": analytical_noise,
            "taper": False,
        },
    )

    initialization = time.perf_counter() - start

    start = time.perf_counter()

    result = builder.covariance_for_pair(
        lens_bin_index=0,
        source_bin_index=4,
    )

    cold = time.perf_counter() - start
    cold_peak_rss = peak_memory_mib()

    reference = result["cov_joint"].copy()

    assert np.isfinite(reference).all()
    np.testing.assert_allclose(
        reference, reference.T, rtol=1e-12, atol=1e-12
    )

    eigenvalues = np.linalg.eigvalsh(reference)
    assert eigenvalues.min() > 0

    del result

    warm_times = []

    for _ in range(repeats):
        start = time.perf_counter()

        result = builder.covariance_for_pair(
            lens_bin_index=0,
            source_bin_index=4,
        )

        warm_times.append(time.perf_counter() - start)

        np.testing.assert_allclose(
            result["cov_joint"],
            reference,
            rtol=1e-12,
            atol=1e-12,
        )

        del result

    backend = builder.hankel.backend

    pointwise_bytes = sum(
        kernel.nbytes for kernel in backend.j.values()
    )

    annular_bytes = sum(
        edges.nbytes + kernel.nbytes
        for edges, kernel in backend._annular_kernels.values()
    )

    return {
        "method": method,
        "initialization_s": initialization,
        "cold_s": cold,
        "warm_median_s": float(np.median(warm_times)),
        "total_cold_s": initialization + cold,
        "baseline_rss_mib": baseline_rss,
        "cold_peak_rss_mib": cold_peak_rss,
        "peak_rss_mib": peak_memory_mib(),
        "pointwise_mib": pointwise_bytes / 2**20,
        "annular_mib": annular_bytes / 2**20,
        "n_radial": int(backend.r[2].size),
        "n_fourier": int(backend.k[2].size),
        "condition_number": float(
            eigenvalues.max() / eigenvalues.min()
        ),
        "min_eigenvalue": float(eigenvalues.min()),
    }


def main():
    """Run isolated covariance performance benchmarks."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)

    args = parser.parse_args()

    if args.runs < 1 or args.repeats < 1:
        parser.error("Runs and repeats must be positive.")

    if args.method:
        print(json.dumps(run_case(args.method, args.repeats)))
        return

    env = os.environ.copy()

    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[name] = "1"

    results = []

    for run in range(args.runs):
        for method in METHODS:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--method",
                    method,
                    "--repeats",
                    str(args.repeats),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )

            result = json.loads(
                completed.stdout.strip().splitlines()[-1]
            )

            result["run"] = run + 1
            results.append(result)

            print(
                f"{method:12s} | run={run + 1} | "
                f"cold={result['total_cold_s']:.4f} s | "
                f"warm={result['warm_median_s']:.4f} s | "
                f"peak={result['peak_rss_mib']:.2f} MiB",
                flush=True,
            )

    print("\nMEDIAN PERFORMANCE")
    print("=" * 75)

    metrics = (
        "initialization_s",
        "cold_s",
        "warm_median_s",
        "total_cold_s",
        "cold_peak_rss_mib",
        "peak_rss_mib",
        "pointwise_mib",
        "annular_mib",
        "condition_number",
    )

    for method in METHODS:
        subset = [
            result for result in results
            if result["method"] == method
        ]

        print(f"\n{method}")

        for metric in metrics:
            value = np.median([
                result[metric] for result in subset
            ])
            print(f"{metric:24s}: {value:.8g}")

    output = (
        Path(__file__).resolve().parent
        / "figures"
        / "convergence"
        / "performance.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
