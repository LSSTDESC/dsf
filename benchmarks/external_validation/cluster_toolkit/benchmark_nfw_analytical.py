"""Compare cluster_toolkit reference profiles with analytical CCL NFW profiles."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pyccl as ccl
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference/nfw_profiles.npz"

H = 0.7
A = 1.0
OMEGA_B = 0.05
QUADRATURE_ORDER = 32


def calculate_profiles(configuration, r, r_edges, omega_m):
    """Calculate analytical NFW profiles using CCL."""
    mass, concentration, _ = configuration

    cosmo = ccl.Cosmology(
        Omega_c=omega_m - OMEGA_B,
        Omega_b=OMEGA_B,
        h=H,
        sigma8=0.8,
        n_s=0.96,
        transfer_function="eisenstein_hu",
    )

    mass_def = ccl.halos.MassDef200m

    profile = ccl.halos.HaloProfileNFW(
        mass_def=mass_def,
        concentration=ccl.halos.ConcentrationConstant(
            c=concentration,
            mass_def=mass_def,
        ),
        fourier_analytic=True,
        projected_analytic=True,
        cumul2d_analytic=True,
        truncated=False,
    )

    mass_ccl = mass / H
    r_ccl = r / H

    rho = profile.real(
        cosmo, r_ccl, mass_ccl, A
    ) / H**2

    sigma = profile.projected(
        cosmo, r_ccl, mass_ccl, A
    ) / (H * 1e12)

    sigma_mean = profile.cumul2d(
        cosmo, r_ccl, mass_ccl, A
    ) / (H * 1e12)

    delta_sigma = sigma_mean - sigma

    nodes, weights = leggauss(QUADRATURE_ORDER)

    lower = r_edges[:-1] ** 2
    upper = r_edges[1:] ** 2

    u = (
        0.5 * (upper + lower)[:, None]
        + 0.5 * (upper - lower)[:, None] * nodes
    )

    radii = np.sqrt(u).ravel() / H

    delta_sigma_nodes = (
        profile.cumul2d(cosmo, radii, mass_ccl, A)
        - profile.projected(cosmo, radii, mass_ccl, A)
    ) / (H * 1e12)

    delta_sigma_binned = (
        0.5
        * delta_sigma_nodes.reshape(-1, QUADRATURE_ORDER)
        @ weights
    )

    return {
        "rho": rho,
        "sigma": sigma,
        "delta_sigma": delta_sigma,
        "delta_sigma_binned": delta_sigma_binned,
    }


def main():
    """Compare native and matched density normalizations."""
    reference = np.load(REFERENCE, allow_pickle=False)

    configurations = reference["configurations"]
    r = reference["r"]
    r_edges = reference["r_edges"]

    rho_critical_ref = float(reference["rho_critical"])
    rho_critical_ccl = ccl.physical_constants.RHO_CRITICAL

    normalization_ratio = (
        rho_critical_ref / rho_critical_ccl
    )

    print("CCL version:", ccl.__version__)
    print("Configurations:", len(configurations))
    print("Reference critical density:", rho_critical_ref)
    print("CCL critical density:", rho_critical_ccl)
    print("Normalization ratio:", normalization_ratio)

    results = {}

    for mode in ("native", "matched"):
        start = perf_counter()
        profiles = []

        for configuration in configurations:
            omega_m = configuration[2]

            if mode == "matched":
                omega_m *= normalization_ratio

            profiles.append(
                calculate_profiles(
                    configuration, r, r_edges, omega_m
                )
            )

        runtime = perf_counter() - start

        print(f"\n{mode.upper()} NORMALIZATION")
        print(f"Runtime: {runtime:.6f} s")
        print("-" * 80)

        for name in profiles[0]:
            prediction = np.stack(
                [profile[name] for profile in profiles]
            )

            expected = reference[name]

            if not np.all(np.isfinite(prediction)):
                raise RuntimeError(
                    f"Non-finite prediction: {mode}, {name}"
                )

            residual = prediction / expected - 1
            absolute = np.abs(residual)

            index = np.unravel_index(
                np.argmax(absolute), absolute.shape
            )

            results[f"{mode}_{name}"] = prediction
            results[f"{mode}_{name}_residual"] = residual

            print(
                f"{name:24s} | "
                f"max={absolute.max():.8e} | "
                f"median={np.median(absolute):.8e} | "
                f"rms={np.sqrt(np.mean(residual**2)):.8e}"
            )

            print(
                "  Worst configuration:",
                configurations[index[0]],
                "| radial index:",
                index[1],
            )

        results[f"{mode}_runtime"] = runtime

    output = ROOT / "reference/nfw_analytical_comparison.npz"

    np.savez_compressed(
        output,
        configurations=configurations,
        r=r,
        r_edges=r_edges,
        h=H,
        a=A,
        quadrature_order=QUADRATURE_ORDER,
        ccl_version=ccl.__version__,
        normalization_ratio=normalization_ratio,
        **results,
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
