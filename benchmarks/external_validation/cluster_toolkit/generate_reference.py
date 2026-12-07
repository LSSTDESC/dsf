"""Generate independent NFW reference predictions using cluster_toolkit."""

import argparse
import subprocess
from itertools import product
from pathlib import Path
from time import perf_counter

import cluster_toolkit
import numpy as np
from cluster_toolkit import averaging, deltasigma, density

OUTPUT = Path(__file__).resolve().parent / "reference"
OUTPUT.mkdir(parents=True, exist_ok=True)

RHO_CRITICAL = 2.77533742639e11
DELTA = 200

MASSES = np.array([1e12, 1e13, 1e14, 1e15])
CONCENTRATIONS = np.array([3.0, 5.0, 8.0])
OMEGA_M = np.array([0.25, 0.30, 0.35])

R = np.geomspace(0.01, 100.0, 200)
R_EDGES = np.geomspace(0.01, 100.0, 41)

CONFIGURATIONS = np.array(
    list(product(MASSES, CONCENTRATIONS, OMEGA_M))
)

GRID_SIZES = (500, 1000, 2000, 4000)


def generate_profiles(mass, concentration, omega_m, n_grid):
    """Generate pointwise and annular NFW profiles."""
    r_grid = np.geomspace(1e-4, 200.0, n_grid)

    sigma_grid = deltasigma.Sigma_nfw_at_R(
        r_grid, mass, concentration, omega_m, delta=DELTA
    )

    rho = density.rho_nfw_at_r(
        R, mass, concentration, omega_m, delta=DELTA
    )

    sigma = deltasigma.Sigma_nfw_at_R(
        R, mass, concentration, omega_m, delta=DELTA
    )

    delta_sigma = deltasigma.DeltaSigma_at_R(
        R, r_grid, sigma_grid,
        mass, concentration, omega_m, delta=DELTA
    )

    r_average = np.geomspace(
        R_EDGES[0], R_EDGES[-1], n_grid
    )

    delta_sigma_average = deltasigma.DeltaSigma_at_R(
        r_average, r_grid, sigma_grid,
        mass, concentration, omega_m, delta=DELTA
    )

    delta_sigma_binned = averaging.average_profile_in_bins(
        R_EDGES, r_average, delta_sigma_average
    )

    profiles = {
        "rho": rho,
        "sigma": sigma,
        "delta_sigma": delta_sigma,
        "delta_sigma_binned": delta_sigma_binned,
    }

    for name, values in profiles.items():
        if not np.all(np.isfinite(values)):
            raise RuntimeError(
                f"Non-finite {name}: "
                f"M={mass}, c={concentration}, "
                f"Omega_m={omega_m}, n_grid={n_grid}"
            )

        if not np.all(values > 0):
            raise RuntimeError(
                f"Non-positive {name}: "
                f"M={mass}, c={concentration}, "
                f"Omega_m={omega_m}, n_grid={n_grid}"
            )

    return profiles


def main():
    """Generate reference profiles and assess grid convergence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cluster-toolkit-repo",
        type=Path,
        required=True,
        help="Path to the cluster_toolkit Git checkout used for installation.",
    )
    args = parser.parse_args()

    repository = args.cluster_toolkit_repo.expanduser().resolve()

    if not (repository / ".git").exists():
        parser.error("Expected a cluster_toolkit Git checkout.")

    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repository,
        text=True,
    ).strip()

    if status:
        raise RuntimeError(
            "The cluster_toolkit checkout has tracked modifications."
        )

    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        text=True,
    ).strip()

    print("cluster_toolkit:", cluster_toolkit.__file__)
    print("Revision:", revision)
    print("NumPy:", np.__version__)
    print("Configurations:", len(CONFIGURATIONS))
    print()

    results = {}
    runtimes = {}

    for n_grid in GRID_SIZES:
        start = perf_counter()
        profiles = []

        for mass, concentration, omega_m in CONFIGURATIONS:
            profiles.append(
                generate_profiles(
                    mass, concentration, omega_m, n_grid
                )
            )

        results[n_grid] = {
            name: np.stack([profile[name] for profile in profiles])
            for name in profiles[0]
        }

        runtimes[n_grid] = perf_counter() - start

        print(
            f"Grid: {n_grid:5d} | "
            f"Runtime: {runtimes[n_grid]:.4f} s"
        )

    reference = results[GRID_SIZES[-1]]

    print("\nConvergence relative to the finest grid")
    print("-" * 72)

    for n_grid in GRID_SIZES[:-1]:
        for name in ("delta_sigma", "delta_sigma_binned"):
            relative = np.abs(
                results[n_grid][name] / reference[name] - 1
            )

            print(
                f"{n_grid:5d} | {name:24s} | "
                f"max={relative.max():.8e} | "
                f"median={np.median(relative):.8e}"
            )

    filename = OUTPUT / "nfw_profiles.npz"

    data = {
        "configurations": CONFIGURATIONS,
        "configuration_names": np.array(
            ["mass", "concentration", "omega_m"]
        ),
        "r": R,
        "r_edges": R_EDGES,
        "delta": DELTA,
        "mass_definition": "200m",
        "truncated": False,
        "rho_critical": RHO_CRITICAL,
        "mass_units": "Msun/h",
        "radius_units": "Mpc/h",
        "density_units": "Msun h^2/Mpc^3",
        "surface_density_units": "Msun h/pc^2",
        "distance_convention": "comoving",
        "cluster_toolkit_revision": revision,
        "numpy_version": np.__version__,
        "grid_sizes": np.array(GRID_SIZES),
        "sigma_grid_bounds": np.array([1e-4, 200.0]),
        "reference_grid_size": GRID_SIZES[-1],
        "runtimes": np.array(
            [runtimes[n] for n in GRID_SIZES]
        ),
    }

    data.update(reference)

    for n_grid, profiles in results.items():
        for name, values in profiles.items():
            data[f"{name}_{n_grid}"] = values

    np.savez_compressed(filename, **data)

    print("\nSaved:", filename)
    print("File size:", filename.stat().st_size, "bytes")

    for name, values in reference.items():
        print(f"{name:24s}: {values.shape}")


if __name__ == "__main__":
    main()
