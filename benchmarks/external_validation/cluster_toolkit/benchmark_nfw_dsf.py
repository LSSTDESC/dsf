"""Validate DSF Fourier projections against independent NFW references."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pyccl as ccl
from numpy.polynomial.legendre import leggauss

import dsf
from dsf import DataVector

ROOT = Path(__file__).resolve().parent

REFERENCE = ROOT / "reference/nfw_profiles.npz"
ANALYTICAL = ROOT / "reference/nfw_analytical_comparison.npz"

H = 0.7
A = 1.0
OMEGA_B = 0.05

FOURIER_CONFIGURATIONS = (
    (1e-6, 1e6, 1000),
    (1e-6, 1e6, 5000),
    (1e-6, 1e6, 10000),
    (1e-6, 1e6, 20000),
    (1e-4, 1e4, 10000),
    (1e-7, 1e7, 10000),
    (1e-7, 1e7, 20000),
)

QUADRATURE_ORDERS = (4, 8, 16, 32)


def build_calculator(configuration, k, normalization_ratio):
    """Build a DSF calculator from the analytical Fourier NFW profile."""
    mass, concentration, omega_m = configuration

    omega_m *= normalization_ratio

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
        truncated=False,
    )

    k_ccl = H * k
    mass_ccl = mass / H

    a_arr = np.linspace(0.5, 1.0, 8)

    fourier_profiles = np.stack([
        profile.fourier(cosmo, k_ccl, mass_ccl, a)
        for a in a_arr
    ])

    if not np.all(np.isfinite(fourier_profiles)):
        raise RuntimeError("Non-finite Fourier NFW profile.")

    if not np.all(fourier_profiles > 0):
        raise RuntimeError(
            "Non-positive Fourier NFW profile. "
            "Check high-k numerical cancellation."
        )

    pk2d = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=np.log(k_ccl),
        pk_arr=np.log(fourier_profiles),
        is_logp=True,
    )

    calculator = DataVector(
        pk2d=pk2d,
        taper=False,
    )

    return cosmo, calculator


def calculate_annular(calculator, cosmo, k, r_edges, order):
    """Calculate area-weighted annular DSF predictions."""
    nodes, weights = leggauss(order)

    lower = r_edges[:-1] ** 2
    upper = r_edges[1:] ** 2

    u = (
        0.5 * (upper + lower)[:, None]
        + 0.5 * (upper - lower)[:, None] * nodes
    )

    radii = np.sqrt(u)

    values = calculator.delta_sigma(
        r=radii.ravel(),
        a=A,
        cosmo=cosmo,
        k=k,
        h_ref=H,
    )

    return 0.5 * (values.reshape(-1, order) @ weights)


def report_residuals(label, prediction, reference, configurations):
    """Report fractional differences against a reference prediction."""
    if not np.all(np.isfinite(prediction)):
        raise RuntimeError(f"Non-finite predictions: {label}")

    residual = prediction / reference - 1
    absolute = np.abs(residual)

    index = np.unravel_index(
        np.argmax(absolute), absolute.shape
    )

    print(
        f"{label:28s} | "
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

    return residual


def main():
    """Compare DSF projections with external and analytical references."""
    reference = np.load(REFERENCE, allow_pickle=False)
    analytical = np.load(ANALYTICAL, allow_pickle=False)

    configurations = reference["configurations"]
    r = reference["r"]
    r_edges = reference["r_edges"]

    normalization_ratio = float(
        analytical["normalization_ratio"]
    )

    print("DSF version:", dsf.__version__)
    print("DSF location:", dsf.__file__)
    print("CCL version:", ccl.__version__)
    print("Configurations:", len(configurations))
    print("Normalization ratio:", normalization_ratio)

    results = {}

    for k_min, k_max, n_k in FOURIER_CONFIGURATIONS:
        label = f"kmin{k_min:.0e}_kmax{k_max:.0e}_nk{n_k}"

        print("\n" + "=" * 80)
        print(label)
        print("=" * 80)

        k = np.geomspace(k_min, k_max, n_k)

        pointwise = []
        annular = {
            order: [] for order in QUADRATURE_ORDERS
        }

        setup_time = 0.0
        projection_time = 0.0
        annular_time = {
            order: 0.0 for order in QUADRATURE_ORDERS
        }

        for configuration in configurations:
            start = perf_counter()

            cosmo, calculator = build_calculator(
                configuration,
                k,
                normalization_ratio,
            )

            setup_time += perf_counter() - start

            start = perf_counter()

            pointwise.append(
                calculator.delta_sigma(
                    r=r,
                    a=A,
                    cosmo=cosmo,
                    k=k,
                    h_ref=H,
                )
            )

            projection_time += perf_counter() - start

            for order in QUADRATURE_ORDERS:
                start = perf_counter()

                annular[order].append(
                    calculate_annular(
                        calculator,
                        cosmo,
                        k,
                        r_edges,
                        order,
                    )
                )

                annular_time[order] += perf_counter() - start

        pointwise = np.stack(pointwise)

        results[f"{label}_pointwise"] = pointwise

        print(f"Setup time: {setup_time:.6f} s")
        print(f"Pointwise projection time: {projection_time:.6f} s")

        results[f"{label}_setup_time"] = setup_time
        results[f"{label}_projection_time"] = projection_time

        results[f"{label}_pointwise_external_residual"] = (
            report_residuals(
                "Pointwise vs cluster_toolkit",
                pointwise,
                reference["delta_sigma"],
                configurations,
            )
        )

        results[f"{label}_pointwise_analytical_residual"] = (
            report_residuals(
                "Pointwise vs analytical CCL",
                pointwise,
                analytical["matched_delta_sigma"],
                configurations,
            )
        )

        for order in QUADRATURE_ORDERS:
            prediction = np.stack(annular[order])
            key = f"{label}_annular_{order}"

            results[key] = prediction
            results[f"{key}_runtime"] = annular_time[order]

            print(f"\nAnnular quadrature order: {order}")
            print(f"Runtime: {annular_time[order]:.6f} s")

            results[f"{key}_external_residual"] = (
                report_residuals(
                    "Annular vs cluster_toolkit",
                    prediction,
                    reference["delta_sigma_binned"],
                    configurations,
                )
            )

            results[f"{key}_analytical_residual"] = (
                report_residuals(
                    "Annular vs analytical CCL",
                    prediction,
                    analytical["matched_delta_sigma_binned"],
                    configurations,
                )
            )

    output = ROOT / "reference/nfw_dsf_comparison.npz"

    np.savez_compressed(
        output,
        configurations=configurations,
        r=r,
        r_edges=r_edges,
        h=H,
        a=A,
        normalization_ratio=normalization_ratio,
        fourier_configurations=np.array(FOURIER_CONFIGURATIONS),
        quadrature_orders=np.array(QUADRATURE_ORDERS),
        dsf_version=dsf.__version__,
        ccl_version=ccl.__version__,
        **results,
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
