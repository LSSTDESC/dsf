"""Compare additive halo-matter predictions from DSF and cluster_toolkit."""

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pyccl as ccl
from cluster_toolkit import averaging, deltasigma, xi
from numpy.polynomial.legendre import leggauss

import dsf
from dsf import DataVector

ROOT = Path(__file__).resolve().parent

H = 0.7
OMEGA_M = 0.3
OMEGA_B = 0.05
CONCENTRATION = 5.0
BIAS = 2.0
DELTA = 200

RHO_CRITICAL_CT = 2.77533742639e11
RHO_CRITICAL_CCL = ccl.physical_constants.RHO_CRITICAL
RHO_M_CT = RHO_CRITICAL_CT * OMEGA_M

MASSES = (1e12, 1e13, 1e14)
REDSHIFTS = (0.0, 0.5)
SPECTRA = ("linear", "nonlinear")

R = np.geomspace(0.1, 100.0, 200)
R_EDGES = np.geomspace(0.1, 100.0, 31)

R_XI = np.geomspace(1e-4, 1000.0, 4000)
R_SIGMA = np.geomspace(1e-3, 100.0, 2000)
R_AVERAGE = np.geomspace(0.1, 100.0, 2000)

K_CT = np.geomspace(1e-6, 1e4, 10000)
K_DSF = np.geomspace(1e-6, 1e6, 10000)

QUADRATURE_ORDER = 8


def build_cosmologies():
    """Construct the common cosmology and matched NFW normalization."""
    cosmo = ccl.Cosmology(
        Omega_c=OMEGA_M - OMEGA_B,
        Omega_b=OMEGA_B,
        h=H,
        sigma8=0.8,
        n_s=0.96,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )

    cosmo_nfw = ccl.Cosmology(
        Omega_c=(
            OMEGA_M * RHO_CRITICAL_CT / RHO_CRITICAL_CCL
            - OMEGA_B
        ),
        Omega_b=OMEGA_B,
        h=H,
        sigma8=0.8,
        n_s=0.96,
        transfer_function="eisenstein_hu",
    )

    return cosmo, cosmo_nfw


def cluster_toolkit_prediction(mass, a, pk_mm):
    """Calculate pointwise and annular configuration-space predictions."""
    pk = np.ascontiguousarray(
        H**3 * pk_mm(H * K_CT, a),
        dtype=np.float64,
    )

    xi_mm = xi.xi_mm_at_r(
        R_XI,
        K_CT,
        pk,
        N=500,
        step=0.005,
    )

    xi_1h = xi.xi_nfw_at_r(
        R_XI,
        mass,
        CONCENTRATION,
        OMEGA_M,
        delta=DELTA,
    )

    xi_2h = xi.xi_2halo(BIAS, xi_mm)

    xi_total = xi.xi_hm(
        xi_1h,
        xi_2h,
        combination="sum",
    )

    np.testing.assert_allclose(
        xi_total,
        1.0 + xi_1h + xi_2h,
        rtol=1e-10,
        atol=1e-12,
    )

    sigma_1h = deltasigma.Sigma_nfw_at_R(
        R_SIGMA,
        mass,
        CONCENTRATION,
        OMEGA_M,
        delta=DELTA,
    )

    sigma_total = deltasigma.Sigma_at_R(
        R_SIGMA,
        R_XI,
        xi_total,
        mass,
        CONCENTRATION,
        OMEGA_M,
        delta=DELTA,
    )

    results = {}

    for name, sigma in (
        ("one_halo", sigma_1h),
        ("total", sigma_total),
    ):
        results[name] = deltasigma.DeltaSigma_at_R(
            R,
            R_SIGMA,
            sigma,
            mass,
            CONCENTRATION,
            OMEGA_M,
            delta=DELTA,
        )

        dense = deltasigma.DeltaSigma_at_R(
            R_AVERAGE,
            R_SIGMA,
            sigma,
            mass,
            CONCENTRATION,
            OMEGA_M,
            delta=DELTA,
        )

        results[f"{name}_annular"] = (
            averaging.average_profile_in_bins(
                R_EDGES,
                R_AVERAGE,
                dense,
            )
        )

    results["two_halo"] = (
        results["total"] - results["one_halo"]
    )

    results["two_halo_annular"] = (
        results["total_annular"]
        - results["one_halo_annular"]
    )

    return results


def dsf_prediction(mass, a, pk_mm, cosmo, cosmo_nfw):
    """Calculate pointwise and annular Fourier-space predictions."""
    mass_def = ccl.halos.MassDef200m

    profile = ccl.halos.HaloProfileNFW(
        mass_def=mass_def,
        concentration=ccl.halos.ConcentrationConstant(
            c=CONCENTRATION,
            mass_def=mass_def,
        ),
        fourier_analytic=True,
        truncated=False,
    )

    a_arr = np.linspace(0.5, 1.0, 8)
    k_native = H * K_DSF

    pk_1h_arr = np.stack([
        profile.fourier(
            cosmo_nfw,
            k_native,
            mass / H,
            scale_factor,
        )
        for scale_factor in a_arr
    ])

    if not np.all(np.isfinite(pk_1h_arr)):
        raise RuntimeError("Non-finite NFW Fourier profile.")

    if not np.all(pk_1h_arr > 0):
        raise RuntimeError("Non-positive NFW Fourier profile.")

    pk_1h = ccl.Pk2D(
        a_arr=a_arr,
        lk_arr=np.log(k_native),
        pk_arr=np.log(pk_1h_arr),
        is_logp=True,
    )

    pk_2h = (RHO_M_CT * H**2 * BIAS) * pk_mm

    nodes, weights = leggauss(QUADRATURE_ORDER)

    lower = R_EDGES[:-1]**2
    upper = R_EDGES[1:]**2

    radii = np.sqrt(
        0.5 * (upper + lower)[:, None]
        + 0.5 * (upper - lower)[:, None] * nodes
    )

    results = {}

    for name, spectrum in (
        ("one_halo", pk_1h),
        ("two_halo", pk_2h),
    ):
        calculator = DataVector(
            pk2d=spectrum,
            taper=False,
        )

        results[name] = calculator.delta_sigma(
            r=R,
            a=a,
            cosmo=cosmo,
            k=K_DSF,
            h_ref=H,
        )

        values = calculator.delta_sigma(
            r=radii.ravel(),
            a=a,
            cosmo=cosmo,
            k=K_DSF,
            h_ref=H,
        )

        results[f"{name}_annular"] = (
            0.5
            * values.reshape(-1, QUADRATURE_ORDER)
            @ weights
        )

    results["total"] = (
        results["one_halo"] + results["two_halo"]
    )

    results["total_annular"] = (
        results["one_halo_annular"]
        + results["two_halo_annular"]
    )

    return results


def main():
    """Run and save the external halo-matter validation."""
    cosmo, cosmo_nfw = build_cosmologies()

    spectra = {
        "linear": cosmo.get_linear_power(),
        "nonlinear": cosmo.get_nonlin_power(),
    }

    configurations = list(
        product(MASSES, REDSHIFTS, SPECTRA)
    )

    components = (
        "one_halo",
        "two_halo",
        "total",
        "one_halo_annular",
        "two_halo_annular",
        "total_annular",
    )

    results = {
        f"{method}_{component}": []
        for method in ("ct", "dsf")
        for component in components
    }

    ct_times = []
    dsf_times = []

    print("DSF:", dsf.__version__)
    print("CCL:", ccl.__version__)
    print("Configurations:", len(configurations))
    print()

    for mass, z, spectrum in configurations:
        a = 1.0 / (1.0 + z)
        pk_mm = spectra[spectrum]

        start = perf_counter()

        reference = cluster_toolkit_prediction(
            mass, a, pk_mm
        )

        ct_times.append(perf_counter() - start)

        start = perf_counter()

        prediction = dsf_prediction(
            mass, a, pk_mm, cosmo, cosmo_nfw
        )

        dsf_times.append(perf_counter() - start)

        for component in components:
            ref = reference[component]
            pred = prediction[component]

            if not np.all(np.isfinite(ref)):
                raise RuntimeError(
                    f"Non-finite CT {component} prediction."
                )

            if not np.all(np.isfinite(pred)):
                raise RuntimeError(
                    f"Non-finite DSF {component} prediction."
                )

            results[f"ct_{component}"].append(ref)
            results[f"dsf_{component}"].append(pred)

        print(
            f"M={mass:.0e}, z={z:.1f}, "
            f"spectrum={spectrum}"
        )

        for component in ("total", "total_annular"):
            ref = reference[component]
            pred = prediction[component]

            if not np.all(ref > 0):
                raise RuntimeError(
                    f"Non-positive CT {component}."
                )

            residual = pred / ref - 1.0

            normalized_rms = (
                np.linalg.norm(pred - ref)
                / np.linalg.norm(ref)
            )

            print(
                f"  {component:16s} | "
                f"max={np.max(np.abs(residual)):.8e} | "
                f"median={np.median(np.abs(residual)):.8e} | "
                f"norm RMS={normalized_rms:.8e}"
            )

    arrays = {
        name: np.asarray(values)
        for name, values in results.items()
    }

    for component in ("total", "total_annular"):
        arrays[f"{component}_residual"] = (
            arrays[f"dsf_{component}"]
            / arrays[f"ct_{component}"]
            - 1.0
        )

    print()
    print("=" * 75)
    print("GLOBAL RESULTS")
    print("=" * 75)

    for component in ("total", "total_annular"):
        residual = arrays[f"{component}_residual"]
        index = np.unravel_index(
            np.argmax(np.abs(residual)),
            residual.shape,
        )

        print()
        print(component)
        print("Maximum fractional discrepancy:",
              np.max(np.abs(residual)))
        print("Median fractional discrepancy:",
              np.median(np.abs(residual)))
        print("Worst configuration:",
              configurations[index[0]])
        print("Worst radial index:", index[1])

    print()
    print("Total CT runtime:", np.sum(ct_times))
    print("Total DSF runtime:", np.sum(dsf_times))

    output = ROOT / "reference" / "halo_matter_comparison.npz"

    np.savez_compressed(
        output,
        masses=np.array([c[0] for c in configurations]),
        redshifts=np.array([c[1] for c in configurations]),
        spectra=np.array([c[2] for c in configurations]),
        r=R,
        r_edges=R_EDGES,
        r_xi=R_XI,
        r_sigma=R_SIGMA,
        r_average=R_AVERAGE,
        k_ct=K_CT,
        k_dsf=K_DSF,
        h=H,
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        sigma8=0.8,
        n_s=0.96,
        concentration=CONCENTRATION,
        bias=BIAS,
        delta=DELTA,
        truncated=False,
        taper=False,
        ogata_n=500,
        ogata_step=0.005,
        quadrature_order=QUADRATURE_ORDER,
        normalization_ratio=(
            RHO_CRITICAL_CT / RHO_CRITICAL_CCL
        ),
        mass_units="Msun/h",
        radius_units="Mpc/h",
        surface_density_units="Msun h/pc^2",
        distance_convention="comoving",
        cluster_toolkit_revision=(
            "7bbc4264012e6f1e9344c295e841bbcdba9bdb6a"
        ),
        dsf_version=dsf.__version__,
        ccl_version=ccl.__version__,
        numpy_version=np.__version__,
        ct_runtimes=np.asarray(ct_times),
        dsf_runtimes=np.asarray(dsf_times),
        **arrays,
    )

    print()
    print("Saved:", output)
    print(f"Size: {output.stat().st_size / 1024:.2f} KiB")


if __name__ == "__main__":
    main()
