"""Numerical convergence of theoretical gravitational and IA observables."""

import numpy as np
import pyccl as ccl
from binny.tomography import build_tomography

from dsf import DataVector, Model


def evaluate(
    cosmo,
    *,
    n_lens=51,
    n_source=241,
    n_k=256,
    n_a=32,
    n_hankel=4096,
    k_min=1e-4,
    k_max=1e2,
):
    """Evaluate gravitational and intrinsic alignment observables."""
    zl = np.linspace(0.2, 0.8, n_lens)
    zs = np.linspace(0.1, 2.5, n_source)

    lens = build_tomography(
        zl,
        np.exp(-zl),
        edges=[0.2, 0.8],
        method="specz",
        include_metadata=True,
    )

    source = build_tomography(
        zs,
        zs**2 * np.exp(-3.0 * zs),
        edges=[0.5, 1.0, 2.5],
        method="photoz",
        params={
            "scatter_scale": 0.1,
            "mean_offset": 0.0,
        },
        include_metadata=True,
    )

    tomography = {
        "lens_result": lens,
        "source_result": source,
        "bin_pairs": [(0, 0), (0, 1)],
    }

    model = Model(
        k_array=np.geomspace(1e-4, 1e2, n_k),
        a_array=np.linspace(0.4, 1.0, n_a),
        intrinsic_alignments={"A_IA": 1.0},
    )

    spectra = model.power_spectra(cosmo)

    r = np.array([1.0, 2.0, 5.0, 10.0])
    k = np.geomspace(k_min, k_max, n_hankel)

    gravitational = DataVector(
        pk2d=spectra["pk_deltasigma"],
    ).stacked_delta_sigma(
        r,
        tomography,
        cosmo,
        k=k,
    )

    total = DataVector(
        pk2d=spectra["pk_deltasigma"],
        pk_gi=spectra["pk_gi"],
    ).stacked_delta_sigma(
        r,
        tomography,
        cosmo,
        k=k,
    )

    return {
        "gravitational": gravitational,
        "intrinsic": total - gravitational,
        "total": total,
    }


def compare(coarse, fine):
    """Report absolute and normalized convergence differences."""
    for name in ("gravitational", "intrinsic", "total"):
        difference = np.abs(coarse[name] - fine[name])
        scale = np.max(np.abs(fine[name]))

        relative = np.max(difference) / scale

        print(
            f"  {name:15s}"
            f" max abs = {np.max(difference):.6e}"
            f" normalized = {relative:.6e}"
        )


def main():
    """Evaluate convergence along each numerical sampling dimension."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )

    baseline = evaluate(cosmo)

    print("\nBaseline observables")
    for name, values in baseline.items():
        print(f"{name}: {values}")

    settings = {
        "n_lens": (101, 201),
        "n_source": (481, 961),
        "n_k": (512, 1024),
        "n_a": (64, 128),
        "n_hankel": (8192, 16384),
    }

    for parameter, (medium, fine) in settings.items():
        intermediate = evaluate(cosmo, **{parameter: medium})
        refined = evaluate(cosmo, **{parameter: fine})

        print(f"\n{parameter}: baseline -> {medium}")
        compare(baseline, intermediate)

        print(f"\n{parameter}: {medium} -> {fine}")
        compare(intermediate, refined)


if __name__ == "__main__":
    main()
