"""Convergence of the narrow lens-plane magnification approximation."""

from time import perf_counter

import numpy as np
import pyccl as ccl

from dsf.modelling.mag_bias import magnification_shear


cosmo = ccl.CosmologyVanillaLCDM()
cosmo.compute_nonlin_power()

h_ref = cosmo["h"]

zs = np.linspace(0.01, 2.5, 1001)
ns = zs**2 * np.exp(-3.0 * zs)

r = np.geomspace(0.1, 100.0, 50)

widths = [
    1e-2,
    5e-3,
    2e-3,
    1e-3,
    5e-4,
    2e-4,
    1e-4,
]

for z_lens in (0.1, 0.3, 0.6, 1.0):
    a_lens = 1.0 / (1.0 + z_lens)

    distance = ccl.comoving_angular_distance(
        cosmo, a_lens
    )

    theta = np.rad2deg(r / (h_ref * distance))

    print(f"\nLENS REDSHIFT: {z_lens:.2f}")

    for A_IA in (0.0, 1.0):
        print(f"\nA_IA = {A_IA:.1f}")

        results = {}
        runtimes = {}

        for width in widths:
            zl = np.linspace(
                z_lens - 8.0 * width,
                z_lens + 8.0 * width,
                512,
            )

            nl = np.exp(
                -0.5 * ((zl - z_lens) / width)**2
            )

            start = perf_counter()

            result = magnification_shear(
                cosmo,
                theta=theta,
                z_lens=zl,
                nz_lens=nl,
                z_source=zs,
                nz_source=ns,
                alpha_lens=1.5,
                A_IA=A_IA,
            )

            runtimes[width] = perf_counter() - start
            results[width] = result

        reference = results[widths[-1]]
        scale = np.max(np.abs(reference))
        valid = np.abs(reference) > 1e-8 * scale

        print(
            f"{'Width':>12s}"
            f"{'Time [s]':>12s}"
            f"{'Max normalized':>18s}"
            f"{'Max fractional':>18s}"
        )

        for width in widths:
            difference = results[width] - reference

            normalized = (
                np.max(np.abs(difference)) / scale
            )

            fractional = np.max(
                np.abs(
                    difference[valid] / reference[valid]
                )
            )

            print(
                f"{width:12.4e}"
                f"{runtimes[width]:12.4f}"
                f"{normalized:18.6e}"
                f"{fractional:18.6e}"
            )
