"""Numerical convergence of the CCL-native magnification prediction."""

from time import perf_counter

import numpy as np
import pyccl as ccl

from dsf.modelling.mag_bias import magnification_shear


cosmo = ccl.CosmologyVanillaLCDM()
cosmo.compute_nonlin_power()

zl = np.linspace(0.292, 0.308, 512)
zs = np.linspace(0.01, 2.5, 1001)

nl = np.exp(-0.5 * ((zl - 0.3) / 0.001) ** 2)
ns = zs**2 * np.exp(-3.0 * zs)

r = np.geomspace(0.1, 100.0, 50)

h_ref = cosmo["h"]
a_lens = 1.0 / 1.3

distance = ccl.comoving_angular_distance(cosmo, a_lens)
theta = np.rad2deg(r / (h_ref * distance))

inputs = {
    "cosmo": cosmo,
    "theta": theta,
    "z_lens": zl,
    "nz_lens": nl,
    "z_source": zs,
    "nz_source": ns,
    "alpha_lens": 1.5,
    "A_IA": 1.0,
}

baseline = {
    "ell": None,
    "n_samples": 256,
}

start = perf_counter()

reference = magnification_shear(
    **inputs,
    **baseline,
)

elapsed = perf_counter() - start

print("BASELINE")
print(f"Runtime: {elapsed:.4f} s")
print(f"Minimum shear: {reference.min():.8e}")
print(f"Maximum shear: {reference.max():.8e}")

configurations = [
    (
        "legacy grid",
        {
            "ell": np.geomspace(2.0, 1.0e6, 1000),
        },
    ),
    (
        "ell resolution 1000",
        {
            "ell": np.geomspace(2.0, 1.0e7, 1000),
        },
    ),
    (
        "ell resolution 2000",
        {
            "ell": np.geomspace(2.0, 1.0e7, 2000),
        },
    ),
    (
        "ell resolution 4000",
        {
            "ell": np.geomspace(2.0, 1.0e7, 4000),
        },
    ),
    (
        "ell resolution 8000",
        {
            "ell": np.geomspace(2.0, 1.0e7, 8000),
        },
    ),
    (
        "ell max 1e5",
        {
            "ell": np.geomspace(2.0, 1.0e5, 4000),
        },
    ),
    (
        "ell max 1e6",
        {
            "ell": np.geomspace(2.0, 1.0e6, 4000),
        },
    ),
    (
        "kernel samples 128",
        {
            "n_samples": 128,
        },
    ),
    (
        "kernel samples 512",
        {
            "n_samples": 512,
        },
    ),
    (
        "kernel samples 1024",
        {
            "n_samples": 1024,
        },
    ),
    (
        "combined refinement",
        {
            "ell": np.geomspace(2.0, 1.0e7, 8000),
            "n_samples": 1024,
        },
    ),
]


print("\nCONVERGENCE")
print(
    f"{'Configuration':26s}"
    f"{'Time [s]':>12s}"
    f"{'Max normalized':>18s}"
    f"{'Max fractional':>18s}"
    f"{'RMS fractional':>18s}"
    f"{'Worst R':>12s}"
)

scale = np.max(np.abs(reference))
valid = np.abs(reference) > 1e-8 * scale

for name, overrides in configurations:
    settings = {**baseline, **overrides}

    start = perf_counter()

    try:
        result = magnification_shear(
            **inputs,
            **settings,
        )
    except (ValueError, RuntimeError, ccl.CCLError) as error:
        print(f"{name:26s} FAILED: {error}")
        continue

    elapsed = perf_counter() - start

    difference = result - reference

    normalized = np.max(np.abs(difference)) / scale
    fractional = np.abs(difference[valid] / reference[valid])
    rms = np.sqrt(np.mean(fractional**2))
    worst_r = r[valid][np.argmax(fractional)]

    print(
        f"{name:26s}"
        f"{elapsed:12.4f}"
        f"{normalized:18.6e}"
        f"{fractional.max():18.6e}"
        f"{rms:18.6e}"
        f"{worst_r:12.4f}"
    )
