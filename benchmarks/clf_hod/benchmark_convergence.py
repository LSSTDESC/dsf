"""Tests of physical spectrum and projection convergence."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from dsf import palette, style
from dsf.hankel.transform import HankelTransform
from dsf.modelling import HaloProfileCacciato

style.apply()

output = Path(__file__).resolve().parent / "figures"
output.mkdir(exist_ok=True)

h = 0.739
omega_m = 0.278
omega_b = 0.02279 / h**2

cosmo = ccl.Cosmology(
    Omega_c=omega_m - omega_b,
    Omega_b=omega_b,
    h=h,
    n_s=0.978,
    sigma8=0.763,
    transfer_function="eisenstein_hu",
    matter_power_spectrum="halofit",
)

mass_def = ccl.halos.MassDef200m

mass_function = ccl.halos.MassFuncTinker10(
    mass_def=mass_def,
)

halo_bias = ccl.halos.HaloBiasTinker10(
    mass_def=mass_def,
)

concentration = ccl.halos.ConcentrationDuffy08(
    mass_def=mass_def,
)

hmc = ccl.halos.HMCalculator(
    mass_function=mass_function,
    halo_bias=halo_bias,
    mass_def=mass_def,
)

samples = (
    ("L2", -19.0, -18.0, 0.047),
    ("L3", -20.0, -19.0, 0.071),
    ("L4", -21.0, -20.0, 0.100),
    ("L5faint", -21.5, -21.0, 0.140),
    ("L5bright", -22.0, -21.5, 0.170),
    ("L6faint", -22.5, -22.0, 0.200),
)

clf_parameters = {
    "log_m1": 11.24,
    "log_l0": 9.95,
    "gamma1": 3.18,
    "gamma2": 0.245,
    "sigma_c": 0.157,
    "alpha_s": -1.18,
    "b0": -1.17,
    "b1": 1.53,
    "b2": -0.217,
    "luminosity_fraction": 0.562,
    "m_reference": 4.76,
}


matter = ccl.halos.HaloProfileNFW(
    mass_def=mass_def,
    concentration=concentration,
    fourier_analytic=True,
)

ht = HankelTransform(backend="fftlog")

r = np.geomspace(0.04, 30.0, 200)

mass_resolutions = (128, 256, 512, 1024)
k_max_values = (1e3, 1e4, 1e5, 1e6)
k_resolutions = (2048, 4096, 8192, 16384)

calculators = {
    n_mass: ccl.halos.HMCalculator(
        mass_function=mass_function,
        halo_bias=halo_bias,
        mass_def=mass_def,
        nM=n_mass,
    )
    for n_mass in mass_resolutions
}


def calculate_spectrum(galaxy, a, k_h, n_mass):
    """Calculate the density-weighted spectrum directly with CCL."""
    calculator = calculators[n_mass]

    power = ccl.halos.halomod_power_spectrum(
        cosmo,
        calculator,
        k_h * h,
        a,
        galaxy,
        prof2=matter,
    )

    rho_m = matter.get_normalization(
        cosmo,
        a,
        hmc=calculator,
    )

    return rho_m * power


def project_spectrum(k_h, power, taper_kwargs=None, use_offset=False):
    """Project a tabulated spectrum using the selected taper."""
    _, result = ht.projected_correlation_interpolated(
        theta=r,
        radial_input=k_h,
        spectrum=power,
        order=2,
        grid_spacing="linear",
        taper=taper_kwargs is not None,
        taper_kwargs=taper_kwargs,
        use_offset=use_offset,
    )

    result *= h / 1e12

    assert np.isfinite(result).all()

    return result


def relative_difference(result, reference):
    """Return the fractional difference from a reference."""
    return (result - reference) / np.maximum(np.abs(reference), 1e-12)


fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for ax, sample in zip(axes.flat, samples, strict=True):
    name, m_bright, m_faint, redshift = sample
    a = 1.0 / (1.0 + redshift)

    galaxy = HaloProfileCacciato(
        **clf_parameters,
        m_bright=m_bright,
        m_faint=m_faint,
        mass_def=mass_def,
        concentration=concentration,
        h_ref=h,
    )

    print(f"\n{name}: z = {redshift:.3f}", flush=True)

    # 1. Halo mass integration convergence.
    k_h = np.geomspace(1e-6, 1e4, 4096)

    taper_kwargs = {
        "large_k_lower": 1e3,
        "large_k_upper": 1e4,
        "low_k_lower": 0.0,
        "low_k_upper": 1e-5,
    }

    mass_results = {}

    for n_mass in mass_resolutions:
        power = calculate_spectrum(galaxy, a, k_h, n_mass)

        mass_results[n_mass] = project_spectrum(
            k_h,
            power,
            taper_kwargs,
        )

    mass_reference = mass_results[1024]

    print("\nHalo mass integration convergence:")

    for n_mass in mass_resolutions:
        residual = relative_difference(
            mass_results[n_mass],
            mass_reference,
        )

        print(f"nM = {n_mass:4d}: {100 * np.max(np.abs(residual)):.6f}%")

    # 2. Physical spectrum boundary convergence.
    boundary_results = {}

    for k_max in k_max_values:
        k_test = np.geomspace(1e-6, k_max, 8192)

        power = calculate_spectrum(
            galaxy,
            a,
            k_test,
            512,
        )

        boundary_results[k_max] = project_spectrum(
            k_test,
            power,
            {
                "large_k_lower": k_max / 10.0,
                "large_k_upper": k_max,
            },
        )

    boundary_reference = boundary_results[1e6]

    print("\nHigh-k boundary convergence:")

    for k_max in k_max_values:
        residual = relative_difference(
            boundary_results[k_max],
            boundary_reference,
        )

        print(f"k_max = {k_max:.0e}: {100 * np.max(np.abs(residual)):.6f}%")

    # 3. Physical spectrum sampling convergence.
    sampling_results = {}

    for resolution in k_resolutions:
        k_test = np.geomspace(1e-6, 1e4, resolution)

        power = calculate_spectrum(
            galaxy,
            a,
            k_test,
            512,
        )

        sampling_results[resolution] = project_spectrum(
            k_test,
            power,
            taper_kwargs,
        )

    sampling_reference = sampling_results[16384]

    print("\nWavenumber sampling convergence:")

    for resolution in k_resolutions:
        residual = relative_difference(
            sampling_results[resolution],
            sampling_reference,
        )

        print(f"n_k = {resolution:5d}: {100 * np.max(np.abs(residual)):.6f}%")

    # 4. FFTLog offset and ringing diagnostics.
    print("\nFFTLog offset diagnostics:")

    offset_results = {}

    for resolution in (2048, 4096, 8192, 16384):
        k_test = np.geomspace(1e-6, 1e4, resolution)
        power = calculate_spectrum(galaxy, a, k_test, 512)

        for use_offset in (False, True):
            offset_results[(resolution, use_offset)] = project_spectrum(
                k_test,
                power,
                taper_kwargs,
                use_offset=use_offset,
            )

    offset_reference = offset_results[(16384, True)]

    for resolution in (2048, 4096, 8192, 16384):
        for use_offset in (False, True):
            residual = relative_difference(
                offset_results[(resolution, use_offset)],
                offset_reference,
            )

            print(
                f"n_k = {resolution:5d}, "
                f"offset = {str(use_offset):5s}: "
                f"{100 * np.max(np.abs(residual)):.6f}%"
            )

    np.savetxt(
        output / f"offset_convergence_{name}.txt",
        np.column_stack(
            [
                r,
                *offset_results.values(),
            ]
        ),
        header=(
            "R nk2048_no_offset nk2048_offset "
            "nk4096_no_offset nk4096_offset "
            "nk8192_no_offset nk8192_offset "
            "nk16384_no_offset nk16384_offset"
        ),
    )

    # Plot boundary convergence.
    for index, k_max in enumerate(k_max_values):
        residual = relative_difference(
            boundary_results[k_max],
            boundary_reference,
        )

        ax.plot(
            r,
            100 * residual,
            color=palette[index],
            label=rf"$k_{{\max}}={k_max:.0e}$",
        )

    ax.axhline(0.0, color="gray", linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.001)
    ax.set_title(rf"{name}, $z={redshift:.3f}$")
    ax.set_xlabel(r"$R\;[h^{-1}\mathrm{Mpc}]$")
    ax.set_ylabel("Fractional difference [%]")
    ax.legend(fontsize=8)

    np.savetxt(
        output / f"convergence_{name}.txt",
        np.column_stack(
            [
                r,
                *mass_results.values(),
                *boundary_results.values(),
                *sampling_results.values(),
            ]
        ),
        header=(
            "R "
            "mass128 mass256 mass512 mass1024 "
            "kmax1e3 kmax1e4 kmax1e5 kmax1e6 "
            "nk2048 nk4096 nk8192 nk16384"
        ),
    )

fig.tight_layout()
fig.savefig(output / "convergence.png")
plt.close(fig)

print("\nPhysical convergence diagnostics completed.")
