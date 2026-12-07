"""Independently validate the halo-model ingredients used by DSF."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from scipy.integrate import quad
from scipy.special import spherical_jn

from dsf import palette, style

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

matter = ccl.halos.HaloProfileNFW(
    mass_def=mass_def,
    concentration=concentration,
)

satellite = ccl.halos.HaloProfileHOD(
    mass_def=mass_def,
    concentration=concentration,
    bg_0=1.0,
    bmax_0=1.0,
)

rho_m = cosmo.rho_x(1.0, "matter", is_comoving=True)

mass = np.geomspace(1e10, 1e15, 300) / h
redshifts = (0.0, 0.047, 0.071, 0.1, 0.14, 0.17, 0.2, 1.0)

delta_c_exact = 3.0 / 20.0 * (12.0 * np.pi) ** (2.0 / 3.0)
delta_c_approx = 1.686


def reference_mass_function(mass, a, step=1e-3):
    """Evaluate the Tinker10 mass function for 200m."""
    sigma = ccl.sigmaM(cosmo, mass, a)
    nu = delta_c_approx / sigma

    sigma_plus = ccl.sigmaM(cosmo, mass * 10**step, a)
    sigma_minus = ccl.sigmaM(cosmo, mass * 10 ** (-step), a)

    derivative = (np.log(sigma_minus) - np.log(sigma_plus)) / (2.0 * step)

    alpha = 0.368
    beta = 0.589 * a ** (-0.20)
    gamma = 0.864 * a**0.01
    phi = -0.729 * a**0.08
    eta = -0.243 * a ** (-0.27)

    multiplicity = (
        alpha
        * nu
        * (1.0 + (beta * nu) ** (-2.0 * phi))
        * nu ** (2.0 * eta)
        * np.exp(-gamma * nu**2 / 2.0)
    )

    return rho_m / mass * multiplicity * derivative


def reference_halo_bias(mass, a):
    """Evaluate the Tinker10 halo bias for 200m."""
    nu = delta_c_exact / ccl.sigmaM(cosmo, mass, a)

    y = np.log10(200.0)
    exponential = np.exp(-((4.0 / y) ** 4))

    coefficient_a = 1.0 + 0.24 * y * exponential
    exponent_a = 0.44 * y - 0.88

    coefficient_b = 0.183
    exponent_b = 1.5

    coefficient_c = 0.019 + 0.107 * y + 0.19 * exponential
    exponent_c = 2.4

    return (
        1.0
        - coefficient_a * nu**exponent_a / (nu**exponent_a + delta_c_exact**exponent_a)
        + coefficient_b * nu**exponent_b
        + coefficient_c * nu**exponent_c
    )


def reference_concentration(mass, a):
    """Evaluate the Duffy08 concentration for 200m."""
    return 10.14 * (mass * h / 2e12) ** (-0.081) * a**1.01


def reference_radius(mass):
    """Calculate the comoving spherical overdensity radius."""
    return (3.0 * mass / (4.0 * np.pi * 200.0 * rho_m)) ** (1.0 / 3.0)


def reference_nfw(k, mass, a):
    """Integrate the normalized truncated NFW profile directly."""
    c = reference_concentration(mass, a)
    radius = reference_radius(mass)
    rs = radius / c

    normalization = np.log1p(c) - c / (1.0 + c)

    integral, _ = quad(
        lambda x: x / (1.0 + x) ** 2 * spherical_jn(0, k * rs * x),
        0.0,
        c,
        epsabs=1e-11,
        epsrel=1e-10,
        limit=1000,
    )

    return integral / normalization


def relative_error(actual, reference):
    """Calculate the maximum relative difference."""
    return np.max(np.abs(actual / reference - 1.0))


fig, axes = plt.subplots(2, 3, figsize=(18, 10))

statistics = []

print("CCL version:", ccl.__version__)
print("Comoving matter density:", rho_m)
print()

for index, z in enumerate(redshifts):
    a = 1.0 / (1.0 + z)

    mf_ccl = mass_function(cosmo, mass, a)
    mf_ref = reference_mass_function(mass, a)
    mf_ref_fine = reference_mass_function(mass, a, step=5e-4)

    bias_ccl = halo_bias(cosmo, mass, a)
    bias_ref = reference_halo_bias(mass, a)

    c_ccl = concentration(cosmo, mass, a)
    c_ref = reference_concentration(mass, a)

    radius_ccl = mass_def.get_radius(cosmo, mass, a) / a
    radius_ref = reference_radius(mass)

    errors = [
        relative_error(mf_ccl, mf_ref),
        relative_error(mf_ref, mf_ref_fine),
        relative_error(bias_ccl, bias_ref),
        relative_error(c_ccl, c_ref),
        relative_error(radius_ccl, radius_ref),
    ]

    statistics.append([z, *errors])

    print(f"z = {z:.3f}")
    print(f"  Mass function error:       {errors[0]:.8e}")
    print(f"  Mass derivative convergence: {errors[1]:.8e}")
    print(f"  Halo bias error:           {errors[2]:.8e}")
    print(f"  Concentration error:       {errors[3]:.8e}")
    print(f"  Comoving radius error:     {errors[4]:.8e}")

    color = palette[index % len(palette)]

    for column, (actual, reference, label) in enumerate(
        [
            (mf_ccl, mf_ref, "Mass function"),
            (bias_ccl, bias_ref, "Halo bias"),
            (c_ccl, c_ref, "Concentration"),
        ]
    ):
        axes[0, column].loglog(
            mass * h,
            actual,
            color=color,
            label=f"z={z:g}",
        )

        axes[0, column].loglog(
            mass[::15] * h,
            reference[::15],
            "o",
            color=color,
            markersize=3,
            markerfacecolor="none",
        )

        axes[1, column].semilogx(
            mass * h,
            actual / reference - 1.0,
            color=color,
        )

        axes[0, column].set_title(label)
        axes[1, column].set_ylabel("CCL / reference - 1")

    np.testing.assert_allclose(
        bias_ccl,
        bias_ref,
        rtol=1e-7,
    )

    np.testing.assert_allclose(
        c_ccl,
        c_ref,
        rtol=1e-10,
    )

    np.testing.assert_allclose(
        radius_ccl,
        radius_ref,
        rtol=1e-7,
    )

for ax in axes.flat:
    ax.set_xlabel(r"$M\;[h^{-1}M_\odot]$")

for ax in axes[0]:
    ax.legend(fontsize=8)

for ax in axes[1]:
    ax.axhline(0.0, color="black", linestyle="--")

fig.tight_layout()
fig.savefig(output / "halo_ingredients_comparison.png", dpi=200)
plt.close(fig)

np.savetxt(
    output / "halo_ingredients_statistics.txt",
    statistics,
    header=(
        "z mass_function_error derivative_convergence bias_error concentration_error radius_error"
    ),
)

# Independent NFW Fourier-space validation.

k_h = np.geomspace(1e-4, 1e2, 100)
k = k_h * h

profile_masses = np.geomspace(1e11, 1e15, 5) / h

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

profile_statistics = []

for column, z in enumerate((0.0, 0.1, 1.0)):
    a = 1.0 / (1.0 + z)

    for index, m in enumerate(profile_masses):
        u_ref = np.array([reference_nfw(ki, m, a) for ki in k])

        u_matter = matter.fourier(cosmo, k, m, a) / m

        u_satellite = satellite._usat_fourier(
            cosmo,
            k,
            m,
            a,
        )

        matter_error = relative_error(u_matter, u_ref)
        satellite_error = relative_error(u_satellite, u_ref)

        print(
            f"NFW: z={z:.2f}, M={m * h:.3e}, "
            f"matter={matter_error:.8e}, "
            f"satellite={satellite_error:.8e}"
        )

        profile_statistics.append([z, m * h, matter_error, satellite_error])

        np.testing.assert_allclose(
            u_matter,
            u_ref,
            rtol=1e-6,
            atol=1e-10,
        )

        np.testing.assert_allclose(
            u_satellite,
            u_ref,
            rtol=1e-6,
            atol=1e-10,
        )

        color = palette[index]

        axes[0, column].loglog(
            k_h,
            u_matter,
            color=color,
            label=rf"$M={m * h:.0e}$",
        )

        axes[0, column].loglog(
            k_h[::5],
            u_ref[::5],
            "o",
            color=color,
            markersize=3,
            markerfacecolor="none",
        )

        axes[1, column].semilogx(
            k_h,
            u_matter / u_ref - 1.0,
            color=color,
        )

        axes[1, column].semilogx(
            k_h,
            u_satellite / u_ref - 1.0,
            color=color,
            linestyle="--",
        )

    axes[0, column].set_title(f"z={z:g}")
    axes[0, column].set_ylabel(r"$u(k|M)$")
    axes[0, column].legend(fontsize=8)

    axes[1, column].set_ylabel("CCL / reference - 1")
    axes[1, column].axhline(
        0.0,
        color="black",
        linestyle="--",
    )

for ax in axes.flat:
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")

fig.tight_layout()
fig.savefig(output / "halo_profiles_comparison.png", dpi=200)
plt.close(fig)

np.savetxt(
    output / "halo_profiles_statistics.txt",
    profile_statistics,
    header="z mass matter_error satellite_error",
)

print("\nHalo-ingredient comparisons completed.")
