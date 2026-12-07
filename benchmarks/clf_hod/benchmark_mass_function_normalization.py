"""Compare CCL and Cacciato halo mass-function prescriptions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from scipy.integrate import quad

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

mf_default = ccl.halos.MassFuncTinker10(
    mass_def=mass_def,
)

mf_normalized = ccl.halos.MassFuncTinker10(
    mass_def=mass_def,
    norm_all_z=True,
)

halo_bias = ccl.halos.HaloBiasTinker10(
    mass_def=mass_def,
)

rho_m = ccl.rho_x(cosmo, 1.0, "matter", is_comoving=True)

redshifts = np.array(
    [
        0.0,
        0.047,
        0.071,
        0.100,
        0.140,
        0.170,
        0.200,
        1.0,
    ]
)

mass = np.geomspace(1e10, 1e16, 512)
nu_grid = np.geomspace(1e-4, 10.0, 512)


def multiplicity_shape(nu, z):
    """Evaluate the shape in Cacciato Equation 61."""
    eta1 = 0.589 * (1 + z) ** 0.20
    eta2 = -0.729 * (1 + z) ** (-0.08)
    eta3 = -0.243 * (1 + z) ** 0.27
    eta4 = 0.864 * (1 + z) ** (-0.01)

    return (1 + (eta1 * nu) ** (-2 * eta2)) * nu ** (2 * eta3) * np.exp(-0.5 * eta4 * nu**2)


def cacciato_bias(nu):
    """Evaluate Cacciato Equation 64."""
    return 1 - nu**0.1325 / (nu**0.1325 + 1.0716) + 0.1830 * nu**1.5 + 0.2652 * nu**2.4


def bias_weighted_shape(nu, z):
    """Evaluate the integrand in Equation 62."""
    return cacciato_bias(nu) * multiplicity_shape(nu, z)


def integrate_peak_height(function, z):
    """Integrate over peak height using logarithmic coordinates."""

    def integrand(log_nu):
        nu = np.exp(log_nu)
        return nu * function(nu, z)

    result, error = quad(
        integrand,
        -120.0,
        np.log(40.0),
        args=(),
        epsabs=1e-11,
        epsrel=1e-11,
        limit=500,
    )

    return result


def cacciato_amplitude(z):
    """Determine the amplitude using Equation 62."""
    return 1 / integrate_peak_height(bias_weighted_shape, z)


def cacciato_threshold(cosmo, a):
    """Evaluate Equation 63 without the growth factor."""
    return 0.15 * (12 * np.pi) ** (2 / 3) * ccl.omega_x(cosmo, a, "matter") ** 0.0055


def explicit_mass_function(mass, a, amplitude, delta_c):
    """Evaluate Equation 60 per logarithmic mass interval."""
    z = 1 / a - 1
    sigma = ccl.sigmaM(cosmo, mass, a)

    step = 1e-4

    sigma_plus = ccl.sigmaM(cosmo, mass * 10**step, a)
    sigma_minus = ccl.sigmaM(cosmo, mass * 10 ** (-step), a)

    derivative = -(np.log(sigma_plus) - np.log(sigma_minus)) / (2 * step)

    nu = delta_c / sigma

    return rho_m / mass * amplitude * nu * multiplicity_shape(nu, z) * derivative


statistics = []

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 8),
    sharex=True,
)

for ax, z in zip(axes.flat, redshifts[1:7], strict=True):
    a = 1 / (1 + z)

    amp_default = 0.368
    amp_normalized = 0.368 * np.exp(z * (-0.158 + 0.0128 * z))
    amp_cacciato = cacciato_amplitude(z)

    delta_c = cacciato_threshold(cosmo, a)

    baseline = mf_default(cosmo, mass, a)
    normalized = mf_normalized(cosmo, mass, a)

    explicit_default = explicit_mass_function(mass, a, amp_default, 1.686)

    explicit_normalized = explicit_mass_function(mass, a, amp_normalized, 1.686)

    np.testing.assert_allclose(
        explicit_default,
        baseline,
        rtol=1e-5,
        atol=0,
    )

    np.testing.assert_allclose(
        explicit_normalized,
        normalized,
        rtol=1e-5,
        atol=0,
    )

    cacciato_norm_only = explicit_mass_function(mass, a, amp_cacciato, 1.686)

    cacciato_full = explicit_mass_function(mass, a, amp_cacciato, delta_c)

    ax.semilogx(
        mass * h,
        100 * (normalized / baseline - 1),
        color=palette[0],
        label="CCL normalized",
    )

    ax.semilogx(
        mass * h,
        100 * (cacciato_norm_only / baseline - 1),
        color=palette[1],
        label="Cacciato normalization",
    )

    ax.semilogx(
        mass * h,
        100 * (cacciato_full / baseline - 1),
        color=palette[2],
        label="Cacciato normalization + threshold",
    )

    ax.axhline(0, color="gray", ls=":")
    ax.set_title(f"z = {z:.3f}")
    ax.set_xlabel(r"$M\ [h^{-1}M_\odot]$")
    ax.set_ylabel("Difference [%]")

axes.flat[0].legend(fontsize=8)

fig.tight_layout()
fig.savefig(
    output / "mass_function_normalization.png",
    dpi=200,
)
plt.close(fig)


for z in redshifts:
    a = 1 / (1 + z)

    amp_default = 0.368
    amp_normalized = 0.368 * np.exp(z * (-0.158 + 0.0128 * z))
    amp_cacciato = cacciato_amplitude(z)

    shape_integral = integrate_peak_height(multiplicity_shape, z)

    weighted_integral = integrate_peak_height(bias_weighted_shape, z)

    delta_c = cacciato_threshold(cosmo, a)

    print(f"\nz = {z:.3f}")
    print(f"  Cacciato delta_c: {delta_c:.10f}")

    for name, amplitude in (
        ("CCL default", amp_default),
        ("CCL normalized", amp_normalized),
        ("Cacciato", amp_cacciato),
    ):
        print(f"  {name}")
        print(f"    Amplitude:      {amplitude:.10f}")
        print(f"    Integral f:     {amplitude * shape_integral:.10f}")
        print(f"    Integral b*f:   {amplitude * weighted_integral:.10f}")

        statistics.append(
            [
                z,
                amplitude,
                amplitude * shape_integral,
                amplitude * weighted_integral,
                delta_c,
            ]
        )

    np.testing.assert_allclose(
        amp_cacciato * weighted_integral,
        1.0,
        rtol=1e-10,
    )


np.savetxt(
    output / "mass_function_normalization_statistics.txt",
    statistics,
    header="z amplitude integral_f integral_bf delta_c",
)


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

amp_default = np.full_like(redshifts, 0.368)

amp_normalized = 0.368 * np.exp(redshifts * (-0.158 + 0.0128 * redshifts))

amp_cacciato = np.array([cacciato_amplitude(z) for z in redshifts])

axes[0].plot(
    redshifts,
    amp_default,
    color=palette[0],
    label="CCL default",
)

axes[0].plot(
    redshifts,
    amp_normalized,
    color=palette[1],
    label="CCL normalized",
)

axes[0].plot(
    redshifts,
    amp_cacciato,
    color=palette[2],
    label="Cacciato",
)

axes[0].set_xlabel("Redshift")
axes[0].set_ylabel(r"$\eta_0(z)$")
axes[0].legend()

for i, z in enumerate([0.0, 0.1, 1.0]):
    a = 1 / (1 + z)

    sigma = ccl.sigmaM(cosmo, mass, a)

    baseline_bias = halo_bias(cosmo, mass, a)

    rounded_bias = cacciato_bias(1.68647019984 / sigma)

    full_bias = cacciato_bias(cacciato_threshold(cosmo, a) / sigma)

    axes[1].semilogx(
        mass * h,
        100 * (rounded_bias / baseline_bias - 1),
        color=palette[i],
        ls="--",
    )

    axes[1].semilogx(
        mass * h,
        100 * (full_bias / baseline_bias - 1),
        color=palette[i],
        label=f"z = {z:.1f}",
    )

axes[1].axhline(0, color="gray", ls=":")
axes[1].set_xlabel(r"$M\ [h^{-1}M_\odot]$")
axes[1].set_ylabel("Halo bias difference [%]")
axes[1].legend()

fig.tight_layout()
fig.savefig(
    output / "normalization_and_bias_comparison.png",
    dpi=200,
)
plt.close(fig)

print("\nMass-function normalization comparisons completed.")
