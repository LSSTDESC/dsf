"""Independently reconstruct the galaxy halo-model power spectra."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from scipy.integrate import simpson, trapezoid

from dsf import palette, style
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

matter = ccl.halos.HaloProfileNFW(
    mass_def=mass_def,
    concentration=concentration,
)

rho_m = cosmo.rho_x(
    1.0,
    "matter",
    is_comoving=True,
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

k_h = np.geomspace(1e-4, 1e2, 300)
k = k_h * h


def independent_halo_model(
    profile,
    a,
    n_mass,
    *,
    corrected=True,
    integrator=simpson,
):
    """Evaluate explicit halo-model mass integrals."""
    log_mass = np.linspace(8.0, 16.0, n_mass)
    mass = 10**log_mass

    mf = mass_function(cosmo, mass, a)
    bias = halo_bias(cosmo, mass, a)

    def integrate(values):
        return integrator(values, x=log_mass, axis=-1)

    correction_0 = (rho_m - integrate(mf * mass)) / mass[0]

    correction_1 = (rho_m - integrate(mf * bias * mass)) / mass[0]

    def i0(values):
        result = integrate(mf * values)
        if corrected:
            result += correction_0 * values[..., 0]
        return result

    def i1(values):
        result = integrate(mf * bias * values)
        if corrected:
            result += correction_1 * values[..., 0]
        return result

    nc = profile._Nc(mass, a)
    ns = profile._Ns(mass, a)
    ng = nc + ns

    density_c = i0(nc)
    density_s = i0(ns)
    density_g = i0(ng)

    f_sat = density_s / density_g
    m_eff = i0(mass * ng) / density_g
    b_g = i1(ng) / density_g

    # CCL returns arrays with shape (n_mass, n_k).
    # Move the mass axis last for integration.
    u_m = matter.fourier(cosmo, k, mass, a).T / mass

    # The validated baseline uses identical normalized
    # matter and satellite NFW profiles.
    u_s = u_m

    galaxy_kernel = nc + ns * u_s
    matter_kernel = mass * u_m

    # Galaxy-matter one-halo term.
    gm_1h = i0(galaxy_kernel * matter_kernel) / (density_g * rho_m)

    # Galaxy-galaxy factorial pair moment:
    # independent central selection, Poisson satellites.
    galaxy_pairs = 2.0 * nc * ns * u_s + (ns * u_s) ** 2

    gg_1h = i0(galaxy_pairs) / density_g**2

    # Bias-weighted kernels.
    ig = i1(galaxy_kernel) / density_g
    im = i1(matter_kernel) / rho_m

    p_lin = ccl.linear_matter_power(cosmo, k, a)

    gm_2h = p_lin * ig * im
    gg_2h = p_lin * ig**2

    return {
        "density_c": density_c,
        "density_s": density_s,
        "density_g": density_g,
        "f_sat": f_sat,
        "m_eff": m_eff,
        "b_g": b_g,
        "mass_norm": i0(mass) / rho_m,
        "bias_norm": i1(mass) / rho_m,
        "correction_0": correction_0,
        "correction_1": correction_1,
        "gm_1h": gm_1h,
        "gm_2h": gm_2h,
        "gm_total": gm_1h + gm_2h,
        "gg_1h": gg_1h,
        "gg_2h": gg_2h,
        "gg_total": gg_1h + gg_2h,
    }


def native_halo_model(profile, a, n_mass):
    """Evaluate the corresponding native CCL predictions."""
    hmc = ccl.halos.HMCalculator(
        mass_function=mass_function,
        halo_bias=halo_bias,
        mass_def=mass_def,
        log10M_min=8.0,
        log10M_max=16.0,
        nM=n_mass,
        integration_method_M="simpson",
    )

    def occupation_c(mass):
        return profile._Nc(mass, a)

    def occupation_s(mass):
        return profile._Ns(mass, a)

    def occupation_mass(mass):
        return mass * (occupation_c(mass) + occupation_s(mass))

    density_c = hmc.integrate_over_massfunc(
        occupation_c,
        cosmo,
        a,
    )

    density_s = hmc.integrate_over_massfunc(
        occupation_s,
        cosmo,
        a,
    )

    density_g = profile.get_normalization(
        cosmo,
        a,
        hmc=hmc,
    )

    m_eff = (
        hmc.integrate_over_massfunc(
            occupation_mass,
            cosmo,
            a,
        )
        / density_g
    )

    b_g = (
        hmc.I_1_1(
            cosmo,
            1e-5,
            a,
            profile,
        )
        / density_g
    )

    result = {
        "density_c": density_c,
        "density_s": density_s,
        "density_g": density_g,
        "f_sat": density_s / density_g,
        "m_eff": m_eff,
        "b_g": b_g,
    }

    for name, second_profile, pair_profile in (
        ("gm", matter, ccl.halos.Profile2pt()),
        ("gg", profile, ccl.halos.Profile2ptHOD()),
    ):
        for term, one_halo, two_halo in (
            ("1h", True, False),
            ("2h", False, True),
            ("total", True, True),
        ):
            result[f"{name}_{term}"] = ccl.halos.halomod_power_spectrum(
                cosmo,
                hmc,
                k,
                a,
                profile,
                prof2=second_profile,
                prof_2pt=pair_profile,
                get_1h=one_halo,
                get_2h=two_halo,
            )

    return result


def max_error(actual, reference):
    """Return the maximum fractional difference."""
    return np.max(np.abs(np.asarray(actual) / reference - 1.0))


population_keys = (
    "density_c",
    "density_s",
    "density_g",
    "f_sat",
    "m_eff",
    "b_g",
)

spectrum_keys = (
    "gm_1h",
    "gm_2h",
    "gm_total",
    "gg_1h",
    "gg_2h",
    "gg_total",
)

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
fig_corr, axes_corr = plt.subplots(3, 2, figsize=(14, 15))

statistics = []
correction_statistics = []
convergence_statistics = []

for index, (name, bright, faint, z) in enumerate(samples):
    a = 1.0 / (1.0 + z)

    profile = HaloProfileCacciato(
        mass_def=mass_def,
        concentration=concentration,
        m_bright=bright,
        m_faint=faint,
        h_ref=h,
        **clf_parameters,
    )

    print(f"\n{'=' * 70}")
    print(f"{name}: z={z:.3f}")
    print(f"{'=' * 70}")

    reference = independent_halo_model(
        profile,
        a,
        512,
    )

    native = native_halo_model(
        profile,
        a,
        512,
    )

    uncorrected = independent_halo_model(
        profile,
        a,
        512,
        corrected=False,
    )

    np.testing.assert_allclose(
        reference["mass_norm"],
        1.0,
        rtol=1e-12,
    )

    np.testing.assert_allclose(
        reference["bias_norm"],
        1.0,
        rtol=1e-12,
    )

    print("\nNative CCL vs explicit mass integrals:")

    errors = []

    for key in population_keys + spectrum_keys:
        error = max_error(native[key], reference[key])
        errors.append(error)

        print(f"  {key:12s}: {error:.8e}")

        np.testing.assert_allclose(
            native[key],
            reference[key],
            rtol=1e-7,
            atol=0.0,
        )

    statistics.append([z, *errors])

    print("\nNormalization without corrections:")
    print(f"  Matter: {uncorrected['mass_norm']:.8f}")
    print(f"  Bias:   {uncorrected['bias_norm']:.8f}")

    print("\nLow-mass correction coefficients:")
    print(f"  C0: {reference['correction_0']:.8e}")
    print(f"  C1: {reference['correction_1']:.8e}")

    print("\nEffect of omitting corrections:")

    correction_errors = []

    for key in population_keys + spectrum_keys:
        error = max_error(
            uncorrected[key],
            reference[key],
        )

        correction_errors.append(error)
        print(f"  {key:12s}: {100 * error:.8f}%")

    correction_statistics.append(
        [
            z,
            uncorrected["mass_norm"],
            uncorrected["bias_norm"],
            reference["correction_0"],
            reference["correction_1"],
            *correction_errors,
        ]
    )

    # Separate high-resolution trapezoidal quadrature.
    fine_reference = independent_halo_model(
        profile,
        a,
        4097,
        integrator=trapezoid,
    )

    finer_reference = independent_halo_model(
        profile,
        a,
        8193,
        integrator=trapezoid,
    )

    print("\nIndependent quadrature convergence:")

    for n_mass in (128, 256, 512, 1024):
        result = independent_halo_model(
            profile,
            a,
            n_mass,
        )

        errors = [max_error(result[key], finer_reference[key]) for key in spectrum_keys]

        convergence_statistics.append([z, n_mass, *errors])

        print(f"  n_mass={n_mass:4d}: maximum spectrum error={max(errors):.8e}")

    fine_errors = [max_error(fine_reference[key], finer_reference[key]) for key in spectrum_keys]

    print(f"  Trapezoid 4097 vs 8193: {max(fine_errors):.8e}")

    ax = axes.flat[index]
    ax_corr = axes_corr.flat[index]

    for j, key in enumerate(spectrum_keys):
        color = palette[j % len(palette)]

        ax.loglog(
            k_h,
            native[key] * h**3,
            color=color,
            label=key,
        )

        ax.loglog(
            k_h[::15],
            reference[key][::15] * h**3,
            "o",
            color=color,
            markerfacecolor="none",
            markersize=3,
        )

        ax_corr.semilogx(
            k_h,
            100.0 * (uncorrected[key] / reference[key] - 1.0),
            color=color,
            label=key,
        )

    ax.set_title(name)
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$P(k)\;[h^{-3}\mathrm{Mpc}^3]$")
    ax.legend(fontsize=8)

    ax_corr.set_title(name)
    ax_corr.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax_corr.set_ylabel("Uncorrected / corrected - 1 [%]")
    ax_corr.axhline(0.0, color="black", linestyle="--")
    ax_corr.legend(fontsize=8)

    np.savetxt(
        output / f"independent_halo_model_{name}.txt",
        np.column_stack(
            [
                k_h,
                *[native[key] * h**3 for key in spectrum_keys],
                *[reference[key] * h**3 for key in spectrum_keys],
            ]
        ),
        header=(
            "k_h "
            + " ".join(f"native_{key}" for key in spectrum_keys)
            + " "
            + " ".join(f"reference_{key}" for key in spectrum_keys)
        ),
    )

fig.tight_layout()
fig.savefig(
    output / "independent_halo_model.png",
    dpi=200,
)
plt.close(fig)

fig_corr.tight_layout()
fig_corr.savefig(
    output / "halo_normalization_corrections.png",
    dpi=200,
)
plt.close(fig_corr)

np.savetxt(
    output / "independent_halo_model_statistics.txt",
    statistics,
    header="z " + " ".join(population_keys + spectrum_keys),
)

np.savetxt(
    output / "halo_normalization_statistics.txt",
    correction_statistics,
    header=(
        "z mass_norm bias_norm correction_0 correction_1 "
        + " ".join(population_keys + spectrum_keys)
    ),
)

np.savetxt(
    output / "halo_mass_convergence_statistics.txt",
    convergence_statistics,
    header="z n_mass " + " ".join(spectrum_keys),
)

print("\nAll independent halo-model consistency checks passed.")
