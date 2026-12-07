"""Validate the Cacciato galaxy-matter power spectrum."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from dsf import Model, palette, style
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


# Benchmark-only profiles for isolating central and satellite terms.
class CentralProfile(HaloProfileCacciato):
    """Retain only central galaxies."""

    def _Ns(self, M, a):
        return np.zeros_like(M, dtype=float)


class SatelliteProfile(HaloProfileCacciato):
    """Retain only satellite galaxies."""

    def _Nc(self, M, a):
        return np.zeros_like(M, dtype=float)


matter = ccl.halos.HaloProfileNFW(
    mass_def=mass_def,
    concentration=concentration,
    fourier_analytic=True,
)

# DSF wavenumbers in h/Mpc; CCL wavenumbers in 1/Mpc.
k_h = np.geomspace(1e-4, 1e2, 512)
k = k_h * h

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for ax, sample in zip(axes.flat, samples, strict=True):
    name, m_bright, m_faint, redshift = sample
    a = 1.0 / (1.0 + redshift)

    parameters = {
        **clf_parameters,
        "m_bright": m_bright,
        "m_faint": m_faint,
    }

    profile_parameters = {
        **parameters,
        "mass_def": mass_def,
        "concentration": concentration,
        "h_ref": h,
    }

    galaxy = HaloProfileCacciato(**profile_parameters)
    central = CentralProfile(**profile_parameters)
    satellite = SatelliteProfile(**profile_parameters)

    n_g = galaxy.get_normalization(cosmo, a, hmc=hmc)
    rho_m = matter.get_normalization(cosmo, a, hmc=hmc)

    normalization = n_g * rho_m

    # One-halo contributions.
    p_cm_1h = (
        hmc.I_0_2(cosmo, k, a, central, prof2=matter, prof_2pt=ccl.halos.Profile2pt())
        / normalization
    )

    p_sm_1h = (
        hmc.I_0_2(cosmo, k, a, satellite, prof2=matter, prof_2pt=ccl.halos.Profile2pt())
        / normalization
    )

    # Two-halo contributions.
    p_lin = ccl.linear_matter_power(cosmo, k, a)

    i_m = hmc.I_1_1(cosmo, k, a, matter)
    i_c = hmc.I_1_1(cosmo, k, a, central)
    i_s = hmc.I_1_1(cosmo, k, a, satellite)

    p_cm_2h = p_lin * i_c * i_m / normalization
    p_sm_2h = p_lin * i_s * i_m / normalization

    p_1h = p_cm_1h + p_sm_1h
    p_2h = p_cm_2h + p_sm_2h
    p_total = p_1h + p_2h

    # Native CCL reference.
    p_ccl = ccl.halos.halomod_power_spectrum(
        cosmo,
        hmc,
        k,
        a,
        galaxy,
        prof2=matter,
    )

    np.testing.assert_allclose(
        p_total,
        p_ccl,
        rtol=1e-10,
        atol=1e-12,
    )

    # DSF public modelling interface.
    a_array = np.unique(np.append(np.linspace(0.7, 1.0, 16), a))

    model = Model(
        k_array=k_h,
        a_array=a_array,
        halo={
            "mass_def": "200m",
            "mass_function": "Tinker10",
            "halo_bias": "Tinker10",
            "concentration": "Duffy08",
        },
        galaxy_profile_class=HaloProfileCacciato,
        galaxy_2pt_class=ccl.halos.Profile2ptHOD,
        galaxy_parameters=parameters,
    )

    spectra = model.power_spectra(cosmo, h_ref=h)
    p_dsf = spectra["pk_gm"](k, a, cosmo)

    np.testing.assert_allclose(
        p_dsf,
        p_ccl,
        rtol=1e-8,
        atol=1e-12,
    )

    # Large-scale two-halo limit.
    b_g = hmc.I_1_1(cosmo, k[0], a, galaxy) / n_g

    large_scale_bias = p_2h[0] / p_lin[0]

    np.testing.assert_allclose(
        large_scale_bias,
        b_g,
        rtol=1e-5,
    )

    assert np.isfinite(p_total).all()
    assert np.all(p_total > 0.0)

    decomposition_error = np.max(np.abs(p_total / p_ccl - 1.0))

    dsf_error = np.max(np.abs(p_dsf / p_ccl - 1.0))

    print(f"\n{name}: z = {redshift:.3f}")
    print(f"Decomposition error: {decomposition_error:.6e}")
    print(f"DSF vs CCL error:    {dsf_error:.6e}")
    print(f"Galaxy bias:         {b_g:.6f}")
    print(f"Two-halo limit:      {large_scale_bias:.6f}")

    # Convert Mpc^3 to (Mpc/h)^3.
    components = (
        (p_total, "Total", palette[0], "-"),
        (p_cm_1h, "1h central", palette[1], "--"),
        (p_sm_1h, "1h satellite", palette[2], "--"),
        (p_cm_2h, "2h central", palette[3], ":"),
        (p_sm_2h, "2h satellite", palette[4], ":"),
    )

    for power, label, color, linestyle in components:
        ax.plot(
            k_h,
            power * h**3,
            label=label,
            color=color,
            linestyle=linestyle,
        )

    ax.plot(
        k_h[::20],
        p_dsf[::20] * h**3,
        linestyle="none",
        marker="o",
        markersize=3,
        markerfacecolor="none",
        color=palette[0],
        label="DSF",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(rf"{name}, $z={redshift:.3f}$")
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$P_{\mathrm{gm}}\;[h^{-3}\mathrm{Mpc}^3]$")
    ax.legend(fontsize=9)

    np.savetxt(
        output / f"power_spectrum_{name}.txt",
        np.column_stack(
            [
                k_h,
                p_cm_1h * h**3,
                p_sm_1h * h**3,
                p_cm_2h * h**3,
                p_sm_2h * h**3,
                p_ccl * h**3,
                p_dsf * h**3,
            ]
        ),
        header=("k_h P_cm_1h P_sm_1h P_cm_2h P_sm_2h P_ccl P_dsf"),
    )

fig.tight_layout()
fig.savefig(output / "power_spectrum_comparison.png")
plt.close(fig)

print("\nAll power spectrum comparisons passed.")
