"""Validate the Cacciato excess surface density projection."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from dsf import Model, palette, style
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
k_h = np.geomspace(1e-6, 1e5, 4096)
k = k_h * h

r = np.geomspace(0.04, 30.0, 100)
k_projection = np.geomspace(1e-6, 1e6, 10000)
ht = HankelTransform(backend="fftlog")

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

    pk_ds = spectra["pk_deltasigma"]

    configurations = (
        ("Default", 10.0, 100.0),
        ("Extended A", 100.0, 1000.0),
        ("Extended B", 1000.0, 10000.0),
        ("Extended C", 10000.0, 100000.0),
        ("Untapered", None, None),
    )

    resolutions = (4096, 8192, 16384)

    results = {}

    for resolution in resolutions:
        k_test = np.geomspace(1e-6, 1e5, resolution)
        pk_test = pk_ds(k_test * h, a)

        for label, lower, upper in configurations:
            taper_kwargs = (
                None
                if lower is None
                else {
                    "large_k_lower": lower,
                    "large_k_upper": upper,
                }
            )

            _, ds = ht.projected_correlation_interpolated(
                theta=r,
                radial_input=k_test,
                spectrum=pk_test,
                order=2,
                grid_spacing="linear",
                taper=lower is not None,
                taper_kwargs=taper_kwargs,
            )

            ds *= h / 1e12

            assert np.isfinite(ds).all()

            results[(label, resolution)] = ds

    reference = results[("Untapered", resolutions[-1])]

    print(f"\n{name}: z = {redshift:.3f}")

    print("\nResolution convergence:")

    for label, _, _ in configurations:
        coarse = results[(label, resolutions[-2])]
        fine = results[(label, resolutions[-1])]

        error = np.max(np.abs(coarse - fine) / np.maximum(np.abs(fine), 1e-12))

        print(f"{label:15s}: {error:.6e}")

    print("\nDifference relative to untapered:")

    for index, (label, _, _) in enumerate(configurations):
        ds = results[(label, resolutions[-1])]

        residual = (ds - reference) / np.maximum(np.abs(reference), 1e-12)

        print(
            f"{label:15s}: "
            f"max = {100 * np.max(np.abs(residual)):.6f}%, "
            f"R_min = {100 * residual[0]:+.6f}%"
        )

        ax.plot(
            r,
            100 * residual,
            color=palette[index],
            label=label,
        )

    ax.axhline(0.0, color="gray", linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.001)
    ax.set_title(rf"{name}, $z={redshift:.3f}$")
    ax.set_xlabel(r"$R\;[h^{-1}\mathrm{Mpc}]$")
    ax.set_ylabel("Difference from untapered [%]")
    ax.legend(fontsize=8)

    np.savetxt(
        output / f"taper_convergence_{name}.txt",
        np.column_stack(
            [
                r,
                *[results[(label, resolutions[-1])] for label, _, _ in configurations],
            ]
        ),
        header=("R default extended_a extended_b extended_c untapered"),
    )

fig.tight_layout()
fig.savefig(output / "taper_convergence.png")
plt.close(fig)

print("\nTaper convergence diagnostics completed.")
