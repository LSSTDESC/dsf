"""Calculate galaxy population statistics for the Cacciato CLF."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from lfkit.lf.models.cacciato import (
    cacciato_central_clf,
    cacciato_satellite_clf,
)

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


def mass_weighted_occupation(mass, profile, a):
    """Return the mass-weighted total occupation."""
    return mass * (profile._Nc(mass, a) + profile._Ns(mass, a))


results = []

for name, m_bright, m_faint, redshift in samples:
    a = 1.0 / (1.0 + redshift)

    profile = HaloProfileCacciato(
        mass_def=mass_def,
        concentration=concentration,
        m_bright=m_bright,
        m_faint=m_faint,
        h_ref=h,
        **clf_parameters,
    )

    n_c = hmc.integrate_over_massfunc(
        partial(profile._Nc, a=a),
        cosmo,
        a,
    )

    n_s = hmc.integrate_over_massfunc(
        partial(profile._Ns, a=a),
        cosmo,
        a,
    )

    n_g = n_c + n_s

    normalization = profile.get_normalization(
        cosmo,
        a,
        hmc=hmc,
    )

    np.testing.assert_allclose(
        n_g,
        normalization,
        rtol=1e-10,
    )

    f_sat = n_s / n_g

    m_eff = (
        hmc.integrate_over_massfunc(
            partial(
                mass_weighted_occupation,
                profile=profile,
                a=a,
            ),
            cosmo,
            a,
        )
        / n_g
    )

    b_g = (
        hmc.I_1_1(
            cosmo,
            1e-5,
            a,
            profile,
        )
        / n_g
    )

    assert n_g > 0.0
    assert 0.0 <= f_sat <= 1.0
    assert m_eff > 0.0
    assert b_g > 0.0

    results.append(
        [
            m_bright,
            m_faint,
            redshift,
            n_c / h**3,
            n_s / h**3,
            n_g / h**3,
            f_sat,
            m_eff * h,
            b_g,
        ]
    )

    print(f"\n{name}: z = {redshift:.3f}")
    print(f"Central density:   {n_c / h**3:.6e}")
    print(f"Satellite density: {n_s / h**3:.6e}")
    print(f"Total density:     {n_g / h**3:.6e}")
    print(f"Satellite fraction: {f_sat:.6f}")
    print(f"Effective mass:     {m_eff * h:.6e}")
    print(f"Galaxy bias:        {b_g:.6f}")

results = np.asarray(results)

assert np.isfinite(results).all()

np.savetxt(
    output / "population_statistics.txt",
    results,
    header=("m_bright m_faint redshift n_c_h3 n_s_h3 n_g_h3 f_sat m_eff_hinv b_g"),
)

# Differential luminosity function at reference redshift z=0.1.
a = 1.0 / 1.1
magnitudes = np.linspace(-23.0, -18.0, 200)

central_parameters = {
    key: clf_parameters[key]
    for key in (
        "log_m1",
        "log_l0",
        "gamma1",
        "gamma2",
        "sigma_c",
        "m_reference",
    )
}

satellite_parameters = {key: value for key, value in clf_parameters.items() if key != "sigma_c"}


def differential_clf(mass, magnitude, model, parameters):
    """Evaluate the differential CLF at CCL halo masses."""
    return model(
        magnitude,
        mass * h,
        **parameters,
    )


phi_c = (
    np.array(
        [
            hmc.integrate_over_massfunc(
                partial(
                    differential_clf,
                    magnitude=magnitude,
                    model=cacciato_central_clf,
                    parameters=central_parameters,
                ),
                cosmo,
                a,
            )
            for magnitude in magnitudes
        ]
    )
    / h**3
)

phi_s = (
    np.array(
        [
            hmc.integrate_over_massfunc(
                partial(
                    differential_clf,
                    magnitude=magnitude,
                    model=cacciato_satellite_clf,
                    parameters=satellite_parameters,
                ),
                cosmo,
                a,
            )
            for magnitude in magnitudes
        ]
    )
    / h**3
)

phi_g = phi_c + phi_s
f_sat = phi_s / phi_g

assert np.isfinite(phi_g).all()
assert np.all(phi_g > 0.0)
assert np.all((f_sat >= 0.0) & (f_sat <= 1.0))

np.savetxt(
    output / "luminosity_function.txt",
    np.column_stack(
        [
            magnitudes,
            phi_c,
            phi_s,
            phi_g,
            f_sat,
        ]
    ),
    header="magnitude phi_c phi_s phi_g f_sat",
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(
    magnitudes,
    phi_g,
    color=palette[0],
    label="Total",
)
axes[0].plot(
    magnitudes,
    phi_c,
    color=palette[1],
    linestyle="--",
    label="Central",
)
axes[0].plot(
    magnitudes,
    phi_s,
    color=palette[2],
    linestyle=":",
    label="Satellite",
)

axes[0].set_yscale("log")
axes[0].set_ylabel(r"$\Phi\;[h^3\,\mathrm{Mpc}^{-3}\,\mathrm{mag}^{-1}]$")
axes[0].set_title("Galaxy luminosity function")
axes[0].legend()

axes[2].plot(
    magnitudes,
    f_sat,
    color=palette[0],
    label=r"$z=0.1$",
)

axes[2].scatter(
    np.mean(results[:, :2], axis=1),
    results[:, 6],
    color=palette[1],
    label="Model predictions for SDSS bins",
)

axes[2].set_ylabel(r"$f_{\mathrm{sat}}$")
axes[2].set_ylim(0.0, 0.62)
axes[2].set_title("Satellite fraction")
axes[2].legend()

# Central luminosity relation: Paper I, equation (76).
masses = np.geomspace(10**11.5, 1e15, 300)
ratio = masses / 10 ** clf_parameters["log_m1"]

lc = (
    10 ** clf_parameters["log_l0"]
    * ratio ** clf_parameters["gamma1"]
    / (1.0 + ratio) ** (clf_parameters["gamma1"] - clf_parameters["gamma2"])
)

axes[1].plot(
    np.log10(masses),
    np.log10(lc),
    color=palette[0],
    label="Fiducial CLF",
)

axes[1].set_xlabel(r"$\log_{10}[M/(h^{-1}M_\odot)]$")
axes[1].set_ylabel(r"$\log_{10}[L_c/(h^{-2}L_\odot)]$")
axes[1].set_title("Central luminosity")
axes[1].set_xlim(11.5, 15.0)
axes[1].set_ylim(9.4, 10.9)
axes[1].legend()

np.savetxt(
    output / "central_luminosity.txt",
    np.column_stack([masses, lc]),
    header="mass_hinv central_luminosity_hinv2",
)

for ax in (axes[0], axes[2]):
    ax.set_xlabel(r"$^{0.1}M_r-5\log_{10}h$")

axes[0].set_xlim(-18.0, -23.0)
axes[0].set_ylim(3e-7, 3e-2)
axes[2].set_xlim(-18.0, -22.4)

fig.tight_layout()
fig.savefig(output / "population_comparison.png")
plt.close(fig)

print("\nAll population consistency checks passed.")
