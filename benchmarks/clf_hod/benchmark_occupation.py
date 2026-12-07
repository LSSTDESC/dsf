"""Validate CLF halo occupations against independent integrals."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from scipy.integrate import quad
from scipy.special import ndtr

from dsf import palette, style
from dsf.modelling import HaloProfileCacciato

style.apply()

output = Path(__file__).resolve().parent / "figures"
output.mkdir(exist_ok=True)

# Cacciato et al. (2013), Tables 4 and 5.
h = 0.739
m_reference = 4.76

log_m1 = 11.24
log_l0 = 9.95
gamma1 = 3.18
gamma2 = 0.245
sigma_c = 0.157
alpha_s = -1.18
b0 = -1.17
b1 = 1.53
b2 = -0.217

samples = (
    ("L2", -19.0, -18.0, 0.047),
    ("L3", -20.0, -19.0, 0.071),
    ("L4", -21.0, -20.0, 0.100),
    ("L5faint", -21.5, -21.0, 0.140),
    ("L5bright", -22.0, -21.5, 0.170),
    ("L6faint", -22.5, -22.0, 0.200),
)

# Reference masses in h^-1 Msun.
masses = np.geomspace(1e10, 1e16, 300)

# CCL expects masses in Msun.
masses_ccl = masses / h

mass_def = ccl.halos.MassDef200m
concentration = ccl.halos.ConcentrationDuffy08(
    mass_def=mass_def,
)

ratio = masses / 10.0**log_m1

lc = 10.0**log_l0 * ratio**gamma1 / (1.0 + ratio) ** (gamma1 - gamma2)

ls = 0.562 * lc

log_m12 = np.log10(masses / 1e12)

phi_s = 10.0 ** (b0 + b1 * log_m12 + b2 * log_m12**2)


def satellite_integrand(x, alpha):
    """Return the dimensionless satellite luminosity integrand."""
    return x**alpha * np.exp(-(x**2))


fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for i, sample in enumerate(samples):
    color = palette[i % len(palette)]
    linestyle = "-" if i < len(palette) else "--"
    name, m_bright, m_faint, redshift = sample
    a = 1.0 / (1.0 + redshift)

    l_min = 10.0 ** (0.4 * (m_reference - m_faint))
    l_max = 10.0 ** (0.4 * (m_reference - m_bright))

    # Independent analytic central occupation.
    lower = np.log10(l_min / lc) / sigma_c
    upper = np.log10(l_max / lc) / sigma_c

    central_reference = np.where(
        lower > 0.0,
        ndtr(-lower) - ndtr(-upper),
        ndtr(upper) - ndtr(lower),
    )

    # Independent satellite occupation in L/L_s.
    satellite_reference = np.array(
        [
            normalization
            * quad(
                satellite_integrand,
                l_min / scale,
                l_max / scale,
                args=(alpha_s,),
                epsabs=1e-13,
                epsrel=1e-11,
            )[0]
            for scale, normalization in zip(ls, phi_s, strict=True)
        ]
    )

    profile = HaloProfileCacciato(
        mass_def=mass_def,
        concentration=concentration,
        m_bright=m_bright,
        m_faint=m_faint,
        h_ref=h,
        m_reference=m_reference,
        n_m=512,
        log_m1=log_m1,
        log_l0=log_l0,
        gamma1=gamma1,
        gamma2=gamma2,
        sigma_c=sigma_c,
        alpha_s=alpha_s,
        b0=b0,
        b1=b1,
        b2=b2,
        luminosity_fraction=0.562,
    )

    central = profile._Nc(masses_ccl, a)
    satellite = profile._Ns(masses_ccl, a)

    assert np.isfinite(central).all()
    assert np.isfinite(satellite).all()
    assert np.all(central >= 0.0)
    assert np.all(central <= 1.0 + 1e-10)
    assert np.all(satellite >= 0.0)

    print(f"\n{name}: [{m_bright}, {m_faint}]")

    for ax, reference, calculated, component in zip(
        axes,
        (central_reference, satellite_reference),
        (central, satellite),
        ("Central", "Satellite"),
        strict=True,
    ):
        peak = np.max(reference)
        mask = reference > 1e-8 * peak

        relative_error = np.max(np.abs(calculated[mask] / reference[mask] - 1.0))

        absolute_error = np.max(np.abs(calculated - reference))

        print(
            f"{component}: "
            f"max relative error = {relative_error:.6e}, "
            f"max absolute error = {absolute_error:.6e}"
        )

        np.testing.assert_allclose(
            calculated,
            reference,
            rtol=1e-3,
            atol=1e-10 * peak,
        )

        ax.plot(
            masses,
            reference,
            color=color,
            linewidth=2,
            linestyle=linestyle,
            label=name,
        )

        ax.plot(
            masses[::8],
            calculated[::8],
            linestyle="none",
            marker="o",
            markersize=3,
            markerfacecolor="none",
            color=color,
        )

for ax, title in zip(
    axes,
    ("Central occupation", "Satellite occupation"),
    strict=True,
):
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1e4)
    ax.set_xlabel(r"$M\;[h^{-1}M_\odot]$")
    ax.set_ylabel(r"$\langle N\mid M\rangle$")
    ax.legend()

fig.suptitle("Independent CLF integrals (lines) vs DSF (markers)")
fig.tight_layout()
fig.savefig(output / "occupation_comparison.png")
plt.close(fig)

print("\nAll occupation comparisons passed.")
