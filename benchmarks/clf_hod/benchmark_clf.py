"""Validate LFKit against the published Cacciato CLF equations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lfkit.lf.models.cacciato import (
    cacciato_central_clf,
    cacciato_satellite_clf,
)

from dsf import palette, style

style.apply()

output = Path(__file__).resolve().parent / "figures"
output.mkdir(exist_ok=True)

# Cacciato et al. (2013), Table 5.
log_m1 = 11.24
log_l0 = 9.95
gamma1 = 3.18
gamma2 = 0.245
sigma_c = 0.157
alpha_s = -1.18
b0 = -1.17
b1 = 1.53
b2 = -0.217
m_reference = 4.76

masses = np.array([1e11, 1e12, 1e13, 1e14, 1e15])
magnitudes = np.linspace(-25.0, -15.0, 1000)

# Luminosities in h^-2 solar luminosities.
luminosities = 10.0 ** (0.4 * (m_reference - magnitudes))

# Absolute Jacobian |dL/dMagnitude|.
jacobian = 0.4 * np.log(10.0) * luminosities

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for mass, color in zip(masses, palette[: len(masses)], strict=True):
    # Paper I, equation (76).
    ratio = mass / 10.0**log_m1
    lc = 10.0**log_l0 * ratio**gamma1 / (1.0 + ratio) ** (gamma1 - gamma2)

    # Paper I, equations (77) and (79).
    ls = 0.562 * lc
    log_m12 = np.log10(mass / 1e12)

    phi_s = 10.0 ** (b0 + b1 * log_m12 + b2 * log_m12**2)

    # Paper I, equation (73): central CLF per luminosity.
    central_reference = np.exp(-0.5 * (np.log10(luminosities / lc) / sigma_c) ** 2) / (
        np.sqrt(2.0 * np.pi) * sigma_c * np.log(10.0) * luminosities
    )

    # Paper I, equation (74): satellite CLF per luminosity.
    satellite_reference = (
        phi_s / ls * (luminosities / ls) ** alpha_s * np.exp(-((luminosities / ls) ** 2))
    )

    # Convert from per luminosity to per magnitude.
    central_reference *= jacobian
    satellite_reference *= jacobian

    central_lfkit = cacciato_central_clf(
        magnitudes,
        mass,
        log_m1=log_m1,
        log_l0=log_l0,
        gamma1=gamma1,
        gamma2=gamma2,
        sigma_c=sigma_c,
        m_reference=m_reference,
    )

    satellite_lfkit = cacciato_satellite_clf(
        magnitudes,
        mass,
        log_m1=log_m1,
        log_l0=log_l0,
        gamma1=gamma1,
        gamma2=gamma2,
        alpha_s=alpha_s,
        b0=b0,
        b1=b1,
        b2=b2,
        luminosity_fraction=0.562,
        m_reference=m_reference,
    )

    print(f"\nHalo mass: {mass:.2e} h^-1 Msun")

    label = rf"$10^{{{np.log10(mass):.0f}}}$"

    for ax, reference, calculated, name in zip(
        axes,
        (central_reference, satellite_reference),
        (central_lfkit, satellite_lfkit),
        ("Central", "Satellite"),
        strict=True,
    ):
        assert np.isfinite(calculated).all()
        assert np.all(calculated >= 0.0)

        peak = np.max(reference)
        mask = reference > 1e-12 * peak

        relative_error = np.max(np.abs(calculated[mask] / reference[mask] - 1.0))

        print(f"{name} maximum relative error: {relative_error:.6e}")

        np.testing.assert_allclose(
            calculated,
            reference,
            rtol=1e-10,
            atol=1e-14 * peak,
        )

        ax.plot(
            magnitudes,
            reference,
            color=color,
            linewidth=2,
            label=label,
        )

        ax.plot(
            magnitudes[::25],
            calculated[::25],
            linestyle="none",
            marker="o",
            markersize=3,
            markerfacecolor="none",
            color=color,
        )

for ax, title in zip(axes, ("Central CLF", "Satellite CLF"), strict=True):
    ax.set_title(title)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1e4)
    ax.set_xlabel(r"$^{0.1}M_r-5\log_{10}h$")
    ax.set_ylabel(r"$\Phi\;[\mathrm{mag}^{-1}]$")
    ax.legend(
        title=r"$M\;[h^{-1}M_\odot]$",
        fontsize=10,
    )

fig.suptitle("Cacciato equations (lines) vs LFKit (markers)")
fig.tight_layout()

fig.savefig(output / "clf_comparison.png")
plt.close(fig)

print("\nAll CLF comparisons passed.")
