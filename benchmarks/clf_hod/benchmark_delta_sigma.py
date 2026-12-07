"""Validate the Cacciato excess surface density projection."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from scipy.integrate import simpson
from scipy.special import jv

from dsf import DataVector, Model, Projection, palette, style
from dsf.hankel.hankel_utils import apply_taper_spectrum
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
k_h = np.geomspace(1e-6, 1e4, 2048)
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

    # Production DSF projection.
    projection = Projection(pk2d=pk_ds, k=k_projection)

    ds_projection = projection.delta_sigma(
        cosmo=cosmo,
        r=r,
        a=a,
        h_ref=h,
    )

    ds_data_vector = DataVector(model=model).delta_sigma(
        r=r,
        a=a,
        cosmo=cosmo,
        k=k_projection,
        h_ref=h,
    )

    np.testing.assert_allclose(
        ds_projection,
        ds_data_vector,
        rtol=1e-10,
        atol=1e-12,
    )

    # Independent numerical integration of the tapered spectrum.
    # The dense linear grid resolves the oscillatory Bessel kernel.
    direct_results = []

    for n_direct in (25000, 50000):
        k_direct = np.unique(
            np.concatenate(
                [
                    np.geomspace(1e-6, 1.0, 2000),
                    np.linspace(1.0, 100.0, n_direct),
                ]
            )
        )

        pk_direct = apply_taper_spectrum(
            k_direct,
            pk_ds(k_direct * h, a),
        )

        kernel = jv(2, k_direct[:, None] * r[None, :])

        ds_direct = (
            simpson(
                k_direct[:, None] * pk_direct[:, None] * kernel,
                x=k_direct,
                axis=0,
            )
            * h
            / (2.0 * np.pi * 1e12)
        )

        direct_results.append(ds_direct)

    ds_reference = direct_results[-1]

    # FFTLog without the default taper.
    _, ds_untapered = ht.projected_correlation_interpolated(
        theta=r,
        radial_input=k_h,
        spectrum=pk_ds(k_h * h, a),
        order=2,
        grid_spacing="linear",
        taper=False,
    )

    ds_untapered *= h / 1e12

    # Project the four physical components separately.
    powers = (
        p_cm_1h,
        p_sm_1h,
        p_cm_2h,
        p_sm_2h,
    )

    projected_components = []

    for power in powers:
        _, ds_component = ht.projected_correlation_interpolated(
            theta=r,
            radial_input=k_h,
            spectrum=rho_m * power,
            order=2,
            grid_spacing="linear",
            taper=True,
        )

        projected_components.append(ds_component * h / 1e12)

    _, ds_component_total = ht.projected_correlation_interpolated(
        theta=r,
        radial_input=k_h,
        spectrum=rho_m * p_total,
        order=2,
        grid_spacing="linear",
        taper=True,
    )

    ds_component_total *= h / 1e12

    np.testing.assert_allclose(
        np.sum(projected_components, axis=0),
        ds_component_total,
        rtol=1e-8,
        atol=1e-10,
    )

    # Numerical diagnostics.
    assert np.isfinite(ds_reference).all()
    assert np.isfinite(ds_projection).all()
    assert np.isfinite(ds_untapered).all()

    direct_error = np.abs((direct_results[0] - ds_reference) / ds_reference)

    projection_error = np.abs((ds_projection - ds_reference) / ds_reference)

    taper_effect = (ds_projection - ds_untapered) / ds_untapered

    print(f"\n{name}: z = {redshift:.3f}")
    print(f"Direct integration convergence: {direct_error.max():.6e}")
    print(f"FFTLog vs direct integration:   {projection_error.max():.6e}")
    print(f"Maximum apparent taper effect: {np.abs(taper_effect).max():.6e}")

    for radius in (0.04, 0.1, 0.5, 1.0, 2.0, 10.0):
        index = np.argmin(np.abs(r - radius))

        print(
            f"R = {r[index]:.4f}: "
            f"DSF = {ds_projection[index]:.6e}, "
            f"direct = {ds_reference[index]:.6e}, "
            f"untapered = {ds_untapered[index]:.6e}, "
            f"taper effect = {100 * taper_effect[index]:+.3f}%"
        )

    # Plot the total and individual contributions.
    ax.plot(
        r,
        ds_projection,
        color=palette[0],
        label="DSF tapered",
    )

    ax.plot(
        r,
        ds_untapered,
        color="black",
        linestyle="--",
        label="FFTLog untapered",
    )

    ax.scatter(
        r[::5],
        ds_reference[::5],
        s=12,
        facecolors="none",
        edgecolors=palette[0],
        label="Direct integration",
    )

    labels = (
        "1h central",
        "1h satellite",
        "2h central",
        "2h satellite",
    )

    for index, (component, label) in enumerate(zip(projected_components, labels, strict=True)):
        ax.plot(
            r,
            component,
            color=palette[index + 1],
            linestyle=":",
            label=label,
        )

    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_title(rf"{name}, $z={redshift:.3f}$")
    ax.set_xlabel(r"$R\;[h^{-1}\mathrm{Mpc}]$")
    ax.set_ylabel(r"$\Delta\Sigma\;[hM_\odot\,\mathrm{pc}^{-2}]$")
    ax.legend(fontsize=8)

    np.savetxt(
        output / f"delta_sigma_{name}.txt",
        np.column_stack(
            [
                r,
                ds_projection,
                ds_data_vector,
                ds_reference,
                ds_untapered,
                *projected_components,
                direct_error,
                projection_error,
                taper_effect,
            ]
        ),
        header=(
            "R ds_projection ds_data_vector ds_direct "
            "ds_untapered ds_cm_1h ds_sm_1h "
            "ds_cm_2h ds_sm_2h direct_error "
            "projection_error taper_effect"
        ),
    )

fig.tight_layout()
fig.savefig(output / "delta_sigma_comparison.png")
plt.close(fig)

print("\nDelta Sigma diagnostics completed.")
