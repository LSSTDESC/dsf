"""Compare Cacciato CLF–HOD predictions with reconstructed Mandelbaum measurements."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from dsf import DataVector, Model, palette, style
from dsf.modelling import HaloProfileCacciato

style.apply()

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

hmc = ccl.halos.HMCalculator(
    mass_function=mass_function,
    halo_bias=halo_bias,
    nM=512,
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


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--data-dir",
    type=Path,
    required=True,
    help="Path to the cloned mandelbaum-data repository.",
)
parser.add_argument(
    "--eta",
    type=float,
    default=0.0,
    help="Fractional rescaling of the Duffy08 concentration.",
)
args = parser.parse_args()

if not np.isfinite(args.eta) or args.eta <= -1.0:
    parser.error("--eta must be finite and greater than -1.")

output = Path(__file__).resolve().parent / "figures"

if args.eta != 0.0:
    output = output / "concentration_sensitivity" / f"eta_{args.eta:+g}"

output.mkdir(parents=True, exist_ok=True)

concentration = ccl.halos.ConcentrationDuffy08(
    mass_def=mass_def,
    fc_bar=1.0 + args.eta,
)

print(f"Concentration rescaling: eta={args.eta:+.3f}")

data_dir = args.data_dir / "halomass-2006" / "fig2"

matter = ccl.halos.HaloProfileNFW(
    mass_def=mass_def,
    concentration=concentration,
    fourier_analytic=True,
)

k_h = np.geomspace(1e-6, 1e4, 4096)
a_array = np.linspace(0.7, 1.0, 16)
r_theory = np.geomspace(0.04, 2.0, 200)

taper_kwargs = {
    "large_k_lower": 1e3,
    "large_k_upper": 1e4,
    "low_k_lower": 0.0,
    "low_k_upper": 1e-5,
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig_res, axes_res = plt.subplots(2, 3, figsize=(18, 10))

statistics = []
total_chi2 = 0.0
total_points = 0

for ax, ax_res, sample in zip(
    axes.flat,
    axes_res.flat,
    samples,
    strict=True,
):
    name, m_bright, m_faint, redshift = sample
    a = 1.0 / (1.0 + redshift)

    # Load the original early- and late-type measurements.
    early = np.loadtxt(data_dir / f"rebin.lum.all.{name}.highfdev.dat")

    late = np.loadtxt(data_dir / f"rebin.lum.all.{name}.lowfdev.dat")

    assert early.shape == late.shape
    assert early.shape[1] == 3
    assert np.isfinite(early).all()
    assert np.isfinite(late).all()
    assert np.all(early[:, 2] > 0)
    assert np.all(late[:, 2] > 0)

    np.testing.assert_allclose(
        early[:, 0],
        late[:, 0],
    )

    # Convert comoving kpc/h to comoving Mpc/h.
    r_obs = early[:, 0] / 1000.0

    # Reconstruct the combined sample.
    w_early = 1.0 / early[:, 2] ** 2
    w_late = 1.0 / late[:, 2] ** 2

    ds_obs = (w_early * early[:, 1] + w_late * late[:, 1]) / (w_early + w_late)

    ds_error = 1.0 / np.sqrt(w_early + w_late)

    # Apply the radial selection used by Cacciato et al.
    mask = (r_obs > 0.04) & (r_obs < 2.0)

    r_obs = r_obs[mask]
    ds_obs = ds_obs[mask]
    ds_error = ds_error[mask]

    assert r_obs.size == 12

    # Construct the Cacciato galaxy population.
    galaxy = HaloProfileCacciato(
        mass_def=mass_def,
        concentration=concentration,
        h_ref=h,
        m_bright=m_bright,
        m_faint=m_faint,
        **clf_parameters,
    )

    # Use native CCL components through the public DSF API.
    model = Model(
        k_array=k_h,
        a_array=np.unique(np.append(a_array, a)),
        hmc=hmc,
        matter_profile=matter,
        galaxy_profile=galaxy,
        galaxy_2pt=ccl.halos.Profile2ptHOD(),
    )

    calculator = DataVector(
        model=model,
        taper=True,
        taper_kwargs=taper_kwargs,
    )

    # Evaluate the theory at both observed and plotting radii.
    r_all = np.concatenate((r_obs, r_theory))

    ds_all = calculator.delta_sigma(
        r=r_all,
        a=a,
        cosmo=cosmo,
        k=k_h,
        h_ref=h,
    )

    ds_model = ds_all[: r_obs.size]
    ds_curve = ds_all[r_obs.size :]

    assert np.isfinite(ds_all).all()

    # Diagnostic residuals using diagonal measurement errors.
    residual = (ds_model - ds_obs) / ds_error

    chi2 = np.sum(residual**2)
    n_points = r_obs.size

    total_chi2 += chi2
    total_points += n_points

    statistics.append([name, redshift, n_points, chi2, chi2 / n_points])

    print(
        f"{name:9s} "
        f"z={redshift:.3f} "
        f"N={n_points:2d} "
        f"chi2={chi2:10.4f} "
        f"chi2/N={chi2 / n_points:8.4f}",
        flush=True,
    )

    # Signal comparison.
    ax.errorbar(
        r_obs,
        ds_obs,
        yerr=ds_error,
        fmt="o",
        color="black",
        markersize=4,
        capsize=2,
        label="Mandelbaum 2006 (reconstructed)",
    )

    ax.plot(
        r_theory,
        ds_curve,
        color=palette[0],
        linewidth=2,
        label="Cacciato CLF + CCL",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(rf"{name}: ${m_bright:g}<M_r<{m_faint:g}$")

    ax.set_xlabel(r"$R\;[h^{-1}\mathrm{Mpc}]$")
    ax.set_ylabel(r"$\Delta\Sigma\;[hM_\odot\,\mathrm{pc}^{-2}]$")
    ax.legend(fontsize=9)

    # Normalized residuals.
    ax_res.axhspan(-1, 1, color="gray", alpha=0.15)
    ax_res.axhline(0, color="black", linestyle="--")

    ax_res.plot(
        r_obs,
        residual,
        "o-",
        color=palette[1],
        markersize=4,
    )

    ax_res.set_xscale("log")
    ax_res.set_title(name)
    ax_res.set_xlabel(r"$R\;[h^{-1}\mathrm{Mpc}]$")
    ax_res.set_ylabel(
        r"$(\Delta\Sigma_{\rm model}"
        r"-\Delta\Sigma_{\rm obs})/\sigma$"
    )

    # Save reconstructed measurements and predictions.
    np.savetxt(
        output / f"mandelbaum_{name}.txt",
        np.column_stack(
            [
                r_obs,
                ds_obs,
                ds_error,
                ds_model,
                residual,
            ]
        ),
        header=(
            "R[Mpc/h] DeltaSigma_obs[h*Msun/pc^2] "
            "error[h*Msun/pc^2] DeltaSigma_model[h*Msun/pc^2] residual"
        ),
    )

    np.savetxt(
        output / f"mandelbaum_theory_{name}.txt",
        np.column_stack([r_theory, ds_curve]),
        header="R[Mpc/h] DeltaSigma_model[h*Msun/pc^2]",
    )

assert total_points == 72

print("\nCombined observational comparison")
print(f"Total points: {total_points}")
print(f"Diagonal chi2: {total_chi2:.6f}")
print(f"Chi2/N: {total_chi2 / total_points:.6f}")

with (output / "mandelbaum_statistics.txt").open("w") as file:
    file.write("sample redshift N chi2 chi2_per_point\n")

    for name, z, n, chi2, ratio in statistics:
        file.write(f"{name} {z:.6f} {n} {chi2:.8f} {ratio:.8f}\n")

    file.write(f"total nan {total_points} {total_chi2:.8f} {total_chi2 / total_points:.8f}\n")

fig.tight_layout()
fig.savefig(output / "mandelbaum_comparison.png", dpi=200)

fig_res.tight_layout()
fig_res.savefig(output / "mandelbaum_residuals.png", dpi=200)

plt.close(fig)
plt.close(fig_res)
