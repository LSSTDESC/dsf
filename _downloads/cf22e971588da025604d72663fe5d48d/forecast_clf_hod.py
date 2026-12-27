"""Cacciato CLF-HOD Fisher and DALI forecasts with DSF."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from getdist import plots

from dsf import Forecast, Model, Tomography, palette, style
from dsf.modelling import HaloProfileCacciato, make_ccl_cosmology

style.apply()

output = Path(__file__).resolve().parent / "forecast_clf_hod_output"
output.mkdir(parents=True, exist_ok=True)

names = ["log_m1", "b1"]
labels = [
    r"\log_{10}(M_1/[h^{-1}M_\odot])",
    r"b_1",
]

theta0 = np.array([11.24, 1.53])

cosmo = make_ccl_cosmology(
    transfer_function="eisenstein_hu",
    matter_power_spectrum="halofit",
)

model = Model(
    k_array=np.geomspace(1e-4, 1e2, 256),
    a_array=np.linspace(0.3, 1.0, 32),
    galaxy_profile_class=HaloProfileCacciato,
    galaxy_2pt_class=ccl.halos.Profile2ptHOD,
    galaxy_parameters={
        "m_bright": -24.0,
        "m_faint": -19.0,
        "log_m1": theta0[0],
        "b1": theta0[1],
    },
    forecast_parameters=set(names),
)

tomography = Tomography(
    overlap_threshold=1.0,
    source_behind_lens=True,
)

edges = np.geomspace(0.5, 30.0, 16)
radii = np.sqrt(edges[:-1] * edges[1:])

forecast = Forecast(
    cosmo=cosmo,
    model=model,
    tomography=tomography,
    theta0=theta0,
    parameter_names=names,
    r=radii,
    rp_bin_edges=edges,
    area_deg2=5000.0,
    sigma_e=0.26,
    covariance_kwargs={
        "k": np.geomspace(1e-3, 30.0, 5000),
        "hankel": {
            "r_min": 0.1,
            "r_max": 40.0,
            "n_zeros": 5000,
            "taper": False,
        },
    },
)

result = forecast.prepare()
kit = forecast.forecastkit()

fisher = kit.fisher()

dali = kit.dali(forecast_order=2)

print("Selected bin pairs:", result["bin_pairs"])
print("Data vector shape:", result["data_vector"].shape)
print("Covariance shape:", result["cov"].shape)
print("Fisher matrix:\n", fisher)
print("DALI orders:", sorted(dali))

sigma_prior = np.array([0.1, 0.1])
prior_cov = np.diag(sigma_prior**2)

fisher_prior = fisher + np.diag(1.0 / sigma_prior**2)

prior_terms = [
    ("gaussian", {"mean": theta0, "cov": prior_cov}),
]

g_fisher = kit.getdist_fisher_gaussian(
    fisher=fisher,
    names=names,
    labels=labels,
    label="Fisher",
)

g_fisher_prior = kit.getdist_fisher_gaussian(
    fisher=fisher_prior,
    names=names,
    labels=labels,
    label="Fisher + prior",
)

g_dali = kit.getdist_dali_emcee(
    dali=dali,
    forecast_order=2,
    names=names,
    labels=labels,
    label="DALI",
    seed=42,
)

g_dali_prior = kit.getdist_dali_emcee(
    dali=dali,
    forecast_order=2,
    names=names,
    labels=labels,
    label="DALI + prior",
    seed=42,
    prior_terms=prior_terms,
)

comparisons = [
    (
        [g_fisher, g_fisher_prior],
        [palette[1], palette[0]],
        [False, True],
        ["Fisher", "Fisher + prior"],
        "fisher_priors",
    ),
    (
        [g_dali, g_dali_prior],
        [palette[4], palette[3]],
        [False, True],
        ["DALI", "DALI + prior"],
        "dali_priors",
    ),
    (
        [g_fisher, g_dali],
        [palette[1], palette[4]],
        [False, False],
        ["Fisher", "DALI"],
        "fisher_vs_dali",
    ),
]

for samples, colors, filled, legend, filename in comparisons:
    plotter = plots.get_subplot_plotter(width_inch=5)
    plotter.settings.linewidth_contour = 1.5
    plotter.settings.linewidth = 1.5
    plotter.settings.figure_legend_frame = False

    plotter.triangle_plot(
        samples,
        params=names,
        filled=filled,
        contour_colors=colors,
        legend_labels=legend,
    )

    plotter.export(str(output / f"{filename}.png"))
    plt.close("all")

print(f"\nOutput directory: {output}")
