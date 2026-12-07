"""Plot external NFW validation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dsf import style

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

style.apply(fontsize=13)

REFERENCE = np.load(
    ROOT / "reference/nfw_profiles.npz",
    allow_pickle=False,
)

ANALYTICAL = np.load(
    ROOT / "reference/nfw_analytical_comparison.npz",
    allow_pickle=False,
)

DSF = np.load(
    ROOT / "reference/nfw_dsf_comparison.npz",
    allow_pickle=False,
)

DEFAULT = "kmin1e-06_kmax1e+06_nk10000"

CONFIGURATIONS = REFERENCE["configurations"]
R = REFERENCE["r"]
R_EDGES = REFERENCE["r_edges"]
R_CENTERS = np.sqrt(R_EDGES[:-1] * R_EDGES[1:])

MASSES = np.unique(CONFIGURATIONS[:, 0])

R_LABEL = r"$R\ [h^{-1}\mathrm{Mpc}]$"
DS_LABEL = r"$\Delta\Sigma\ [hM_\odot\,\mathrm{pc}^{-2}]$"
RESIDUAL_LABEL = r"$\Delta\Sigma/\Delta\Sigma_{\rm CT}-1$"

SELECTED = np.flatnonzero(
    np.isclose(CONFIGURATIONS[:, 1], 5.0)
    & np.isclose(CONFIGURATIONS[:, 2], 0.30)
)

for dataset in (ANALYTICAL, DSF):
    for key in ("configurations", "r", "r_edges"):
        np.testing.assert_array_equal(
            dataset[key], REFERENCE[key]
        )


def save(fig, name):
    """Save a benchmark figure."""
    for extension in ("pdf", "png"):
        filename = OUTPUT / f"{name}.{extension}"
        fig.savefig(filename, bbox_inches="tight")
        print("Saved:", filename)

    plt.close(fig)


def plot_profiles():
    """Compare pointwise DSF and cluster_toolkit profiles."""
    fig, axes = plt.subplots(
        2, 1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
        layout="constrained",
    )

    prediction = DSF[f"{DEFAULT}_pointwise"]
    reference = REFERENCE["delta_sigma"]

    for j, i in enumerate(SELECTED):
        color = style.palette[j]
        mass = CONFIGURATIONS[i, 0]

        axes[0].loglog(
            R,
            reference[i],
            color=color,
            label=rf"$10^{{{np.log10(mass):.0f}}}\ h^{{-1}}M_\odot$",
        )

        axes[0].loglog(
            R[::8],
            prediction[i, ::8],
            linestyle="none",
            marker="o",
            markersize=4,
            markerfacecolor="none",
            color=color,
        )

        axes[1].semilogx(
            R,
            prediction[i] / reference[i] - 1,
            color=color,
        )

    axes[0].plot(
        [], [], color="black",
        label="cluster_toolkit",
    )

    axes[0].plot(
        [], [], color="black",
        linestyle="none",
        marker="o",
        markerfacecolor="none",
        label="DSF",
    )

    axes[0].set_ylabel(DS_LABEL)
    axes[0].set_title(
        r"NFW profiles: $c=5,\ \Omega_m=0.3$"
    )
    axes[0].legend(ncol=2)

    axes[1].axhline(
        0, color="0.5", linestyle="--", linewidth=1
    )
    axes[1].set_ylabel(RESIDUAL_LABEL)
    axes[1].set_xlabel(R_LABEL)

    save(fig, "nfw_profiles")


def plot_residuals():
    """Compare residuals across all halo configurations."""
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    residual = DSF[
        f"{DEFAULT}_pointwise_external_residual"
    ]

    concentrations = np.unique(CONFIGURATIONS[:, 1])
    omega_values = np.unique(CONFIGURATIONS[:, 2])
    linestyles = ("-", "--", ":")

    for ax, mass in zip(axes.ravel(), MASSES, strict=True):
        for j, concentration in enumerate(concentrations):
            for k, omega_m in enumerate(omega_values):
                index = np.flatnonzero(
                    np.isclose(CONFIGURATIONS[:, 0], mass)
                    & np.isclose(
                        CONFIGURATIONS[:, 1], concentration
                    )
                    & np.isclose(
                        CONFIGURATIONS[:, 2], omega_m
                    )
                )[0]

                ax.semilogx(
                    R,
                    residual[index],
                    color=style.palette[j],
                    linestyle=linestyles[k],
                    linewidth=1.3,
                )

        ax.axhline(
            0, color="0.5",
            linestyle="--", linewidth=1,
        )

        ax.set_title(
            rf"$M_{{200m}}=10^{{{np.log10(mass):.0f}}}"
            r"\ h^{-1}M_\odot$"
        )

    for j, concentration in enumerate(concentrations):
        axes[0, 0].plot(
            [], [],
            color=style.palette[j],
            label=rf"$c={concentration:g}$",
        )

    for k, omega_m in enumerate(omega_values):
        axes[0, 1].plot(
            [], [],
            color="black",
            linestyle=linestyles[k],
            label=rf"$\Omega_m={omega_m:g}$",
        )

    axes[0, 0].legend()
    axes[0, 1].legend()

    fig.supxlabel(R_LABEL)
    fig.supylabel(RESIDUAL_LABEL)

    save(fig, "nfw_residuals")


def plot_annular():
    """Compare area-weighted annular NFW predictions."""
    fig, axes = plt.subplots(
        2, 1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
        layout="constrained",
    )

    prediction = DSF[f"{DEFAULT}_annular_8"]
    reference = REFERENCE["delta_sigma_binned"]

    for j, i in enumerate(SELECTED):
        color = style.palette[j]
        mass = CONFIGURATIONS[i, 0]

        axes[0].stairs(
            reference[i],
            R_EDGES,
            color=color,
            baseline=None,
            label=rf"$10^{{{np.log10(mass):.0f}}}\ h^{{-1}}M_\odot$",
        )

        axes[0].plot(
            R_CENTERS,
            prediction[i],
            linestyle="none",
            marker="o",
            markersize=4,
            markerfacecolor="none",
            color=color,
        )

        axes[1].stairs(
            prediction[i] / reference[i] - 1,
            R_EDGES,
            color=color,
            baseline=None,
        )

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")

    axes[0].plot(
        [], [], color="black",
        label="cluster_toolkit",
    )

    axes[0].plot(
        [], [], color="black",
        linestyle="none",
        marker="o",
        markerfacecolor="none",
        label="DSF",
    )

    axes[0].set_ylabel(DS_LABEL)
    axes[0].set_title("Annular NFW profiles")
    axes[0].legend(ncol=2)

    axes[1].axhline(
        0, color="0.5",
        linestyle="--", linewidth=1,
    )

    axes[1].set_ylabel(RESIDUAL_LABEL)
    axes[1].set_xlabel(R_LABEL)

    save(fig, "nfw_annular")


def plot_convergence():
    """Compare Fourier and annular integration convergence."""
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5),
        layout="constrained",
    )

    samples = np.array([1000, 5000, 10000, 20000])

    pointwise = []
    annular = []

    for n_k in samples:
        key = f"kmin1e-06_kmax1e+06_nk{n_k}"

        pointwise.append(
            np.max(np.abs(
                DSF[f"{key}_pointwise_external_residual"]
            ))
        )

        annular.append(
            np.max(np.abs(
                DSF[f"{key}_annular_8_external_residual"]
            ))
        )

    axes[0].loglog(
        samples, pointwise,
        marker="o",
        color=style.palette[0],
        label="Pointwise",
    )

    axes[0].loglog(
        samples, annular,
        marker="s",
        color=style.palette[4],
        label="Annular",
    )

    axes[0].loglog(
        samples,
        pointwise[0] * (samples / samples[0])**-2.0,
        color="0.5",
        linestyle="--",
        label=r"$N_k^{-2}$",
    )

    axes[0].set_xlabel(r"$N_k$")
    axes[0].set_title("Fourier sampling")
    axes[0].legend()

    boundaries = (4, 6, 7)

    pointwise = []
    annular = []

    for exponent in boundaries:
        key = (
            f"kmin{10.0**-exponent:.0e}_"
            f"kmax{10.0**exponent:.0e}_nk10000"
        )

        pointwise.append(
            np.max(np.abs(
                DSF[f"{key}_pointwise_external_residual"]
            ))
        )

        annular.append(
            np.max(np.abs(
                DSF[f"{key}_annular_8_external_residual"]
            ))
        )

    axes[1].semilogy(
        boundaries, pointwise,
        marker="o",
        color=style.palette[0],
    )

    axes[1].semilogy(
        boundaries, annular,
        marker="s",
        color=style.palette[4],
    )

    axes[1].set_xticks(
        boundaries,
        [
            rf"$10^{{-{p}}}$--$10^{{{p}}}$"
            for p in boundaries
        ],
    )

    axes[1].set_xlabel(
        r"Fourier range $[h/\mathrm{Mpc}]$"
    )
    axes[1].set_title("Fourier boundaries")

    orders = DSF["quadrature_orders"]

    for j, n_k in enumerate((1000, 5000, 10000, 20000)):
        key = f"kmin1e-06_kmax1e+06_nk{n_k}"

        errors = [
            np.max(np.abs(
                DSF[f"{key}_annular_{order}_external_residual"]
            ))
            for order in orders
        ]

        axes[2].loglog(
            orders,
            errors,
            marker="o",
            color=style.palette[j],
            label=rf"$N_k={n_k:,}$",
        )

    axes[2].set_xticks(orders, [str(o) for o in orders])
    axes[2].set_xlabel("Gauss-Legendre order")
    axes[2].set_title("Annular quadrature")
    axes[2].legend()

    for ax in axes:
        ax.set_ylabel("Maximum fractional error")

    save(fig, "nfw_convergence")


if __name__ == "__main__":
    plot_profiles()
    plot_residuals()
    plot_annular()
    plot_convergence()
