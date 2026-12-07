"""Plot the external halo-matter validation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dsf import style

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference" / "halo_matter_comparison.npz"
FIGURES = ROOT / "figures"


def main():
    """Generate the halo-matter comparison summary figure."""
    style.apply(fontsize=13)

    with np.load(REFERENCE, allow_pickle=False) as data:
        masses = data["masses"]
        redshifts = data["redshifts"]
        spectra = data["spectra"]

        r = data["r"]
        edges = data["r_edges"]

        ct = data["ct_total"]
        dsf = data["dsf_total"]

        pointwise = data["total_residual"]
        annular = data["total_annular_residual"]

    colors = {
        "linear": style.palette[0],
        "nonlinear": style.palette[-1],
    }

    linestyles = {
        0.0: "-",
        0.5: "--",
    }

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 11),
        sharex="col",
        layout="constrained",
        gridspec_kw={"height_ratios": [1.5, 1, 1]},
    )

    for col, mass in enumerate(np.unique(masses)):
        indices = np.flatnonzero(masses == mass)

        ax_signal, ax_point, ax_annular = axes[:, col]

        exponent = int(np.log10(mass))

        ax_signal.set_title(
            rf"$M_{{200\mathrm{{m}}}}=10^{{{exponent}}}"
            rf"\,M_\odot/h$"
        )

        for i in indices:
            spectrum = spectra[i]
            z = redshifts[i]

            color = colors[spectrum]
            linestyle = linestyles[z]

            label = f"{spectrum.capitalize()}, z={z:g}"

            ax_signal.plot(
                r,
                ct[i],
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                label=label,
            )

            ax_signal.plot(
                r[::10],
                dsf[i, ::10],
                linestyle="none",
                marker="o",
                markersize=3.5,
                markerfacecolor="none",
                markeredgecolor=color,
            )

            ax_point.plot(
                r,
                100 * pointwise[i],
                color=color,
                linestyle=linestyle,
                linewidth=1.3,
            )

            ax_annular.stairs(
                100 * annular[i],
                edges,
                color=color,
                linestyle=linestyle,
                linewidth=1.3,
            )

        ax_signal.set_yscale("log")

        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.set_xlim(edges[0], edges[-1])

        for ax in (ax_point, ax_annular):
            ax.axhline(
                0,
                color="0.4",
                linewidth=0.8,
            )

            ax.axhline(
                0.1,
                color="0.6",
                linestyle=":",
                linewidth=0.8,
            )

            ax.axhline(
                -0.1,
                color="0.6",
                linestyle=":",
                linewidth=0.8,
            )

        ax_point.set_ylim(-1.15, 1.15)
        ax_annular.set_ylim(-0.6, 0.6)

        ax_annular.set_xlabel(
            r"$R\,[h^{-1}\mathrm{Mpc}]$"
        )

    axes[0, 0].set_ylabel(
        r"$\Delta\Sigma\,[h\,M_\odot\,\mathrm{pc}^{-2}]$"
    )

    axes[1, 0].set_ylabel(
        "Pointwise residual [%]"
    )

    axes[2, 0].set_ylabel(
        "Annular residual [%]"
    )

    axes[0, 0].legend(
        fontsize=10,
        frameon=False,
    )

    fig.suptitle(
        "DSF vs cluster_toolkit: additive halo-matter model\n"
        "Lines: cluster_toolkit | Open circles: DSF",
        fontsize=16,
    )

    FIGURES.mkdir(parents=True, exist_ok=True)

    for extension in ("pdf", "png"):
        output = FIGURES / f"halo_matter_comparison.{extension}"

        fig.savefig(
            output,
            dpi=300,
            bbox_inches="tight",
        )

        print("Saved:", output)

    plt.close(fig)


if __name__ == "__main__":
    main()
