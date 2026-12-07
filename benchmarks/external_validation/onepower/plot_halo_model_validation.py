"""Plot DSF–OnePower halo-model validation."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dsf import style

BASE = Path(__file__).parent
REFERENCE = BASE / "reference" / "halo_model_comparison.npz"
OUTPUT = BASE / "figures"

MODELS = ("zheng", "cacciato")
CONFIGS = ("native", "normalized", "matched_concentration")
COMPONENTS = ("1h", "2h", "tot")

CONFIG_STYLES = {
    "native": "-",
    "normalized": ":",
    "matched_concentration": "-.",
}

style.apply(figsize=(9, 6), fontsize=11, dpi=160)

# Use the public DSF palette and retain framed legends.
COLORS = style.palette
plt.rcParams.update(
    {
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.75",
    }
)


def save(fig, name):
    """Save a figure in PNG and PDF formats."""
    fig.savefig(OUTPUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}")


def comparison_handles(redshifts):
    """Build compact legends for redshift and model configuration."""
    redshift = [
        Line2D(
            [0],
            [0],
            color=COLORS[i],
            label=f"z = {z:g}",
        )
        for i, z in enumerate(redshifts)
    ]

    configurations = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            label="OnePower",
        ),
        *[
            Line2D(
                [0],
                [0],
                color="black",
                linestyle=CONFIG_STYLES[c],
                label=c.replace("_", " ").title(),
            )
            for c in CONFIGS
        ],
    ]
    return redshift, configurations


def plot_occupations(data, redshifts):
    """Compare central and satellite occupations for both models."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8),
        sharex=True,
    )

    for row, model in enumerate(MODELS):
        for col, component in enumerate(("central", "satellite")):
            ax = axes[row, col]

            for iz, _z in enumerate(redshifts):
                color = COLORS[iz]
                op = data[f"{model}_op_{component}"][iz]
                dsf = data[f"{model}_native_{component}"][iz]

                ax.plot(
                    data[f"{model}_mass"],
                    op,
                    color=color,
                    linestyle="--",
                )
                ax.plot(
                    data[f"{model}_mass"],
                    dsf,
                    color=color,
                    linestyle="-",
                )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{model.title()} — {component}")
            ax.set_ylabel(r"$\langle N(M)\rangle$")
            ax.set_xlabel(r"$M\ [M_\odot/h]$")

    redshift_handles, _ = comparison_handles(redshifts)
    fig.legend(
        handles=redshift_handles
        + [
            Line2D([0], [0], color="black", linestyle="--", label="OnePower"),
            Line2D([0], [0], color="black", linestyle="-", label="DSF"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=6,
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "01_occupations")


def plot_number_densities(data, redshifts):
    """Compare central and satellite number densities."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)

    z = np.asarray(redshifts)

    for row, model in enumerate(MODELS):
        for col, component in enumerate(("central", "satellite")):
            ax = axes[row, col]

            ax.plot(
                z,
                data[f"{model}_op_density_{component}"],
                color="black",
                marker="o",
                linestyle="--",
                label="OnePower",
            )

            for config in CONFIGS:
                ax.plot(
                    z,
                    data[f"{model}_{config}_density_{component}"],
                    color=COLORS[CONFIGS.index(config)],
                    marker="o",
                    linestyle=CONFIG_STYLES[config],
                    label=config.replace("_", " ").title(),
                )

            ax.set_yscale("log")
            ax.set_title(f"{model.title()} — {component}")
            ax.set_xlabel("Redshift")
            ax.set_ylabel(r"$\bar n\ [h^3\,{\rm Mpc}^{-3}]$")
            ax.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    save(fig, "02_number_densities")


def plot_power(data, observable, k, redshifts):
    """Compare power spectra and residuals for both models."""
    fig, axes = plt.subplots(
        4,
        3,
        figsize=(15, 12),
        gridspec_kw={"height_ratios": [3, 1, 3, 1]},
    )

    for im, model in enumerate(MODELS):
        main_row = 2 * im
        residual_row = main_row + 1

        for col, component in enumerate(COMPONENTS):
            ax = axes[main_row, col]
            residual_ax = axes[residual_row, col]

            op = data[f"{model}_op_pk_{observable}_{component}"]

            for iz, _z in enumerate(redshifts):
                color = COLORS[iz]

                ax.plot(
                    k,
                    op[iz],
                    color=color,
                    linestyle="--",
                )

                for config in CONFIGS:
                    prefix = f"{model}_{config}"
                    values = data[f"{prefix}_pk_{observable}_{component}"][iz]
                    residual = data[f"{prefix}_pk_{observable}_{component}_residual"][iz]

                    ax.plot(
                        k,
                        values,
                        color=color,
                        linestyle=CONFIG_STYLES[config],
                    )
                    residual_ax.plot(
                        k,
                        100 * residual,
                        color=color,
                        linestyle=CONFIG_STYLES[config],
                    )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{model.title()} — {component.upper()}")
            ax.set_ylabel(rf"$P_{{{observable}}}^{{{component}}}$")

            residual_ax.set_xscale("log")
            residual_ax.axhline(0, color="black", linewidth=0.8)
            residual_ax.set_ylabel("Residual [%]")
            residual_ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")

    redshift_handles, config_handles = comparison_handles(redshifts)

    fig.legend(
        handles=redshift_handles + config_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=7,
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, f"03_pk_{observable}")


def plot_delta_sigma(data, radius, redshifts):
    """Compare projected surface density and fractional residuals."""
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(10, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 3, 1]},
    )

    for im, model in enumerate(MODELS):
        ax = axes[2 * im]
        residual_ax = axes[2 * im + 1]

        for iz, _z in enumerate(redshifts):
            color = COLORS[iz]

            ax.plot(
                radius,
                data[f"{model}_op_delta_sigma"][iz],
                color=color,
                linestyle="--",
            )

            for config in CONFIGS:
                prefix = f"{model}_{config}"
                ax.plot(
                    radius,
                    data[f"{prefix}_delta_sigma"][iz],
                    color=color,
                    linestyle=CONFIG_STYLES[config],
                )
                residual_ax.plot(
                    radius,
                    100 * data[f"{prefix}_delta_sigma_residual"][iz],
                    color=color,
                    linestyle=CONFIG_STYLES[config],
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(r"$\Delta\Sigma\ [h\,M_\odot\,{\rm pc}^{-2}]$")
        ax.set_title(model.title())

        residual_ax.axhline(0, color="black", linewidth=0.8)
        residual_ax.set_ylabel("Residual [%]")
        residual_ax.set_xlabel(r"$R\ [h^{-1}\,{\rm Mpc}]$")

    redshift_handles, config_handles = comparison_handles(redshifts)

    fig.legend(
        handles=redshift_handles + config_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=7,
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "04_delta_sigma")


def write_report(data, redshifts):
    """Write a concise numerical validation summary."""
    lines = [
        "DSF / OnePower halo-model validation",
        "=" * 55,
        "",
        f"DSF: {data['dsf_version'].item()}",
        f"CCL: {data['ccl_version'].item()}",
        f"OnePower: {data['onepower_version'].item()}",
        f"LFKit: {data['lfkit_version'].item()}",
        "",
        f"Redshifts: {list(redshifts)}",
        f"Configurations: {list(CONFIGS)}",
        "",
        "Fractional residual statistics",
        "-" * 55,
        "Residual convention: DSF / OnePower - 1",
        "",
    ]

    for model in MODELS:
        lines.extend([model.upper(), "-" * 30])

        for config in CONFIGS:
            prefix = f"{model}_{config}"
            lines.append(f"\n{config}:")

            for observable in ("gm", "gg"):
                for component in COMPONENTS:
                    residual = np.asarray(data[f"{prefix}_pk_{observable}_{component}_residual"])
                    lines.append(
                        f"  P_{observable} {component}: "
                        f"median |residual| = "
                        f"{100 * np.nanmedian(np.abs(residual)):.5f}% ; "
                        f"RMS = "
                        f"{100 * np.sqrt(np.nanmean(residual**2)):.5f}%"
                    )

            residual = np.asarray(data[f"{prefix}_delta_sigma_residual"])
            lines.append(
                "  Delta Sigma: "
                f"median |residual| = "
                f"{100 * np.nanmedian(np.abs(residual)):.5f}% ; "
                f"RMS = "
                f"{100 * np.sqrt(np.nanmean(residual**2)):.5f}%"
            )

        lines.append("")

    lines.extend(
        [
            "",
            "Runtime measurements",
            "-" * 55,
            f"OnePower: {np.array2string(np.asarray(data['op_runtimes']), precision=4)}",
            f"DSF: {np.array2string(np.asarray(data['dsf_runtimes']), precision=4)}",
            "",
            "Notes",
            "-" * 55,
            "Native and normalized configurations retain their",
            "respective mass-function normalization conventions.",
            "Matched concentration additionally matches the halo",
            "concentration prescription.",
            "",
        ]
    )

    path = BASE / "VALIDATION_SUMMARY.txt"
    path.write_text("\n".join(lines))
    print(f"Saved {path}")


def main():
    """Generate five consolidated validation figures and report."""
    if not REFERENCE.exists():
        raise FileNotFoundError(REFERENCE)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with np.load(REFERENCE) as data:
        redshifts = np.asarray(data["redshifts"])
        k = np.asarray(data["k"])
        radius = np.asarray(data["r"])

        print("DSF–OnePower validation plotting")
        print(f"Reference: {REFERENCE}")
        print(f"Redshifts: {redshifts}")

        plot_occupations(data, redshifts)
        plot_number_densities(data, redshifts)
        plot_power(data, "gm", k, redshifts)
        plot_power(data, "gg", k, redshifts)
        plot_delta_sigma(data, radius, redshifts)
        write_report(data, redshifts)

    figures = list(OUTPUT.glob("*.png"))
    pdfs = list(OUTPUT.glob("*.pdf"))

    print("\n" + "=" * 55)
    print("VALIDATION FIGURES COMPLETE")
    print("=" * 55)
    print(f"PNG figures: {len(figures)}")
    print(f"PDF figures: {len(pdfs)}")
    print(f"Output directory: {OUTPUT}")

    assert len(figures) == 5, f"Expected 5 PNGs, found {len(figures)}"
    assert len(pdfs) == 5, f"Expected 5 PDFs, found {len(pdfs)}"


if __name__ == "__main__":
    main()
