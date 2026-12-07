"""Provide the DSF color palette, colormaps, and plotting style."""

import matplotlib as mpl
import numpy as np
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    to_hex,
    to_rgb,
)

__all__ = [
    "palette",
    "cmap",
    "cmap_discrete",
    "norm",
    "pastelize",
    "apply",
]

palette = [
    "#e14536",
    "#fd7a03",
    "#fae403",
    "#b3dd30",
    "#11b5c2",
]

cmap = LinearSegmentedColormap.from_list(
    "dsf_colors",
    palette,
    N=256,
)

cmap_discrete = ListedColormap(
    palette,
    name="dsf_colors_discrete",
)

norm = BoundaryNorm(
    np.arange(len(palette) + 1),
    cmap_discrete.N,
)


def pastelize(color: str, amount: float) -> str:
    """Blend a color with white to produce a pastel shade.

    Args:
        color: Matplotlib-compatible color.
        amount: Fraction of white to mix in, between 0 and 1.

    Returns:
        Hexadecimal color string.
    """
    rgb = np.asarray(to_rgb(color))
    pastel = (1.0 - amount) * rgb + amount
    return to_hex(pastel)


def apply(
    figsize: tuple[float, float] = (8, 6),
    fontsize: float = 16,
    dpi: int = 300,
) -> None:
    """Apply the DSF plotting style to Matplotlib.

    Updates global Matplotlib settings for subsequent plots.

    Args:
        figsize: Default figure width and height in inches.
        fontsize: Base font size in points.
        dpi: Resolution of displayed and saved figures.
    """
    mpl.rcParams.update(
        {
            "figure.figsize": figsize,
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "font.size": fontsize,
            "axes.labelsize": fontsize + 2,
            "axes.titlesize": fontsize + 2,
            "axes.linewidth": 1.2,
            "axes.grid": False,
            "axes.prop_cycle": mpl.cycler(color=palette),
            "lines.linewidth": 2.0,
            "patch.linewidth": 1.5,
            "legend.fontsize": fontsize - 2,
            "legend.frameon": False,
            "xtick.labelsize": fontsize - 2,
            "ytick.labelsize": fontsize - 2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.size": 7,
            "ytick.major.size": 7,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
        }
    )
