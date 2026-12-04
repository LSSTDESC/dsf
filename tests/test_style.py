"""Tests for the DSF color palette utilities."""

import numpy as np
import pytest
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_rgb

from dsf import cmap, cmap_discrete, norm, palette
from dsf.style import pastelize

BASE_COLORS = [
    "#294653",
    "#168C83",
    "#68C8B8",
    "#F2C75C",
    "#F6A35C",
    "#ED765E",
    "#D95C48",
]


@pytest.mark.parametrize(
    ("color", "amount", "expected"),
    [
        ("#000000", 0.0, "#000000"),
        ("#000000", 1.0, "#ffffff"),
        ("#000000", 0.5, "#808080"),
        ("#ffffff", 0.5, "#ffffff"),
        ("#ff0000", 0.5, "#ff8080"),
        ("#0000ff", 0.5, "#8080ff"),
    ],
)
def test_pastelize(color, amount, expected):
    """Tests that pastelization matches known hexadecimal values."""
    assert pastelize(color, amount) == expected


@pytest.mark.parametrize("amount", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_pastelize_interpolation(amount):
    """Tests that pastelization linearly interpolates toward white."""
    color = "#294653"
    expected = (1.0 - amount) * np.array(to_rgb(color)) + amount

    np.testing.assert_allclose(to_rgb(pastelize(color, amount)), expected, atol=1 / 255)


@pytest.mark.parametrize("color", BASE_COLORS)
def test_pastelize_endpoints(color):
    """Tests that pastelization preserves colors at zero and produces white at one."""
    assert pastelize(color, 0.0) == color.lower()
    assert pastelize(color, 1.0) == "#ffffff"


def test_dsf_colors_length():
    """Tests that the DSF palette contains five colors."""
    assert len(palette) == 5


def test_dsf_colors_hex():
    """Tests that all DSF colors are valid hexadecimal strings."""
    for color in palette:
        assert isinstance(color, str)
        assert color.startswith("#")
        assert len(color) == 7
        assert all(char in "0123456789abcdef" for char in color[1:])


def test_dsf_colors_unique():
    """Tests that the DSF palette contains no duplicate colors."""
    assert len(set(palette)) == len(palette)


def test_dsf_colors_values():
    """Tests that the DSF palette matches the defined colors."""
    expected = [
        "#e14536",
        "#fd7a03",
        "#fae403",
        "#b3dd30",
        "#11b5c2",
    ]

    assert palette == expected


def test_dsf_cmap_type():
    """Tests that the continuous DSF colormap has the correct type."""
    assert isinstance(cmap, LinearSegmentedColormap)


def test_dsf_cmap_name():
    """Tests that the continuous DSF colormap has the correct name."""
    assert cmap.name == "dsf_colors"


def test_dsf_cmap_resolution():
    """Tests that the continuous DSF colormap has 256 levels."""
    assert cmap.N == 256


def test_dsf_cmap_endpoints():
    """Tests that the continuous colormap preserves the palette endpoints."""
    np.testing.assert_allclose(cmap(0.0)[:3], to_rgb(palette[0]))
    np.testing.assert_allclose(cmap(1.0)[:3], to_rgb(palette[-1]))


def test_dsf_cmap_discrete_type():
    """Tests that the discrete DSF colormap has the correct type."""
    assert isinstance(cmap_discrete, ListedColormap)


def test_dsf_cmap_discrete_name():
    """Tests that the discrete DSF colormap has the correct name."""
    assert cmap_discrete.name == "dsf_colors_discrete"


def test_dsf_cmap_discrete_resolution():
    """Tests that the discrete DSF colormap contains five levels."""
    assert cmap_discrete.N == len(palette)


def test_dsf_cmap_discrete_colors():
    """Tests that the discrete colormap reproduces the DSF palette."""
    for i, color in enumerate(palette):
        np.testing.assert_allclose(cmap_discrete(i)[:3], to_rgb(color))


def test_dsf_norm_type():
    """Tests that the DSF normalization uses discrete boundaries."""
    assert isinstance(norm, BoundaryNorm)


def test_dsf_norm_boundaries():
    """Tests that the normalization boundaries cover all five colors."""
    expected = np.arange(len(palette) + 1)

    np.testing.assert_array_equal(norm.boundaries, expected)


def test_dsf_norm_indices():
    """Tests that category centers map to their corresponding color indices."""
    values = np.arange(len(palette)) + 0.5
    expected = np.arange(len(palette))

    np.testing.assert_array_equal(norm(values), expected)


def test_dsf_norm_colormap():
    """Tests that normalization selects the expected discrete colors."""
    for i, color in enumerate(palette):
        index = norm(i + 0.5)
        np.testing.assert_allclose(cmap_discrete(index)[:3], to_rgb(color))


def test_dsf_colors_top_level_import():
    """Tests that style objects are exposed through the package API."""
    from dsf import style

    assert palette is style.palette
    assert cmap is style.cmap
    assert cmap_discrete is style.cmap_discrete
    assert norm is style.norm


def test_apply_default_style():
    """Tests that applying the DSF style sets the plotting defaults."""
    import matplotlib as mpl

    from dsf import style

    with mpl.rc_context():
        style.apply()

        assert mpl.rcParams["figure.figsize"] == [8, 6]
        assert mpl.rcParams["figure.dpi"] == 300
        assert mpl.rcParams["savefig.dpi"] == 300
        assert mpl.rcParams["font.size"] == 16
        assert mpl.rcParams["axes.labelsize"] == 18
        assert mpl.rcParams["axes.titlesize"] == 18
        assert mpl.rcParams["legend.fontsize"] == 14
        assert mpl.rcParams["lines.linewidth"] == 2.0
        assert mpl.rcParams["patch.linewidth"] == 1.5
        assert not mpl.rcParams["legend.frameon"]
        assert not mpl.rcParams["axes.grid"]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_apply_tick_style(axis):
    """Tests that the DSF style uses inward major ticks without minor ticks."""
    import matplotlib as mpl

    from dsf import style

    with mpl.rc_context():
        style.apply()

        assert mpl.rcParams[f"{axis}tick.direction"] == "in"
        assert mpl.rcParams[f"{axis}tick.major.size"] == 7
        assert mpl.rcParams[f"{axis}tick.major.width"] == 1.2
        assert mpl.rcParams[f"{axis}tick.minor.size"] == 0
        assert not mpl.rcParams[f"{axis}tick.minor.visible"]


def test_apply_secondary_ticks():
    """Tests that the DSF style enables top and right ticks."""
    import matplotlib as mpl

    from dsf import style

    with mpl.rc_context():
        style.apply()

        assert mpl.rcParams["xtick.top"]
        assert mpl.rcParams["ytick.right"]


def test_apply_color_cycle():
    """Tests that the DSF style uses the DSF palette as its color cycle."""
    import matplotlib as mpl

    from dsf import style

    with mpl.rc_context():
        style.apply()

        assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == palette


def test_apply_custom_style():
    """Tests that users can override the default figure settings."""
    import matplotlib as mpl

    from dsf import style

    with mpl.rc_context():
        style.apply(figsize=(10, 7), fontsize=20, dpi=150)

        assert mpl.rcParams["figure.figsize"] == [10, 7]
        assert mpl.rcParams["font.size"] == 20
        assert mpl.rcParams["axes.labelsize"] == 22
        assert mpl.rcParams["xtick.labelsize"] == 18
        assert mpl.rcParams["figure.dpi"] == 150
        assert mpl.rcParams["savefig.dpi"] == 150


def test_import_does_not_apply_style():
    """Tests that importing DSF does not change Matplotlib settings."""
    import subprocess
    import sys

    code = """
import matplotlib as mpl

before = mpl.rcParams.copy()

import dsf
from dsf import style

after = mpl.rcParams.copy()

assert before == after
"""

    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
