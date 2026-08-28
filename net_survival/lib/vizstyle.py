"""Shared plotting style for all figures in this repository.

A single validated categorical palette is used everywhere so that the figures
read as one system.  Colours are assigned by *slot order*, never cycled: slot 1
is always the first series, slot 2 the second, and so on.  Scatter plots (where
every pair of colours can end up adjacent on screen) are limited to the first
three slots, which are the ones that stay separable under colour-vision
deficiency.

Usage::

    from vizstyle import apply_style, SERIES, savefig
    apply_style()
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots, in fixed order.  Do not reorder or cycle.
SERIES = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]

# Only the first three slots stay separable when *any* pair may sit side by
# side (scatter, small multiples).  Beyond three, facet instead of adding hues.
SERIES_SCATTER = SERIES[:3]

# Diverging pair for signed quantities (e.g. the sign of Z(x)).
DIVERGING_LOW = "#2a78d6"   # blue
DIVERGING_MID = "#f0efec"   # neutral gray
DIVERGING_HIGH = "#d03b3b"  # red

# Chrome and ink.
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Fixed colour per sex, so the same population always wears the same hue.
SEX_COLORS = {"Women": SERIES[0], "Men": SERIES[1], "Both": SERIES[2]}

# Fixed colour per analytical framework, assigned by slot so that the same
# framework always wears the same hue across every figure.
FRAMEWORK_COLORS = {
    "life table": SERIES[0],
    "population": SERIES[1],
    "constant birth": SERIES[2],
}


def apply_style() -> None:
    """Install the repository-wide matplotlib defaults."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 4,
            "font.size": 10,
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


# When True, suptitle() becomes a no-op.  Journal figures carry no embedded
# title: the caption does that job, and a title inside the image duplicates it.
PAPER_MODE = False


def set_paper_mode(enabled: bool = True) -> None:
    """Suppress in-figure titles, for figures that will get a LaTeX caption."""
    global PAPER_MODE
    PAPER_MODE = enabled


def suptitle(fig, text: str, **kwargs) -> None:
    """Figure-level title, skipped entirely in paper mode."""
    if PAPER_MODE:
        return
    kwargs.setdefault("x", 0.005)
    kwargs.setdefault("ha", "left")
    kwargs.setdefault("fontsize", 12)
    kwargs.setdefault("color", INK_PRIMARY)
    fig.suptitle(text, **kwargs)


def annotate(ax, text: str, loc: str = "upper left") -> None:
    """Put a small unobtrusive note inside the axes (e.g. a correlation)."""
    x, y, ha, va = {
        "upper left": (0.02, 0.98, "left", "top"),
        "upper right": (0.98, 0.98, "right", "top"),
        "lower right": (0.98, 0.02, "right", "bottom"),
        "lower left": (0.02, 0.02, "left", "bottom"),
    }[loc]
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=9,
        color=INK_SECONDARY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRIDLINE),
    )


def savefig(fig, path: str | Path) -> Path:
    """Save *fig* to *path*, creating the parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure -> {path}")
    return path
