"""One matplotlib style for every figure in the final manuscript.

Publication settings, deliberately different from the exploratory style in
``src/vizstyle.py``:

* base font 12 pt, tick labels 11 pt, so labels stay legible when a
  6-inch-wide figure is printed in a journal column;
* no figure titles -- the manuscript's caption does that job, and a title
  duplicated inside the image reads badly in print;
* 400 dpi PNG, which is above the 300 dpi most journals ask for;
* a colour-blind-safe palette that also separates in greyscale, since figures
  are often printed in black and white.

Every figure script imports ``apply()`` and ``save()`` from here and nothing
else, so the look is defined in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito, reordered so the first two are the ones used most (the two members
# of a compared pair) and are far apart in lightness as well as in hue.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
CYAN = "#56B4E9"
SERIES = [BLUE, VERMILLION, GREEN, PURPLE, GOLD, CYAN]

# Diverging pair for "which population is ahead" shading.
AHEAD = BLUE
BEHIND = VERMILLION

INK = "#1a1a1a"
INK_SOFT = "#4d4d4d"
GRID = "#d9d9d9"
RULE = "#8c8c8c"

DPI = 400


def apply() -> None:
    """Install the publication style."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.facecolor": "white",
        "axes.facecolor": "white",

        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "mathtext.fontset": "dejavusans",

        "axes.edgecolor": INK_SOFT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlepad": 7,

        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "axes.axisbelow": True,

        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.4,
    })


def panel(ax, letter: str, text: str = "") -> None:
    """Label a panel ``(a)``, ``(b)``, ... in the journal's usual style."""
    ax.set_title(f"({letter}) {text}".rstrip(), fontsize=12, loc="left")


def save(fig, path: str | Path) -> Path:
    """Write the figure and report the path, so runs are self-documenting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure -> {path}")
    return path
