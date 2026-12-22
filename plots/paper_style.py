"""The look of a figure for a paper: size, fonts, lines and colours.

The rules and their sources are in notes/figure_style.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pymatgen.core import Composition

from magndata_benchmark.select_benchmark import ANION_COMPOUND, INTERMETALLIC

# Figures are drawn at their printed size, so a font size here is the size on the page.
TEXT_WIDTH = 5.5  # inches, NeurIPS; also fits the thesis (5.9)

FONT_SIZE = 8  # pt
SMALL_FONT_SIZE = 7  # pt
CAPTION_TOP = -0.03  # below the figure, in figure heights

# One dark and one light colour each, so they also differ in black and white.
CLASS_COLORS = {ANION_COMPOUND: "#0072B2", INTERMETALLIC: "#E69F00"}  # blue, orange (Okabe-Ito)
LABELLED_COLOR = "#0072B2"
UNLABELLED_COLOR = "#595959"
GRID_COLOR = "#DDDDDD"
BAND_COLOR = "#D6D6D6"
BAND_EDGE_COLOR = "#7F7F7F"  # keeps the band and its legend entry visible on white
# The grey band spans this factor above and below a ratio of 1.
BAND_FACTOR = 1.5


def use_paper_style() -> None:
    """Draw every following figure in the paper style."""
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",  # a Times that ships with matplotlib
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "legend.fontsize": SMALL_FONT_SIZE,
            "xtick.labelsize": SMALL_FONT_SIZE,
            "ytick.labelsize": SMALL_FONT_SIZE,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "pdf.fonttype": 42,  # TrueType; matplotlib's default, Type 3, is not allowed
            "savefig.dpi": 300,
        }
    )


def formula_label(formula: str) -> str:
    """Return `formula` without brackets and with subscripts, e.g. Ca(FeAs)2 as CaFe$_{2}$As$_{2}$."""
    amounts = Composition(formula).get_el_amt_dict()
    return "".join(symbol if amount == 1 else f"{symbol}$_{{{amount:g}}}$" for symbol, amount in amounts.items())


def save_figure(figure: Figure, directory: Path, name: str, caption: str) -> None:
    """Write `figure` to `directory` for LaTeX, its `caption` apart, and a PNG that shows both for a quick look."""
    figure.savefig(directory / f"{name}.pdf")
    (directory / f"{name}_caption.tex").write_text(caption + "\n", encoding="utf-8")
    figure.text(0, CAPTION_TOP, caption, va="top", wrap=True)
    figure.savefig(directory / f"{name}.png", bbox_inches="tight")
    plt.close(figure)
