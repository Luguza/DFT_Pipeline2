"""Plot the uncalibrated Tc over experiment of every material, apart for DFT with and without a Hubbard U.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from magndata_benchmark.analyze_benchmark import CLOSE_FACTOR
from plots.material_points import band_handle, class_handles, dashed_line_handle, draw_points, label_handles
from plots.paper_style import (
    BAND_COLOR,
    BAND_EDGE_COLOR,
    FONT_SIZE,
    TEXT_WIDTH,
    formula_label,
    save_figure,
)

FIGURE_NAME = "hubbard_bias"
FIGURE_HEIGHT = 3.1  # inches
RATIO_LIMITS = (0.25, 4.5)
RATIO_TICKS = (0.25, 0.5, 1, 2, 4)


def draw_group(axes: Axes, materials: pd.DataFrame, title: str) -> None:
    """Draw the Tc ratio of `materials` in rising order, with its median, under `title`."""
    by_ratio = materials.sort_values("tc_ratio", ignore_index=True)
    by_ratio["rank"] = by_ratio.index
    axes.axhspan(1 / CLOSE_FACTOR, CLOSE_FACTOR, facecolor=BAND_COLOR, edgecolor=BAND_EDGE_COLOR, linewidth=0.5)
    axes.axhline(1, color="black", linewidth=0.5)
    axes.axhline(float(np.median(by_ratio["tc_ratio"])), color="black", linewidth=1, linestyle="--")
    draw_points(axes, by_ratio, "rank", "tc_ratio")
    axes.set_title(title, loc="left", fontsize=FONT_SIZE)
    axes.set_xticks(by_ratio["rank"], [formula_label(formula) for formula in by_ratio["formula"]], rotation=90)
    axes.tick_params(axis="x", length=0)
    axes.set_xlim(-0.7, len(by_ratio) - 0.3)


def plot_hubbard_bias(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the Tc ratio of `materials` in one panel with and one without a Hubbard U, into `directory`."""
    with_tc = materials.loc[materials["monte_carlo_tc"].notna()]
    with_tc = with_tc.assign(tc_ratio=with_tc["monte_carlo_tc"] / with_tc["experimental_tc"])
    has_u = with_tc["has_hubbard_u"].astype(bool)

    figure, (u_axes, no_u_axes) = plt.subplots(
        1, 2, sharey=True, figsize=(TEXT_WIDTH, FIGURE_HEIGHT), width_ratios=[has_u.sum(), (~has_u).sum()]
    )
    draw_group(u_axes, with_tc.loc[has_u], "(a)")
    draw_group(no_u_axes, with_tc.loc[~has_u], "(b)")

    u_axes.set_yscale("log", base=2)
    u_axes.set_ylim(RATIO_LIMITS)
    u_axes.yaxis.set_major_locator(FixedLocator(RATIO_TICKS))
    u_axes.yaxis.set_major_formatter(FuncFormatter(lambda ratio, _position: f"{ratio:g}"))
    u_axes.yaxis.set_minor_locator(NullLocator())
    u_axes.set_ylabel(r"Uncalibrated $T_\mathrm{c}$ / experimental $T_\mathrm{c}$")
    handles = [*class_handles(), *label_handles(), band_handle(), dashed_line_handle("median")]
    figure.legend(handles=handles, loc="outside upper center", ncols=3)
    save_figure(
        figure, directory, FIGURE_NAME, caption(with_tc.loc[has_u, "tc_ratio"], with_tc.loc[~has_u, "tc_ratio"])
    )


def caption(ratios_with_u: pd.Series, ratios_without_u: pd.Series) -> str:
    """Return the figure's caption for the Tc ratios of the two groups."""
    return (
        "Uncalibrated Monte Carlo transition temperature over experiment for DFT (a) with and (b) without a Hubbard "
        f"$U$, in rising order. With $U$, {(ratios_with_u < 1).sum()} of {len(ratios_with_u)} materials come out too "
        f"low (median ratio {ratios_with_u.median():.2f}); without $U$, {(ratios_without_u > 1).sum()} of "
        f"{len(ratios_without_u)} come out too high (median ratio {ratios_without_u.median():.2f}). All "
        "intermetallics ran without $U$, so the effects of $U$ and of the material class are not separated."
    )
