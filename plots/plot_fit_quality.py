"""Plot the error of each uncalibrated Tc against the cross-validation error of its Heisenberg fit.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from magndata_benchmark.analyze_benchmark import CLOSE_FACTOR, MIN_CROSS_VALIDATED_R_SQUARED, log_errors
from plots.material_points import (
    band_handle,
    class_handles,
    dashed_line_handle,
    draw_points,
    label_handles,
    name_points,
)
from plots.paper_style import BAND_COLOR, BAND_EDGE_COLOR, TEXT_WIDTH, save_figure

FIGURE_NAME = "fit_quality"
FIGURE_HEIGHT = 3.0  # inches
ERROR_LIMITS = (0.95, 4.5)
ERROR_TICKS = (1, 2, 4)
NAMED_ERROR_FACTOR = 2


def plot_fit_quality(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the Tc error factor of `materials` against 1 - R² of their fit, into `directory`."""
    with_tc = materials.loc[materials["monte_carlo_tc"].notna()]
    errors = log_errors(with_tc["monte_carlo_tc"].to_numpy(), with_tc["experimental_tc"].to_numpy())
    with_tc = with_tc.assign(error_factor=np.exp(errors), fit_error=1 - with_tc["cross_validated_r_squared"])

    figure, axes = plt.subplots(figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    axes.axhspan(1 / CLOSE_FACTOR, CLOSE_FACTOR, facecolor=BAND_COLOR, edgecolor=BAND_EDGE_COLOR, linewidth=0.5)
    axes.axvline(1 - MIN_CROSS_VALIDATED_R_SQUARED, color="black", linewidth=0.8, linestyle="--")
    draw_points(axes, with_tc, "fit_error", "error_factor")

    axes.set_xscale("log")
    axes.set_yscale("log", base=2)
    axes.set_ylim(ERROR_LIMITS)
    axes.yaxis.set_major_locator(FixedLocator(ERROR_TICKS))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda factor, _position: f"{factor:g}"))
    axes.yaxis.set_minor_locator(NullLocator())
    axes.set_xlabel(r"Cross-validation error of the Heisenberg fit, $1 - R^2_\mathrm{CV}$")
    axes.set_ylabel(r"Error factor of uncalibrated $T_\mathrm{c}$")
    limit = dashed_line_handle(rf"filter limit, $R^2_\mathrm{{CV}}$ = {MIN_CROSS_VALIDATED_R_SQUARED}")
    handles = [*class_handles(), *label_handles(), band_handle(), limit]
    figure.legend(handles=handles, loc="outside upper center", ncols=3)

    figure.canvas.draw()  # fixes the layout, so pixel positions are final
    large_errors = with_tc.loc[with_tc["error_factor"] > NAMED_ERROR_FACTOR].sort_values("error_factor")
    name_points(axes, large_errors, with_tc, "fit_error", "error_factor")
    save_figure(figure, directory, FIGURE_NAME, caption(with_tc))


def caption(with_tc: pd.DataFrame) -> str:
    """Return the figure's caption for the materials `with_tc`."""
    rank_correlation = with_tc["fit_error"].corr(with_tc["error_factor"], method="spearman")
    return (
        "Error factor of the uncalibrated transition temperature against the cross-validation error of the Heisenberg "
        f"fit. Materials off by more than a factor {NAMED_ERROR_FACTOR} are named. The two errors are uncorrelated "
        f"(Spearman coefficient ${rank_correlation:.2f}$, {len(with_tc)} materials): a fit that reproduces the DFT "
        "energies does not ensure a transition temperature close to experiment."
    )
