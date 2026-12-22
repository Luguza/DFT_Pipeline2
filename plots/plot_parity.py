"""Plot the benchmark's computed Tc's against experiment, from the table analyze_benchmark wrote.

One panel per material class. Filled markers are labels, calibrated leave-one-out. Open
markers are the uncalibrated Tc's of materials the filter removed. Only materials off by
more than CLOSE_FACTOR are named.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import Bbox

from magndata_benchmark.analyze_benchmark import CLOSE_FACTOR, log_errors
from plots.material_points import band_handle, draw_points, label_handles, name_points
from plots.paper_style import (
    BAND_COLOR,
    BAND_EDGE_COLOR,
    CLASS_COLORS,
    FONT_SIZE,
    TEXT_WIDTH,
    save_figure,
)

FIGURE_NAME = "parity"
FIGURE_HEIGHT = 3.1  # inches
AXIS_MARGIN = 1.3  # factor between the outermost temperature and the axis end


def computed_tcs(materials: pd.DataFrame) -> pd.DataFrame:
    """Return the `materials` with a Tc, as `computed_tc`: the label, or the Monte Carlo Tc of a removed one."""
    computed = materials.assign(computed_tc=materials["tc_label"].fillna(materials["monte_carlo_tc"]))
    return computed.dropna(subset=["computed_tc"])


def touches_band(axes: Axes, box: Bbox) -> bool:
    """Return whether `box`, in pixels, reaches into the CLOSE_FACTOR band of `axes`."""
    (left, bottom), (right, top) = axes.transData.inverted().transform(box.get_points())
    is_above_band = bottom > right * CLOSE_FACTOR
    is_below_band = top < left / CLOSE_FACTOR
    return not (is_above_band or is_below_band)


def name_outliers(axes: Axes, materials: pd.DataFrame) -> None:
    """Name each of `materials` outside the CLOSE_FACTOR band, off the band."""
    errors = log_errors(materials["computed_tc"].to_numpy(), materials["experimental_tc"].to_numpy())
    is_above_diagonal = materials["computed_tc"] > materials["experimental_tc"]
    # From the diagonal outwards, so of two close materials the outer one gets the outer place.
    from_diagonal = materials["computed_tc"].where(is_above_diagonal, -materials["computed_tc"])
    outliers = materials.assign(from_diagonal=from_diagonal).loc[errors > np.log(CLOSE_FACTOR)]
    outliers = outliers.sort_values("from_diagonal")
    name_points(
        axes, outliers, materials, "experimental_tc", "computed_tc", is_forbidden=lambda box: touches_band(axes, box)
    )


def draw_class(axes: Axes, materials: pd.DataFrame, limits: np.ndarray) -> None:
    """Draw the computed against the experimental Tc of `materials`, labels filled and removed ones open."""
    band_ends = limits * [1 / CLOSE_FACTOR, CLOSE_FACTOR]  # outside the axes, so no end edge shows
    axes.fill_between(
        band_ends, band_ends / CLOSE_FACTOR, band_ends * CLOSE_FACTOR,
        facecolor=BAND_COLOR, edgecolor=BAND_EDGE_COLOR, linewidth=0.5,
    )
    axes.plot(limits, limits, color="black", linewidth=0.5)
    draw_points(axes, materials, "experimental_tc", "computed_tc")
    axes.set(xscale="log", yscale="log", xlim=limits, ylim=limits, aspect="equal")
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_minor_formatter(NullFormatter())  # number the powers of ten only
    axes.set_xlabel(r"Experimental $T_\mathrm{c}$ (K)")


def plot_parity(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the computed against the experimental Tc of `materials`, one panel per class, into `directory`."""
    computed = computed_tcs(materials)
    temperatures = computed[["experimental_tc", "computed_tc"]].to_numpy()
    limits = np.array([temperatures.min() / AXIS_MARGIN, temperatures.max() * AXIS_MARGIN])

    figure, panels = plt.subplots(1, len(CLASS_COLORS), sharey=True, figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    for axes, letter, class_name in zip(panels, "ab", CLASS_COLORS, strict=True):
        draw_class(axes, computed.loc[computed["material_class"] == class_name], limits)
        axes.set_title(f"({letter})", loc="left", fontsize=FONT_SIZE)
    panels[0].set_ylabel(r"Computed $T_\mathrm{c}$ (K)")
    figure.legend(handles=[*label_handles(), band_handle()], loc="outside upper center", ncols=3)

    figure.canvas.draw()  # fixes the layout, so pixel positions are final
    for axes, class_name in zip(panels, CLASS_COLORS, strict=True):
        name_outliers(axes, computed.loc[computed["material_class"] == class_name])
    save_figure(figure, directory, FIGURE_NAME, caption(computed))


def caption(computed: pd.DataFrame) -> str:
    """Return the figure's caption for the materials `computed`."""
    labelled = computed.loc[computed["tc_label"].notna()]
    errors = log_errors(labelled["computed_tc"].to_numpy(), labelled["experimental_tc"].to_numpy())
    class_a, class_b = CLASS_COLORS
    return (
        f"Computed against experimental transition temperature of (a) {class_a}s and (b) {class_b}s. Filled markers "
        "are labels, calibrated leave-one-out; open markers are uncalibrated Monte Carlo temperatures of materials "
        f"the filter removed. Materials outside the band are named. Of the {len(labelled)} labels, "
        f"{(errors <= np.log(CLOSE_FACTOR)).sum()} lie within a factor {CLOSE_FACTOR} of experiment; "
        f"the median error is a factor {np.exp(np.median(errors)):.2f}."
    )
