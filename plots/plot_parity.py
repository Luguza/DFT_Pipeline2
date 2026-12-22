"""Plot the benchmark's computed Tc's against experiment, from the table analyze_benchmark wrote.

The parity figure has one panel per material class. Filled markers are labels, calibrated
leave-one-out. Open markers are the uncalibrated Tc's of materials the filter removed. Only
materials off by more than BAND_FACTOR are named.

The calibration figure shows the labelled materials before and after the calibration, each
with the geometric mean ratio to experiment and a band of one geometric standard deviation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import Bbox

from magndata_benchmark.analyze_benchmark import error_statistics, log_errors
from plots.material_points import (
    band_handle,
    class_handles,
    dashed_line_handle,
    draw_points,
    label_handles,
    name_points,
)
from plots.paper_style import (
    BAND_COLOR,
    BAND_EDGE_COLOR,
    BAND_FACTOR,
    CLASS_COLORS,
    FONT_SIZE,
    TEXT_WIDTH,
    save_figure,
)

FIGURE_NAME = "parity"
CALIBRATION_FIGURE_NAME = "parity_calibration"
FIGURE_HEIGHT = 3.1  # inches
AXIS_MARGIN = 1.3  # factor between the outermost temperature and the axis end


def computed_tcs(materials: pd.DataFrame) -> pd.DataFrame:
    """Return the `materials` with a Tc, as `computed_tc`: the label, or the Monte Carlo Tc of a removed one."""
    computed = materials.assign(computed_tc=materials["tc_label"].fillna(materials["monte_carlo_tc"]))
    return computed.dropna(subset=["computed_tc"])


def touches_band(axes: Axes, box: Bbox) -> bool:
    """Return whether `box`, in pixels, reaches into the BAND_FACTOR band of `axes`."""
    (left, bottom), (right, top) = axes.transData.inverted().transform(box.get_points())
    is_above_band = bottom > right * BAND_FACTOR
    is_below_band = top < left / BAND_FACTOR
    return not (is_above_band or is_below_band)


def name_outliers(axes: Axes, materials: pd.DataFrame) -> None:
    """Name each of `materials` outside the BAND_FACTOR band, off the band."""
    errors = log_errors(materials["computed_tc"].to_numpy(), materials["experimental_tc"].to_numpy())
    is_above_diagonal = materials["computed_tc"] > materials["experimental_tc"]
    # From the diagonal outwards, so of two close materials the outer one gets the outer place.
    from_diagonal = materials["computed_tc"].where(is_above_diagonal, -materials["computed_tc"])
    outliers = materials.assign(from_diagonal=from_diagonal).loc[errors > np.log(BAND_FACTOR)]
    outliers = outliers.sort_values("from_diagonal")
    name_points(
        axes, outliers, materials, "experimental_tc", "computed_tc", is_forbidden=lambda box: touches_band(axes, box)
    )


def draw_band(axes: Axes, limits: np.ndarray, ratio: float, factor: float) -> None:
    """Draw a grey band on `axes` from `ratio` / `factor` to `ratio` * `factor` times the experimental Tc."""
    band_ends = limits * [1 / factor / ratio, factor / ratio]  # outside the axes, so no end edge shows
    axes.fill_between(
        band_ends, band_ends * ratio / factor, band_ends * ratio * factor,
        facecolor=BAND_COLOR, edgecolor=BAND_EDGE_COLOR, linewidth=0.5,
    )


def finish_parity_axes(axes: Axes, limits: np.ndarray) -> None:
    """Draw the diagonal on `axes`, make both axes logarithmic over `limits` and label the x axis."""
    axes.plot(limits, limits, color="black", linewidth=0.5)
    axes.set(xscale="log", yscale="log", xlim=limits, ylim=limits, aspect="equal")
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_minor_formatter(NullFormatter())  # number the powers of ten only
    axes.set_xlabel(r"Experimental $T_\mathrm{c}$ (K)")


def draw_class(axes: Axes, materials: pd.DataFrame, limits: np.ndarray) -> None:
    """Draw the computed against the experimental Tc of `materials`, labels filled and removed ones open."""
    draw_band(axes, limits, ratio=1, factor=BAND_FACTOR)
    draw_points(axes, materials, "experimental_tc", "computed_tc")
    finish_parity_axes(axes, limits)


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
    statistics = error_statistics(labelled["computed_tc"].to_numpy(), labelled["experimental_tc"].to_numpy())
    class_a, class_b = CLASS_COLORS
    return (
        f"Computed against experimental transition temperature of (a) {class_a}s and (b) {class_b}s. Filled markers "
        "are labels, calibrated leave-one-out; open markers are uncalibrated Monte Carlo temperatures of materials "
        f"the filter removed. Materials outside the band are named. The {len(labelled)} labels are off by a factor "
        f"{statistics.mean_error_factor:.2f} on average; the geometric standard deviation of their ratio to "
        f"experiment is {statistics.geometric_standard_deviation:.2f}."
    )


def plot_calibration(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the Tc of the labelled `materials` against experiment before and after the calibration, into `directory`."""
    labelled = materials.dropna(subset=["tc_label"])
    stages = {"uncalibrated_tc": "before calibration", "tc_label": "after calibration"}
    temperatures = labelled[["experimental_tc", *stages]].to_numpy()
    limits = np.array([temperatures.min() / AXIS_MARGIN, temperatures.max() * AXIS_MARGIN])

    figure, panels = plt.subplots(1, len(stages), sharey=True, figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    for axes, letter, (column, title) in zip(panels, "ab", stages.items(), strict=True):
        statistics = error_statistics(labelled[column].to_numpy(), labelled["experimental_tc"].to_numpy())
        draw_band(axes, limits, statistics.geometric_mean_ratio, statistics.geometric_standard_deviation)
        axes.plot(limits, limits * statistics.geometric_mean_ratio, color="black", linewidth=1, linestyle="--")
        draw_points(axes, labelled, "experimental_tc", column)
        finish_parity_axes(axes, limits)
        axes.set_title(f"({letter}) {title}", loc="left", fontsize=FONT_SIZE)
    panels[0].set_ylabel(r"Computed $T_\mathrm{c}$ (K)")
    handles = [
        *class_handles(),
        dashed_line_handle("geometric mean ratio"),
        band_handle("±1 geometric standard deviation"),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    save_figure(figure, directory, CALIBRATION_FIGURE_NAME, calibration_caption(labelled, stages))


def calibration_caption(labelled: pd.DataFrame, stages: dict[str, str]) -> str:
    """Return the calibration figure's caption for the `labelled` materials, one sentence per column of `stages`."""
    experimental = labelled["experimental_tc"].to_numpy()
    numbers = []
    for column, title in stages.items():
        statistics = error_statistics(labelled[column].to_numpy(), experimental)
        numbers.append(
            f"{title}, the geometric mean ratio is {statistics.geometric_mean_ratio:.2f} and the geometric standard "
            f"deviation {statistics.geometric_standard_deviation:.2f}"
        )
    return (
        f"Computed against experimental transition temperature of the {len(labelled)} labelled materials: (a) the "
        "Monte Carlo temperature times (S+1)/S, (b) the labels, calibrated leave-one-out. The dashed line is the "
        "geometric mean ratio of computed to experimental, the band one geometric standard deviation around it. "
        f"{'; '.join(numbers).capitalize()}."
    )
