"""Plot the core-hours of each drawn benchmark material, most expensive first, by whether it got a Tc label.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plots.paper_style import (
    GRID_COLOR,
    LABELLED_COLOR,
    TEXT_WIDTH,
    UNLABELLED_COLOR,
    formula_label,
    save_figure,
)

FIGURE_NAME = "costs"
FIGURE_HEIGHT = 2.6  # inches
CORE_HOUR_LIMITS = (5, 5000)
MARKER_SIZE = 4  # pt


def plot_costs(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the core-hours of each of `materials` as a dot on a log axis, filled if it got a label, into `directory`."""
    by_cost = materials.sort_values("core_hours", ascending=False).reset_index(drop=True)
    is_labelled = by_cost["tc_label"].notna()

    figure, axes = plt.subplots(figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    for rows, color, face_color, name in (
        (by_cost.loc[is_labelled], LABELLED_COLOR, LABELLED_COLOR, r"$T_\mathrm{c}$ label"),
        (by_cost.loc[~is_labelled], UNLABELLED_COLOR, "white", "no label"),
    ):
        axes.plot(
            rows.index, rows["core_hours"], linestyle="none", marker="o", markersize=MARKER_SIZE,
            markerfacecolor=face_color, markeredgecolor=color, markeredgewidth=0.8,
            label=name,
        )

    axes.set_yscale("log")
    axes.set_ylim(CORE_HOUR_LIMITS)
    axes.set_ylabel("Core-hours")
    axes.set_xticks(by_cost.index, [formula_label(formula) for formula in by_cost["formula"]], rotation=90)
    axes.tick_params(axis="x", length=0)
    axes.margins(x=0.02)
    axes.grid(color=GRID_COLOR, linewidth=0.5)
    axes.set_axisbelow(True)
    figure.legend(loc="outside upper center", ncols=2)
    save_figure(figure, directory, FIGURE_NAME, caption(by_cost))


def caption(by_cost: pd.DataFrame) -> str:
    """Return the figure's caption for the materials `by_cost`, most expensive first."""
    hours = by_cost["core_hours"]
    unlabelled_hours = hours[by_cost["tc_label"].isna()]
    first, second = (formula_label(formula) for formula in by_cost["formula"].iloc[:2])
    return (
        f"Core-hours of each randomly drawn material, on a logarithmic axis. The {len(unlabelled_hours)} materials "
        f"without a $T_\\mathrm{{c}}$ label used {unlabelled_hours.sum():,.0f} of {hours.sum():,.0f} core-hours, "
        f"{first} and {second} alone {hours.iloc[:2].sum():,.0f}."
    )
