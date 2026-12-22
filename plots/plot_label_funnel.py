"""Plot where the benchmark's drawn materials are lost between submission and Tc label.

A material that fails several filter rules counts once, at the first rule it fails.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from magndata_benchmark.select_benchmark import ANION_COMPOUND, INTERMETALLIC
from plots.paper_style import CLASS_COLORS, SMALL_FONT_SIZE, TEXT_WIDTH, save_figure

FIGURE_NAME = "label_funnel"
FIGURE_HEIGHT = 2.1  # inches
COUNT_COLORS = {ANION_COMPOUND: "white", INTERMETALLIC: "black"}  # readable on the class colours
SUBMITTED = "submitted"
LABELLED = r"$T_\mathrm{c}$ label"


def count_stages(materials: pd.DataFrame) -> pd.DataFrame:
    """Return the materials per class (columns) submitted, lost at each rule (most first) and labelled (rows)."""
    first_failed_rule = materials["failed_rules"].str.split("; ").str[0]
    lost = pd.crosstab(first_failed_rule, materials["material_class"])
    lost = lost.loc[lost.sum(axis="columns").sort_values(ascending=False, kind="stable").index]
    submitted = materials["material_class"].value_counts().rename(SUBMITTED)
    labelled = materials.loc[materials["tc_label"].notna(), "material_class"].value_counts().rename(LABELLED)
    stages = pd.concat([submitted.to_frame().T, lost, labelled.to_frame().T])
    return stages[list(CLASS_COLORS)].fillna(0).astype(int)


def plot_label_funnel(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the stages of `materials` as a waterfall into `directory`: each loss starts where those left end."""
    stages = count_stages(materials)
    totals = stages.sum(axis="columns")
    losses = totals.drop([SUBMITTED, LABELLED])
    left_after_loss = totals[SUBMITTED] - losses.cumsum()
    segment_starts = left_after_loss.reindex(stages.index, fill_value=0)

    figure, axes = plt.subplots(figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    for class_name, color in CLASS_COLORS.items():
        counts = stages[class_name]
        bars = axes.barh(
            stages.index, counts, left=segment_starts, height=0.65, color=color,
            edgecolor="white", linewidth=0.5, label=class_name,
        )
        axes.bar_label(
            bars, [str(count) if count else "" for count in counts],
            label_type="center", color=COUNT_COLORS[class_name], fontsize=SMALL_FONT_SIZE,
        )
        segment_starts = segment_starts + counts
    for stage, total in totals.items():
        sign = "−" if stage in losses.index else ""
        axes.annotate(
            f"{sign}{total}", (segment_starts[stage], stage), xytext=(3, 0), textcoords="offset points", va="center"
        )

    axes.invert_yaxis()
    axes.set_xlim(0, totals[SUBMITTED] * 1.06)
    axes.set_xlabel("Number of materials")
    axes.tick_params(axis="y", length=0, labelsize=plt.rcParams["font.size"])
    axes.legend(loc="lower right")
    save_figure(figure, directory, FIGURE_NAME, caption(stages))


def caption(stages: pd.DataFrame) -> str:
    """Return the figure's caption for `stages`."""
    totals = stages.sum(axis="columns")
    return (
        f"Where the {totals[SUBMITTED]} randomly drawn materials are lost. Each bar between the first and the last "
        "shows the materials lost at one rule. A material that fails several rules counts at the first one. "
        f"In the end, {totals[LABELLED]} of {totals[SUBMITTED]} materials get a $T_\\mathrm{{c}}$ label."
    )
