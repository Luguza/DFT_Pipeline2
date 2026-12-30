"""Plot where the benchmark's materials are lost between submission and Tc label.

A material that fails several filter rules counts once, at the first rule it fails.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plots.paper_style import LABELLED_COLOR, TEXT_WIDTH, save_figure

FIGURE_NAME = "label_funnel"
FIGURE_HEIGHT = 2.1  # inches
SUBMITTED = "submitted"
LABELLED = r"$T_\mathrm{c}$ label"


def count_stages(materials: pd.DataFrame) -> pd.Series:
    """Return how many materials were submitted, lost at each rule (most first) and labelled."""
    lost = materials["failed_rules"].str.split("; ").str[0].value_counts()
    return pd.concat(
        [pd.Series({SUBMITTED: len(materials)}), lost, pd.Series({LABELLED: materials["tc_label"].notna().sum()})]
    )


def plot_label_funnel(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the stages of `materials` as a waterfall into `directory`: each loss starts where those left end."""
    stages = count_stages(materials)
    losses = stages.drop([SUBMITTED, LABELLED])
    left_after_loss = stages[SUBMITTED] - losses.cumsum()
    bar_starts = left_after_loss.reindex(stages.index, fill_value=0)

    figure, axes = plt.subplots(figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    bars = axes.barh(stages.index, stages, left=bar_starts, height=0.65, color=LABELLED_COLOR)
    axes.bar_label(bars, [f"−{count}" if stage in losses.index else str(count) for stage, count in stages.items()], padding=3)

    axes.invert_yaxis()
    axes.set_xlim(0, stages[SUBMITTED] * 1.06)
    axes.set_xlabel("Number of materials")
    axes.tick_params(axis="y", length=0, labelsize=plt.rcParams["font.size"])
    save_figure(figure, directory, FIGURE_NAME, caption(stages))


def caption(stages: pd.Series) -> str:
    """Return the figure's caption for `stages`."""
    return (
        f"Where the {stages[SUBMITTED]} benchmark materials are lost. Each bar between the first and the last "
        "shows the materials lost at one rule. A material that fails several rules counts at the first one. "
        f"In the end, {stages[LABELLED]} of {stages[SUBMITTED]} materials get a $T_\\mathrm{{c}}$ label."
    )
