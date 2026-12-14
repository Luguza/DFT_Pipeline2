"""Plot the benchmark's Tc labels against experiment, from the table analyze_benchmark wrote.

Usage, from the repo root: python -m slides_export.plot_parity <analysis output dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from magndata_benchmark.analyze_benchmark import CLOSE_FACTOR, TABLE_FILE
from slides_export.plotting import GRIDLINE, INK_MUTED, SERIES_COLORS

PARITY_PLOT_FILE = "parity.png"
LABEL_COLOR = SERIES_COLORS[0]  # blue
REMOVED_COLOR = SERIES_COLORS[1]  # aqua


def plot_parity(table: pd.DataFrame, path: Path) -> None:
    """Plot each entry's Tc against experiment on log axes, kept and removed marked, to `path`."""
    labelled = table[table["tc_label"].notna()]
    removed = table[table["tc_label"].isna() & table["monte_carlo_tc"].notna()]
    figure, axes = plt.subplots(figsize=(5.5, 5.5))

    all_values = pd.concat(
        [table["experimental_tc"], labelled["tc_label"], removed["monte_carlo_tc"]]
    )
    limits = np.array([all_values.min() * 0.7, all_values.max() * 1.4])
    axes.fill_between(
        limits,
        limits / CLOSE_FACTOR,
        limits * CLOSE_FACTOR,
        color=GRIDLINE,
        alpha=0.6,
        linewidth=0,
        label=f"within a factor {CLOSE_FACTOR}",
    )
    axes.plot(limits, limits, color=INK_MUTED, linewidth=1)

    series = [
        (labelled, "tc_label", LABEL_COLOR, "o", "label (leave-one-out calibrated)"),
        (removed, "monte_carlo_tc", REMOVED_COLOR, "s", "removed by filter (uncalibrated)"),
    ]
    for rows, column, color, marker, label in series:
        axes.scatter(
            rows["experimental_tc"], rows[column], s=64, color=color, marker=marker,
            edgecolors="white", linewidths=2, label=label, zorder=3,
        )
        for _index, row in rows.iterrows():
            axes.annotate(
                row["formula"], (row["experimental_tc"], row[column]),
                xytext=(5, 4), textcoords="offset points", fontsize=8, color="black",
            )

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(limits)
    axes.set_ylim(limits)
    axes.set_xlabel("experimental Tc (K)")
    axes.set_ylabel("computed Tc (K)")
    axes.grid(color=GRIDLINE, linewidth=0.8)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    axes.legend(frameon=False, fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)



def main() -> None:
    """Plot the parity plot next to the table in the analysis output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path, help="Folder analyze_benchmark wrote to.")
    analysis_directory: Path = parser.parse_args().analysis_directory
    table = pd.read_csv(analysis_directory / TABLE_FILE)
    plot_parity(table, analysis_directory / PARITY_PLOT_FILE)


if __name__ == "__main__":
    main()
