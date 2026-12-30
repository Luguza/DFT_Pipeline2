"""Draw every benchmark figure from the table analyze_benchmark wrote, into the table's folder.

Usage, from the repo root: python -m plots.plot_benchmark <analysis output dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from magndata_benchmark.analyze_benchmark import TABLE_FILE
from plots.paper_style import use_paper_style
from plots.plot_costs import plot_costs
from plots.plot_fit_quality import plot_fit_quality
from plots.plot_label_funnel import plot_label_funnel
from plots.plot_moments import plot_moments
from plots.plot_parity import plot_calibration, plot_parity

def main() -> None:
    """Draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path, help="Folder analyze_benchmark wrote to.")
    directory: Path = parser.parse_args().analysis_directory
    # As a number, the MAGNDATA label 0.180 would lose its last digit.
    materials = pd.read_csv(directory / TABLE_FILE, dtype={"entry": str})

    use_paper_style()
    for plot in (plot_label_funnel, plot_costs, plot_parity, plot_calibration, plot_moments, plot_fit_quality):
        plot(materials, directory)


if __name__ == "__main__":
    main()
