"""Draw every benchmark figure from the table analyze_benchmark wrote, into the table's folder.

Usage, from the repo root: python -m plots.plot_benchmark <analysis output dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
from pymatgen.core import Composition

from magndata_benchmark.analyze_benchmark import TABLE_FILE
from magndata_benchmark.select_benchmark import stratum
from plots.paper_style import use_paper_style
from plots.plot_costs import plot_costs
from plots.plot_fit_quality import plot_fit_quality
from plots.plot_hubbard_bias import plot_hubbard_bias
from plots.plot_label_funnel import plot_label_funnel
from plots.plot_moments import plot_moments
from plots.plot_parity import plot_calibration, plot_parity

# MnF2, Cr2O3, Fe2O3 and NiO were picked by hand, and their shell-loop flows ran no relaxation.
HAND_PICKED_ENTRIES = ["0.15", "0.59", "0.65", "1.800"]


def read_materials(analysis_directory: Path) -> pd.DataFrame:
    """Return the table in `analysis_directory`, one material per row, with a `material_class` column."""
    # As a number, the MAGNDATA label 0.180 would lose its last digit.
    materials = pd.read_csv(analysis_directory / TABLE_FILE, dtype={"entry": str})
    materials["material_class"] = [
        stratum({element.symbol for element in Composition(formula).elements}) for formula in materials["formula"]
    ]
    return materials


def main() -> None:
    """Draw the figures: the funnel and the costs of the randomly drawn materials, the others of all."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path, help="Folder analyze_benchmark wrote to.")
    directory: Path = parser.parse_args().analysis_directory
    materials = read_materials(directory)
    drawn = materials.loc[~materials["entry"].isin(HAND_PICKED_ENTRIES)]

    use_paper_style()
    plot_label_funnel(drawn, directory)
    plot_costs(drawn, directory)
    for plot in (plot_parity, plot_calibration, plot_hubbard_bias, plot_moments, plot_fit_quality):
        plot(materials, directory)


if __name__ == "__main__":
    main()
