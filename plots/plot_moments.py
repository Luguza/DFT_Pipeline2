"""Plot the computed against the measured magnetic moment of every material.

The computed moment is that of the DFT's lowest ordering, or of the ferromagnetic relaxation
where no exchange fit exists. The measured one is MAGNDATA's.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.transforms import Bbox
from pymatgen.electronic_structure.core import Magmom

from magndata_benchmark.analyze_benchmark import NONMAGNETIC_MOMENT_THRESHOLD
from magndata_benchmark.magndata_mcif import mcif_path_of_label, read_magnetic_structure
from plots.material_points import draw_points, label_handles, name_points
from plots.paper_style import TEXT_WIDTH, save_figure

FIGURE_NAME = "moments"
FIGURE_HEIGHT = 3.2  # inches
MOMENT_LIMITS = (-0.25, 6)  # muB
NAMED_DIFFERENCE = 1  # muB


def measured_moment(entry: str) -> float:
    """Return the mean moment of the magnetic sites of the MAGNDATA entry `entry`, in muB."""
    site_moments = read_magnetic_structure(mcif_path_of_label(entry)).site_properties["magmom"]
    sizes = np.array([np.linalg.norm(Magmom(moment).moment) for moment in site_moments])
    return float(sizes[sizes > NONMAGNETIC_MOMENT_THRESHOLD].mean())


def is_off_limits(axes: Axes, box: Bbox) -> bool:
    """Return whether `box`, given in pixels, crosses the diagonal or the edge of `axes`."""
    (left, bottom), (right, top) = axes.transData.inverted().transform(box.get_points())
    crosses_diagonal = bottom < right and top > left
    crosses_edge = min(left, bottom) < MOMENT_LIMITS[0] or max(right, top) > MOMENT_LIMITS[1]
    return crosses_diagonal or crosses_edge


def name_outliers(axes: Axes, materials: pd.DataFrame) -> None:
    """Name each of `materials` whose moments differ by more than NAMED_DIFFERENCE."""
    differences = (materials["computed_moment"] - materials["measured_moment"]).abs()
    outliers = materials.loc[differences > NAMED_DIFFERENCE].sort_values("computed_moment")
    name_points(
        axes, outliers, materials, "measured_moment", "computed_moment",
        is_forbidden=lambda box: is_off_limits(axes, box),
    )


def plot_moments(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the computed against the measured moment of `materials` into `directory`."""
    with_moments = materials.assign(
        measured_moment=materials["entry"].map(measured_moment),
        computed_moment=materials["mean_moment"].fillna(materials["ferromagnetic_mean_moment"]),
    ).dropna(subset=["computed_moment"])

    figure, axes = plt.subplots(figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    axes.plot(MOMENT_LIMITS, MOMENT_LIMITS, color="black", linewidth=0.5)
    draw_points(axes, with_moments, "measured_moment", "computed_moment")
    axes.set(xlim=MOMENT_LIMITS, ylim=MOMENT_LIMITS, aspect="equal")
    axes.set_xlabel(r"Measured moment ($\mu_\mathrm{B}$)")
    axes.set_ylabel(r"Computed moment ($\mu_\mathrm{B}$)")
    figure.legend(handles=label_handles(), loc="outside upper center", ncols=2)

    figure.canvas.draw()  # fixes the layout, so pixel positions are final
    name_outliers(axes, with_moments)
    save_figure(figure, directory, FIGURE_NAME, caption(with_moments))


def caption(with_moments: pd.DataFrame) -> str:
    """Return the figure's caption for the materials `with_moments`."""
    too_small = (with_moments["computed_moment"] < with_moments["measured_moment"]).sum()
    return (
        "Computed against measured magnetic moment. Measured moments are from MAGNDATA. Computed ones are from the "
        "lowest ordering, or from the ferromagnetic relaxation where no exchange fit exists. Materials off by more "
        rf"than {NAMED_DIFFERENCE} $\mu_\mathrm{{B}}$ are named. The computed moment is too small for {too_small} of "
        f"{len(with_moments)} materials."
    )
