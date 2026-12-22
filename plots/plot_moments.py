"""Plot the computed against the measured magnetic moment of every material, apart for DFT with and without a Hubbard U.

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
from plots.material_points import class_handles, draw_points, name_points, point_handle
from plots.paper_style import FONT_SIZE, TEXT_WIDTH, save_figure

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


def draw_group(axes: Axes, materials: pd.DataFrame, title: str) -> None:
    """Draw the moments of `materials` under `title`."""
    axes.plot(MOMENT_LIMITS, MOMENT_LIMITS, color="black", linewidth=0.5)
    draw_points(axes, materials, "measured_moment", "computed_moment")
    axes.set(xlim=MOMENT_LIMITS, ylim=MOMENT_LIMITS, aspect="equal")
    axes.set_xlabel(r"Measured moment ($\mu_\mathrm{B}$)")
    axes.set_title(title, loc="left", fontsize=FONT_SIZE)


def name_outliers(axes: Axes, materials: pd.DataFrame) -> None:
    """Name each of `materials` whose moments differ by more than NAMED_DIFFERENCE."""
    differences = (materials["computed_moment"] - materials["measured_moment"]).abs()
    outliers = materials.loc[differences > NAMED_DIFFERENCE].sort_values("computed_moment")
    name_points(
        axes, outliers, materials, "measured_moment", "computed_moment",
        is_forbidden=lambda box: is_off_limits(axes, box),
    )


def plot_moments(materials: pd.DataFrame, directory: Path) -> None:
    """Plot the moments of `materials` in one panel with and one without a Hubbard U, into `directory`."""
    with_statics = materials.dropna(subset=["has_hubbard_u"])
    with_moments = with_statics.assign(
        measured_moment=with_statics["entry"].map(measured_moment),
        computed_moment=with_statics["mean_moment"].fillna(with_statics["ferromagnetic_mean_moment"]),
    )
    has_u = with_moments["has_hubbard_u"].astype(bool)
    groups = {"(a)": with_moments.loc[has_u], "(b)": with_moments.loc[~has_u]}
    figure, panels = plt.subplots(1, len(groups), sharey=True, figsize=(TEXT_WIDTH, FIGURE_HEIGHT))
    for axes, (title, group) in zip(panels, groups.items(), strict=True):
        draw_group(axes, group, title)
    panels[0].set_ylabel(r"Computed moment ($\mu_\mathrm{B}$)")
    handles = [*class_handles(), point_handle("black", "label"), point_handle("black", "no label", filled=False)]
    figure.legend(handles=handles, loc="outside upper center", ncols=4)

    figure.canvas.draw()  # fixes the layout, so pixel positions are final
    for axes, group in zip(panels, groups.values(), strict=True):
        name_outliers(axes, group)
    save_figure(figure, directory, FIGURE_NAME, caption(*groups.values()))


def caption(with_u: pd.DataFrame, without_u: pd.DataFrame) -> str:
    """Return the figure's caption for the materials `with_u` and `without_u`."""
    too_small_with_u, too_small_without_u = (
        (group["computed_moment"] < group["measured_moment"]).sum() for group in (with_u, without_u)
    )
    return (
        "Computed against measured magnetic moment for DFT (a) with and (b) without a Hubbard $U$. Measured moments "
        "are from MAGNDATA. Computed ones are from the lowest ordering, or from the ferromagnetic relaxation where no "
        rf"exchange fit exists. Materials off by more than {NAMED_DIFFERENCE} $\mu_\mathrm{{B}}$ are named. The "
        f"computed moment is too small for {too_small_with_u} of {len(with_u)} materials with $U$ and for "
        f"{too_small_without_u} of {len(without_u)} without."
    )
