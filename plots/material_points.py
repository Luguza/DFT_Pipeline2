"""Draw materials as points and name them: colour for the material class, filled for a label, open for none."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

from magndata_benchmark.analyze_benchmark import CLOSE_FACTOR
from plots.paper_style import BAND_COLOR, BAND_EDGE_COLOR, CLASS_COLORS, SMALL_FONT_SIZE, formula_label

MARKER_SIZE = 4  # pt
MARKER_EDGE_WIDTH = 0.8  # pt
POINTS_PER_INCH = 72
# Where a name may stand, best first: offset from the marker's centre in pt, and the alignment there.
NAME_PLACES = (
    ((-3.5, 0), "right", "center"),
    ((3.5, 0), "left", "center"),
    ((0, 3.5), "center", "bottom"),
    ((0, -3.5), "center", "top"),
    ((-3.5, 5), "right", "bottom"),
    ((3.5, -5), "left", "top"),
)


def draw_points(axes: Axes, materials: pd.DataFrame, x: str, y: str) -> None:
    """Draw each of `materials` at its columns `x` and `y`."""
    for class_name, color in CLASS_COLORS.items():
        in_class = materials.loc[materials["material_class"] == class_name]
        is_labelled = in_class["tc_label"].notna()
        for rows, face_color in ((in_class.loc[is_labelled], color), (in_class.loc[~is_labelled], "white")):
            axes.plot(
                rows[x], rows[y], linestyle="none", marker="o", markersize=MARKER_SIZE,
                markerfacecolor=face_color, markeredgecolor=color, markeredgewidth=MARKER_EDGE_WIDTH,
            )


def point_handle(color: str, label: str, filled: bool = True) -> Line2D:
    """Return the legend entry `label` with a marker as `draw_points` draws it."""
    return Line2D(
        [], [], linestyle="none", marker="o", markersize=MARKER_SIZE, markeredgewidth=MARKER_EDGE_WIDTH,
        markeredgecolor=color, markerfacecolor=color if filled else "white", label=label,
    )


def class_handles() -> list[Line2D]:
    """Return one legend entry per material class."""
    return [point_handle(color, class_name) for class_name, color in CLASS_COLORS.items()]


def label_handles() -> list[Line2D]:
    """Return the legend entries of materials with a Tc label and of those the filter removed."""
    return [point_handle("black", "label"), point_handle("black", "removed by filter", filled=False)]


def band_handle() -> Patch:
    """Return the legend entry of the band of close Tc's."""
    return Patch(
        facecolor=BAND_COLOR, edgecolor=BAND_EDGE_COLOR, linewidth=0.5, label=f"within a factor {CLOSE_FACTOR}"
    )


def dashed_line_handle(label: str) -> Line2D:
    """Return the legend entry `label` of a dashed black line."""
    return Line2D([], [], color="black", linewidth=1, linestyle="--", label=label)


def marker_boxes(axes: Axes, materials: pd.DataFrame, x: str, y: str) -> list[Bbox]:
    """Return the box each marker of `materials` covers on `axes`, in pixels."""
    centers = axes.transData.transform(materials[[x, y]].to_numpy())
    half_width = MARKER_SIZE / 2 * axes.figure.dpi / POINTS_PER_INCH
    return [Bbox([center - half_width, center + half_width]) for center in centers]


def name_points(
    axes: Axes,
    named: pd.DataFrame,
    materials: pd.DataFrame,
    x: str,
    y: str,
    is_forbidden: Callable[[Bbox], bool] = lambda box: False,
) -> None:
    """Name each row of `named`, in order, at the first of NAME_PLACES free of other names and of `materials`' markers.

    Call it once the figure's layout is final. `is_forbidden` rules out further places, by the name's box in pixels.
    """
    taken = marker_boxes(axes, materials, x, y)
    for formula, x_value, y_value in named[["formula", x, y]].itertuples(index=False):
        name = axes.annotate(
            formula_label(formula), (x_value, y_value), xytext=(0, 0), textcoords="offset points",
            fontsize=SMALL_FONT_SIZE,
        )
        for offset, horizontal_alignment, vertical_alignment in NAME_PLACES:
            name.xyann = offset
            name.set(horizontalalignment=horizontal_alignment, verticalalignment=vertical_alignment)
            box = name.get_window_extent()
            if not is_forbidden(box) and not any(box.overlaps(other) for other in taken):
                break
        else:
            print(f"{formula}: no free place for its name, check the plot")
        taken.append(name.get_window_extent())
