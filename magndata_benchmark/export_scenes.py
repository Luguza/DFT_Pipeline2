"""Export a Crystal Toolkit scene of every .mcif's magnetic cell, with its moments, as JSON.

The slide deck of the benchmark draws these scenes in three.js.

Usage, from the repo root: python -m magndata_benchmark.export_scenes <output dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from crystal_toolkit.core.legend import Legend
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Structure
from pymatgen.electronic_structure.core import Magmom

from magndata_benchmark.magndata_mcif import mcif_paths, read_magnetic_structure

# Crystal Toolkit's defaults: VESTA's element colors, all atoms of one radius.
COLOR_SCHEME = "VESTA"
RADIUS_STRATEGY = "uniform"
UNIFORM_ATOM_RADIUS = 0.5  # Angstrom
# The largest moment of a structure is drawn this long; the others in proportion.
LONGEST_MOMENT_ARROW = 2.8  # Angstrom


def magmom_scale(structure: Structure) -> float:
    """Return Crystal Toolkit's `magmom_scale` that draws the largest moment LONGEST_MOMENT_ARROW long."""
    largest_moment = max(np.linalg.norm(Magmom(magmom).get_moment()) for magmom in structure.site_properties["magmom"])
    # Crystal Toolkit draws a moment m as an arrow of length 2 * magmom_scale * radius * |m|.
    return LONGEST_MOMENT_ARROW / (2 * UNIFORM_ATOM_RADIUS * largest_moment)


def scene_json(structure: Structure) -> dict[str, object]:
    """Return the Crystal Toolkit scene of `structure`, its atoms, bonds, cell and moments, as a JSON dict."""
    graph = StructureGraph.from_local_env_strategy(structure, CrystalNN())
    legend = Legend(structure, color_scheme=COLOR_SCHEME, radius_scheme=RADIUS_STRATEGY)
    scene = graph.get_scene(
        bonded_sites_outside_unit_cell=False,
        hide_incomplete_edges=True,
        legend=legend,
        site_get_scene_kwargs={"magmom_scale": magmom_scale(structure)},
    )
    scene_dict: dict[str, object] = scene.to_json()
    return {"scene": scene_dict, "legend": legend.get_legend()}


def main() -> None:
    """Write <MAGNDATA label>.json per .mcif in mcif/ to the output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output_dir: Path = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in mcif_paths():
        scene = scene_json(read_magnetic_structure(path))
        output_path = output_dir / f"{path.stem}.json"
        output_path.write_text(json.dumps(scene, default=np.ndarray.tolist), encoding="utf-8")
        print(f"wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
