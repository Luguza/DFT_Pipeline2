"""Write the .mcif file of every MAGNDATA material the benchmark covers to mcif/.

The benchmark covers collinear, commensurate magnets with a computed band gap, all moments
on 3d ions, no open 4f shell, a Tc of at least 30 K and a small primitive cell. The band
gap is Materials Project's. A gap of zero there does not show a metal, so some insulators
are lost.

The input is MAGNDATA's bulk download, unpacked: one .mcif file per entry, named by its label.

Usage, from the repo root: python -m magndata_benchmark.select_benchmark <folder of .mcif files>
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from mp_api.client import MPRester
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure
from pymatgen.electronic_structure.core import Magmom
from pymatgen.symmetry.analyzer import SymmetryUndeterminedError

from magndata_benchmark.analyze_benchmark import NONMAGNETIC_MOMENT_THRESHOLD
from magndata_benchmark.magndata_mcif import (
    MCIF_DIRECTORY,
    nuclear_structure,
    read_magnetic_structure,
    transition_temperature,
)

# LaCrO3 at 2.18 and 6.59 GPa: its Tc there is above the one at ambient pressure.
HIGH_PRESSURE_LABELS = ("0.416", "0.417")
# MAGNDATA labels start with 0. for k = 0 and 1. for other commensurate k; 2. and 3. are incommensurate.
COMMENSURATE_LABEL_PREFIXES = ("0.", "1.")
MIN_TRANSITION_TEMPERATURE = 30.0  # K
MAX_PRIMITIVE_ATOMS = 20
# Ce to Yb; La (4f0) and Lu (4f14) have no open 4f shell.
OPEN_4F_ATOMIC_NUMBERS = range(58, 71)


@dataclass(frozen=True)
class MagndataEntry:
    """One MAGNDATA entry: its file, its measured Tc in K and its refined magnetic structure."""

    path: Path
    transition_temperature: float
    magnetic_structure: Structure

    @property
    def label(self) -> str:
        """The MAGNDATA label, e.g. 0.15."""
        return self.path.stem

    @property
    def formula(self) -> str:
        """The reduced formula."""
        return self.magnetic_structure.composition.reduced_formula


# --- Reading -------------------------------------------------------------------------


def read_entries(directory: Path) -> list[MagndataEntry]:
    """Return the entries in `directory` at ambient pressure with an exact Tc and a structure without partial occupancy."""
    entries = []
    for path in sorted(directory.glob("*.mcif")):
        if path.stem in HIGH_PRESSURE_LABELS:
            continue
        try:
            entry = MagndataEntry(path, transition_temperature(path), read_magnetic_structure(path))
        except (ValueError, NotImplementedError):  # no exact Tc, or a structure pymatgen cannot read
            continue
        if entry.magnetic_structure.is_ordered:
            entries.append(entry)
    return entries


def highest_transitions(entries: list[MagndataEntry]) -> list[MagndataEntry]:
    """Return the entry with the highest Tc of each formula: lower ones are transitions between ordered phases."""
    highest: dict[str, MagndataEntry] = {}
    for entry in entries:
        if (
            entry.formula not in highest
            or entry.transition_temperature > highest[entry.formula].transition_temperature
        ):
            highest[entry.formula] = entry
    return list(highest.values())


# --- Selection -----------------------------------------------------------------------


def is_3d_metal(element: Element) -> bool:
    """Return whether `element` is a transition metal of the fourth period, Sc to Zn."""
    return element.is_transition_metal and element.row == 4


def has_only_3d_moments(magnetic: Structure) -> bool:
    """Return whether every site of `magnetic` with a moment is a 3d transition metal."""
    return all(
        is_3d_metal(Element(site.specie.symbol))
        for site, moment in zip(magnetic, magnetic.site_properties["magmom"], strict=True)
        if np.linalg.norm(Magmom(moment).moment) > NONMAGNETIC_MOMENT_THRESHOLD
    )


def is_in_scope(entry: MagndataEntry) -> bool:
    """Return whether the magnetism of `entry` is in the benchmark's scope."""
    magnetic = entry.magnetic_structure
    return (
        entry.label.startswith(COMMENSURATE_LABEL_PREFIXES)
        and entry.transition_temperature >= MIN_TRANSITION_TEMPERATURE
        and has_only_3d_moments(magnetic)
        and Magmom.are_collinear(magnetic.site_properties["magmom"])
        and not any(element.Z in OPEN_4F_ATOMIC_NUMBERS for element in magnetic.composition.elements)
    )


def small_nuclear_structures(entries: list[MagndataEntry]) -> dict[str, Structure]:
    """Return the nuclear structure, by label, of each of `entries` with at most MAX_PRIMITIVE_ATOMS atoms."""
    structures: dict[str, Structure] = {}
    for entry in entries:
        try:
            nuclear = nuclear_structure(entry.magnetic_structure)
        except SymmetryUndeterminedError:  # no primitive cell, so it could not be submitted either
            continue
        if len(nuclear) <= MAX_PRIMITIVE_ATOMS:
            structures[entry.label] = nuclear
    return structures


def materials_project_gaps(structures: dict[str, Structure]) -> pd.DataFrame:
    """Return the most stable matching Materials Project entry of each of `structures`, with its band gap in eV."""
    formulas = sorted({structure.composition.reduced_formula for structure in structures.values()})
    with MPRester(mute_progress_bars=True) as mp_rester:
        documents = mp_rester.materials.summary.search(
            formula=formulas, fields=["material_id", "structure", "band_gap", "energy_above_hull"]
        )
    most_stable_first = sorted(documents, key=lambda document: document.energy_above_hull)
    matcher = StructureMatcher()
    rows = []
    for label, structure in structures.items():
        match = next((document for document in most_stable_first if matcher.fit(structure, document.structure)), None)
        if match is not None:
            rows.append(
                {
                    "label": label,
                    "formula": structure.composition.reduced_formula,
                    "atoms": len(structure),
                    "mp_id": str(match.material_id),
                    "band_gap": match.band_gap,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Select the materials, copy each one's .mcif to mcif/ and print how many each step leaves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder with MAGNDATA's .mcif files.")
    directory: Path = parser.parse_args().directory

    entries = read_entries(directory)
    materials = highest_transitions(entries)
    in_scope = [entry for entry in materials if is_in_scope(entry)]
    structures = small_nuclear_structures(in_scope)
    gaps = materials_project_gaps(structures)
    selected = gaps[gaps["band_gap"] > 0]
    for label in selected["label"]:
        shutil.copyfile(directory / f"{label}.mcif", MCIF_DIRECTORY / f"{label}.mcif")

    print(selected.to_string(index=False))
    print(f"\n{len(entries):5} entries with an exact Tc and a readable, fully occupied structure")
    print(f"{len(materials):5} formulas")
    print(f"{len(in_scope):5} with their magnetism in scope")
    print(f"{len(structures):5} with at most {MAX_PRIMITIVE_ATOMS} atoms per primitive cell")
    print(f"{len(gaps):5} in Materials Project")
    print(f"{len(selected):5} with a band gap")


if __name__ == "__main__":
    main()
