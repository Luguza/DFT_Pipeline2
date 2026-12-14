"""Draw the next benchmark materials from the HTFM MAGNDATA table and write their .mcif files to mcif/.

Candidates follow the first chunk's rules: commensurate, every moment on a 3d ion,
collinear, Tc of at least 30 K and a small primitive cell, and no open-4f element, as 4f
compounds are out of scope. Formulas already in mcif/ are
left out. The anion rule splits the candidates into anion compounds and intermetallics,
a stand-in for insulators and metals before any DFT, and a seeded random draw takes a
fixed number from each.

The table is Prediction_Model's data/magndata/filtered/magndata_filtered.csv: one entry
per formula, ambient conditions, with the raw .mcif text.

Usage, from the repo root: python -m magndata_benchmark.select_benchmark <table>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element, Structure
from pymatgen.electronic_structure.core import Magmom
from pymatgen.io.cif import CifParser

from magndata_benchmark.analyze_benchmark import NONMAGNETIC_MOMENT_THRESHOLD
from magndata_benchmark.magndata_mcif import MCIF_DIRECTORY, mcif_paths, read_magnetic_structure

# MAGNDATA labels start with 0. for k = 0 and 1. for other commensurate k; 2. and 3. are incommensurate.
COMMENSURATE_LABEL_PREFIXES = ("0.", "1.")
MIN_TRANSITION_TEMPERATURE = 30.0  # K
MAX_PRIMITIVE_ATOMS = 10
# Ce to Yb; La (4f0) and Lu (4f14) have no open 4f shell.
OPEN_4F_ATOMIC_NUMBERS = range(58, 71)

ANION_ELEMENTS = frozenset({"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N"})
ANION_COMPOUND = "anion compound"
INTERMETALLIC = "intermetallic"
DRAWS_PER_STRATUM = {ANION_COMPOUND: 25, INTERMETALLIC: 15}
RANDOM_SEED = 20261211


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


def stratum(formula_elements: set[str]) -> str:
    """Return the anion-rule stratum of a compound of `formula_elements`."""
    return ANION_COMPOUND if formula_elements & ANION_ELEMENTS else INTERMETALLIC


def is_candidate(magnetic: Structure) -> bool:
    """Return whether the refined `magnetic` structure has collinear moments, all on 3d ions, and no open-4f element."""
    return (
        has_only_3d_moments(magnetic)
        and Magmom.are_collinear(magnetic.site_properties["magmom"])
        and not any(element.Z in OPEN_4F_ATOMIC_NUMBERS for element in magnetic.composition.elements)
    )


def candidates(table: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of `table` that pass the selection rules and are not yet in mcif/, with their stratum."""
    taken = {read_magnetic_structure(path).composition.reduced_formula for path in mcif_paths()}
    # The table's primitive atom count is the primitive nuclear cell's, as in nuclear_structure.
    passing_table_rules = table[
        table["entry"].str.startswith(COMMENSURATE_LABEL_PREFIXES)
        & (table["T_trans"] >= MIN_TRANSITION_TEMPERATURE)
        & (table["natoms_prim"] <= MAX_PRIMITIVE_ATOMS)
    ]
    rows = []
    for entry, mcif in passing_table_rules[["entry", "mcif"]].itertuples(index=False):
        magnetic = CifParser.from_str(mcif).parse_structures(primitive=False)[0]
        if magnetic.composition.reduced_formula in taken or not is_candidate(magnetic):
            continue
        elements = {element.symbol for element in magnetic.composition.elements}
        rows.append({"entry": entry, "formula": magnetic.composition.reduced_formula, "stratum": stratum(elements)})
    return pd.DataFrame(rows).sort_values("entry", ignore_index=True)


def draw(pool: pd.DataFrame) -> pd.DataFrame:
    """Return DRAWS_PER_STRATUM rows of each stratum of `pool`, drawn with RANDOM_SEED."""
    generator = np.random.default_rng(RANDOM_SEED)
    return pd.concat(
        pool[pool["stratum"] == name].sample(n=count, random_state=generator)
        for name, count in DRAWS_PER_STRATUM.items()
    )


def main() -> None:
    """Draw the materials and write each one's .mcif to mcif/ under its MAGNDATA label."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="Prediction_Model's magndata_filtered.csv.")
    table_path: Path = parser.parse_args().table

    table = pd.read_csv(table_path, dtype={"entry": str})
    pool = candidates(table)
    print(pool["stratum"].value_counts().to_string())
    chosen = draw(pool)
    mcif_by_entry = table.set_index("entry")["mcif"]
    for entry in chosen["entry"]:
        (MCIF_DIRECTORY / f"{entry}.mcif").write_text(mcif_by_entry[entry], encoding="utf-8")
    print(chosen.to_string(index=False))


if __name__ == "__main__":
    main()
