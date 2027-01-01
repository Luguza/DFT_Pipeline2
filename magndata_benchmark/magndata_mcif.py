"""Read the MAGNDATA .mcif files in mcif/: structures, Tc and flow name."""

from __future__ import annotations

import re
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# Every .mcif in this folder can be submitted; the analysis reads those of submitted flows.
MCIF_DIRECTORY = Path(__file__).resolve().parent / "mcif"
# Loose enough to undo the small distortion the ordered phase leaves.
NUCLEAR_SYMPREC = 0.1  # Angstrom
# Each flow is named "<prefix> <MAGNDATA label> <run>", so the analysis finds it by name.
FLOW_NAME_PREFIX = "magndata"
# The first run of the shell loop, with the Materials Project U: oxides and fluorides only.
SHELL_LOOP_RUN = "shell loop"
# The run that puts the Materials Project U on the materials SHELL_LOOP_RUN ran without one.
HUBBARD_RUN = "hubbard u"
# The geometry test: one linear-response U per magnetic 3d element, also in the relaxation.
LINEAR_RESPONSE_U_RUN = "linear-response U"
# The main benchmark: the same U on the experimental structures, without relaxation.
EXPERIMENTAL_STRUCTURE_RUN = "linear-response U experimental structure"
# The number of e.g. `_transition_temperature 225(2)`; the uncertainty is dropped. No bounds (>293) or ranges (340-440).
TRANSITION_TEMPERATURE_PATTERN = re.compile(
    r"^_transition_temperature\s+['\"]?([0-9]*\.?[0-9]+)\s*(?:\([^)]*\))?\s*K?\s*['\"]?\s*$", re.MULTILINE
)


def mcif_paths() -> list[Path]:
    """Return every .mcif file in MCIF_DIRECTORY, sorted by name."""
    return sorted(MCIF_DIRECTORY.glob("*.mcif"))


def mcif_path_of_label(label: str) -> Path:
    """Return the .mcif file of the MAGNDATA entry `label`, e.g. 0.15."""
    return MCIF_DIRECTORY / f"{label}.mcif"


def read_magnetic_structure(mcif_path: Path) -> Structure:
    """Return the refined magnetic structure in `mcif_path`, with its moments as 'magmom'."""
    return CifParser(mcif_path).parse_structures(primitive=False)[0]


def nuclear_structure(magnetic_structure: Structure) -> Structure:
    """Return the primitive nuclear cell of `magnetic_structure`, without moments."""
    nuclear = magnetic_structure.copy()
    nuclear.remove_site_property("magmom")
    return SpacegroupAnalyzer(nuclear, symprec=NUCLEAR_SYMPREC).get_primitive_standard_structure()


def transition_temperature(mcif_path: Path) -> float:
    """Return the experimental transition temperature in `mcif_path`, in K."""
    match = TRANSITION_TEMPERATURE_PATTERN.search(mcif_path.read_text(encoding="utf-8", errors="ignore"))
    if match is None:
        raise ValueError(f"{mcif_path} has no exact _transition_temperature.")
    return float(match.group(1))


def flow_name(mcif_path: Path, run: str) -> str:
    """Return the name of the exchange flow of `mcif_path` in `run`, from its MAGNDATA label (the file stem)."""
    return f"{FLOW_NAME_PREFIX} {mcif_path.stem} {run}"


def label_of_flow(name: str) -> str:
    """Return the MAGNDATA label in the flow name `name`, the word after FLOW_NAME_PREFIX."""
    return name.removeprefix(f"{FLOW_NAME_PREFIX} ").split(" ", 1)[0]
