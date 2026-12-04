"""Plot the VAMPIRE temperature scan of the refitted model of every .mcif in mcif/.

One figure per material: magnetisation, specific heat, susceptibility and inverse
susceptibility with its Curie-Weiss fit, stacked over a shared temperature axis,
with the Monte Carlo and experimental Tc marked.

Usage, from the repo root: python -m magndata_benchmark.plot_scans <output dir> --shells <n>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from jobflow_remote import JobController
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
from pymatgen.io.vampire import VampireOutput

from atomate2.common.schemas.exchange import critical_temperature_or_none
from exchange import PROJECT
from magndata_benchmark.analyze_benchmark import find_flow, load_exchange_document, load_refit_scan
from magndata_benchmark.magndata_mcif import mcif_paths, transition_temperature
from magndata_benchmark.refit import refit_model
from plotting import (
    draw_inverse_susceptibility,
    draw_magnetisation,
    draw_specific_heat,
    draw_susceptibility,
    mark_transitions,
)

FIGURE_SIZE = (6, 10.5)  # inches
DPI = 200


def material_labels(model: HeisenbergModel) -> list[str]:
    """Return a label per VAMPIRE material, e.g. "Mn ↑": one per (sublattice, spin sign) of the ground state."""
    ground_state = model.magnetic_structures[0]
    labels: dict[tuple[int, bool], str] = {}
    for site, sublattice, magmom in zip(
        ground_state, model.sublattice_ids[0], ground_state.site_properties["magmom"], strict=True
    ):
        spin_up = magmom > 0
        labels.setdefault((sublattice, spin_up), f"{site.specie.symbol} {'↑' if spin_up else '↓'}")
    return list(labels.values())


def plot_scan(
    scan: VampireOutput,
    labels: list[str],
    monte_carlo_tc: float | None,
    experimental_tc: float,
    title: str,
    path: Path,
) -> None:
    """Plot M, C_v, chi and 1/chi of `scan` stacked over a shared temperature axis, to `path`."""
    figure, (magnetisation_axes, heat_axes, susceptibility_axes, inverse_axes) = plt.subplots(
        4, 1, sharex=True, figsize=FIGURE_SIZE
    )
    draw_magnetisation(magnetisation_axes, scan, labels)
    draw_specific_heat(heat_axes, scan)
    draw_susceptibility(susceptibility_axes, scan)
    has_fit = draw_inverse_susceptibility(inverse_axes, scan, monte_carlo_tc) is not None
    for axes in (magnetisation_axes, heat_axes, susceptibility_axes, inverse_axes):
        mark_transitions(axes, monte_carlo_tc, experimental_tc)

    magnetisation_axes.legend(frameon=False, fontsize=8)
    if has_fit:
        inverse_axes.legend(frameon=False, fontsize=8, loc="upper left")
    magnetisation_axes.set_title(title)
    inverse_axes.set_xlabel("Temperature (K)")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI)
    plt.close(figure)


def main() -> None:
    """Plot the scan of every refitted model that has one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="Folder for the figures.")
    parser.add_argument("--shells", type=int, required=True, help="Shells of the refitted models.")
    arguments = parser.parse_args()
    output_directory: Path = arguments.output_directory
    shells: int = arguments.shells
    output_directory.mkdir(parents=True, exist_ok=True)

    controller = JobController.from_project_name(PROJECT)
    for mcif_path in mcif_paths():
        document = load_exchange_document(controller, find_flow(controller, mcif_path))
        refit = None if document is None else refit_model(document.heisenberg_model, document.parent_structure, shells)
        scan = None if refit is None else load_refit_scan(controller, mcif_path, refit)
        if document is None or refit is None or scan is None:
            print(f"{mcif_path.stem}: no VAMPIRE scan of the refit, skipped", flush=True)
            continue
        path = output_directory / f"scan_{mcif_path.stem}_{document.formula_pretty}.png"
        plot_scan(
            scan,
            material_labels(refit.model),
            critical_temperature_or_none(scan),
            transition_temperature(mcif_path),
            f"{document.formula_pretty} (MAGNDATA {mcif_path.stem})",
            path,
        )
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
