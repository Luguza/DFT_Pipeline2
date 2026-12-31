"""Submit the exchange flow of .mcif files in mcif/, on the relaxed or on the experimental structure.

A material that already has a flow in this run is skipped.

Usage, from the repo root: python -m magndata_benchmark.submit_benchmark [<label> ...] [--no-relax]
With no label, every .mcif in mcif/ is submitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from jobflow_remote import JobController

from exchange import PROJECT, submit_structure
from magndata_benchmark.magndata_mcif import (
    EXPERIMENTAL_STRUCTURE_RUN,
    LINEAR_RESPONSE_U_RUN,
    flow_name,
    mcif_paths,
    nuclear_structure,
    read_magnetic_structure,
)

# The ctun project of the two runs; each has its own project in it.
JOB_RECORD_PROJECT = "dft_pipeline2/magndata_benchmark/linear_response_u"


def has_flow(controller: JobController, mcif_path: Path, run: str) -> bool:
    """Return whether an exchange flow of `mcif_path` in `run` exists."""
    return bool(controller.get_flows_info(name=f"{flow_name(mcif_path, run)} (*"))


def submit(controller: JobController, mcif_path: Path, relax: bool) -> None:
    """Submit the exchange flow of `mcif_path`, relaxing first if `relax`, unless it has one."""
    run = LINEAR_RESPONSE_U_RUN if relax else EXPERIMENTAL_STRUCTURE_RUN
    name = flow_name(mcif_path, run)
    if has_flow(controller, mcif_path, run):
        print(f"{name}: already submitted, skipped", flush=True)
        return
    structure = nuclear_structure(read_magnetic_structure(mcif_path))
    geometry = "relaxed" if relax else "experimental"
    submit_structure(
        structure,
        name=name,
        relax=relax,
        job_record_project=f"{JOB_RECORD_PROJECT}/{geometry}",
        job_record_note=(
            f"{structure.reduced_formula} ({mcif_path.stem}), {geometry} structure: MAGNDATA benchmark, linear-response U"
        ),
    )
    print(f"submitted {name}", flush=True)


def main() -> None:
    """Submit one exchange flow per chosen .mcif in mcif/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="*", help="MAGNDATA labels, e.g. 0.15.")
    parser.add_argument("--no-relax", action="store_true", help="Compute on the experimental structure.")
    arguments = parser.parse_args()
    labels = set(arguments.labels)

    controller = JobController.from_project_name(PROJECT)
    for path in mcif_paths():
        if not labels or path.stem in labels:
            submit(controller, path, relax=not arguments.no_relax)


if __name__ == "__main__":
    main()
