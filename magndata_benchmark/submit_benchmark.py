"""Submit the shell-loop exchange flow of .mcif files in mcif/.

A material relaxed in the benchmark run starts the loop from that relaxed parent, so the
loop repeats no relaxation. A material new to mcif/ gets the full flow, relaxation
first. A material whose shell-loop flow already exists is skipped.

Usage, from the repo root: python -m magndata_benchmark.submit_benchmark [<label> ...]
With no label, every .mcif in mcif/ is submitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from jobflow_remote import JobController

from exchange import PROJECT, submit_structure
from magndata_benchmark.analyze_benchmark import find_flow, load_exchange_document
from magndata_benchmark.magndata_mcif import (
    BENCHMARK_RUN,
    SHELL_LOOP_RUN,
    flow_name,
    mcif_paths,
    nuclear_structure,
    read_magnetic_structure,
)


def has_flow(controller: JobController, mcif_path: Path, run: str) -> bool:
    """Return whether an exchange flow of `mcif_path` in `run` exists."""
    return bool(controller.get_flows_info(name=f"{flow_name(mcif_path, run)} (*"))


def submit(controller: JobController, mcif_path: Path) -> None:
    """Submit the shell-loop flow of `mcif_path`: on its relaxed parent if it has one, else relaxing first."""
    name = flow_name(mcif_path, SHELL_LOOP_RUN)
    if has_flow(controller, mcif_path, SHELL_LOOP_RUN):
        print(f"{name}: already submitted, skipped", flush=True)
        return
    if not has_flow(controller, mcif_path, BENCHMARK_RUN):
        submit_structure(nuclear_structure(read_magnetic_structure(mcif_path)), name=name)
        print(f"submitted {name}, relaxing first", flush=True)
        return
    document = load_exchange_document(controller, find_flow(controller, mcif_path, BENCHMARK_RUN))
    if document is None:
        print(f"{mcif_path.stem}: benchmark run has no relaxed parent, skipped", flush=True)
        return
    submit_structure(document.parent_structure, name=name, relax=False)
    print(f"submitted {name} on the relaxed parent", flush=True)


def main() -> None:
    """Submit one shell-loop flow per chosen .mcif in mcif/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="*", help="MAGNDATA labels, e.g. 0.15.")
    labels = set(parser.parse_args().labels)

    controller = JobController.from_project_name(PROJECT)
    for path in mcif_paths():
        if not labels or path.stem in labels:
            submit(controller, path)


if __name__ == "__main__":
    main()
