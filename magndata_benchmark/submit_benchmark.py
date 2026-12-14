"""Submit the shell-loop exchange flow of .mcif files in mcif/, on the relaxed parent of
the benchmark run, so the loop repeats no relaxation.

Usage, from the repo root: python -m magndata_benchmark.submit_benchmark [<label> ...]
With no label, every .mcif in mcif/ is submitted.
"""

from __future__ import annotations

import argparse

from jobflow_remote import JobController

from exchange import PROJECT, submit_structure
from magndata_benchmark.analyze_benchmark import find_flow, load_exchange_document
from magndata_benchmark.magndata_mcif import BENCHMARK_RUN, SHELL_LOOP_RUN, flow_name, mcif_paths


def main() -> None:
    """Submit one shell-loop flow per chosen .mcif in mcif/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="*", help="MAGNDATA labels, e.g. 0.15.")
    labels = set(parser.parse_args().labels)

    controller = JobController.from_project_name(PROJECT)
    for path in mcif_paths():
        if labels and path.stem not in labels:
            continue
        document = load_exchange_document(controller, find_flow(controller, path, BENCHMARK_RUN))
        if document is None:
            print(f"{path.stem}: no relaxed parent, skipped", flush=True)
            continue
        name = flow_name(path, SHELL_LOOP_RUN)
        submit_structure(document.parent_structure, name=name, relax=False)
        print(f"submitted {name}", flush=True)


if __name__ == "__main__":
    main()
