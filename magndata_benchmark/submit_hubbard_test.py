"""Submit the exchange flow of benchmark materials with the Materials Project U, to compare with their run without one.

The Materials Project input set gives no U to compounds without oxygen or fluorine. The
flow is that of the shell-loop run, relaxation first, so only the U differs.

Usage, from the repo root: python -m magndata_benchmark.submit_hubbard_test <label> [<label> ...]
"""

from __future__ import annotations

import argparse

from jobflow_remote import JobController
from pymatgen.io.vasp.sets import MPRelaxSet

from exchange import PROJECT, submit_structure
from magndata_benchmark.magndata_mcif import (
    HUBBARD_RUN,
    flow_name,
    mcif_path_of_label,
    nuclear_structure,
    read_magnetic_structure,
)
from magndata_benchmark.submit_benchmark import has_flow

# eV: the Materials Project values for oxides, applied whatever the anion
U_BY_METAL: dict[str, float] = MPRelaxSet.CONFIG["INCAR"]["LDAUU"]["O"]


def main() -> None:
    """Submit one flow with U_BY_METAL per label."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+", help="MAGNDATA labels, e.g. 1.619 for MnS.")

    controller = JobController.from_project_name(PROJECT)
    for label in parser.parse_args().labels:
        mcif_path = mcif_path_of_label(label)
        name = flow_name(mcif_path, HUBBARD_RUN)
        if has_flow(controller, mcif_path, HUBBARD_RUN):
            print(f"{name}: already submitted, skipped", flush=True)
            continue
        submit_structure(nuclear_structure(read_magnetic_structure(mcif_path)), name=name, u_by_metal=U_BY_METAL)
        print(f"submitted {name}", flush=True)


if __name__ == "__main__":
    main()
