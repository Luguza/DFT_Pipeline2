"""Submit a VAMPIRE scan of the refitted model of every .mcif in mcif/.

Usage, from the repo root: python -m magndata_benchmark.submit_refits --shells <n>
"""

from __future__ import annotations

import argparse

from jobflow_remote import JobController

from exchange import PROJECT, submit_vampire
from magndata_benchmark.analyze_benchmark import find_flow, load_exchange_document
from magndata_benchmark.magndata_mcif import mcif_paths, refit_flow_name
from magndata_benchmark.refit import refit_model


def main() -> None:
    """Refit the model of every flow with an ExchangeDocument and submit its VAMPIRE scan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shells", type=int, required=True, help="Shells of the refitted models.")
    shells: int = parser.parse_args().shells

    controller = JobController.from_project_name(PROJECT)
    for path in mcif_paths():
        document = load_exchange_document(controller, find_flow(controller, path))
        if document is None:
            print(f"{path.stem}: no exchange document, skipped", flush=True)
            continue
        refit = refit_model(document.heisenberg_model, document.parent_structure, shells)
        if refit is None:
            print(f"{path.stem}: no refit on the stable orderings, skipped", flush=True)
            continue
        submit_vampire(refit.model, name=refit_flow_name(path))
        print(f"submitted {refit_flow_name(path)}", flush=True)


if __name__ == "__main__":
    main()
