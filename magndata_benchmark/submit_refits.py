"""Submit a VAMPIRE scan of the refitted model of every .mcif in mcif/.

Usage, from the repo root: python -m magndata_benchmark.submit_refits
"""

from __future__ import annotations

from jobflow_remote import JobController

from exchange import PROJECT, submit_vampire
from magndata_benchmark.analyze_benchmark import find_flow, load_exchange_document
from magndata_benchmark.magndata_mcif import mcif_paths, refit_flow_name
from magndata_benchmark.refit import select_model


def main() -> None:
    """Refit the model of every flow with an ExchangeDocument and submit its VAMPIRE scan."""
    controller = JobController.from_project_name(PROJECT)
    for path in mcif_paths():
        document = load_exchange_document(controller, find_flow(controller, path))
        if document is None:
            print(f"{path.stem}: no exchange document, skipped", flush=True)
            continue
        selected = select_model(document.heisenberg_model, document.parent_structure)
        if selected is None:
            print(f"{path.stem}: no refit on the stable orderings, skipped", flush=True)
            continue
        submit_vampire(selected.model, name=refit_flow_name(path))
        print(f"submitted {refit_flow_name(path)}: {selected.shells} shells", flush=True)


if __name__ == "__main__":
    main()
