"""Submit the exchange flow of every .mcif in mcif/.

Usage, from the repo root: python -m magndata_benchmark.submit_benchmark
"""

from __future__ import annotations

from exchange import submit_structure
from magndata_benchmark.magndata_mcif import (
    flow_name,
    mcif_paths,
    nuclear_structure,
    read_magnetic_structure,
)


def main() -> None:
    """Submit one exchange flow per .mcif in mcif/."""
    for path in mcif_paths():
        structure = nuclear_structure(read_magnetic_structure(path))
        submit_structure(structure, name=flow_name(path))
        print(f"submitted {flow_name(path)}", flush=True)


if __name__ == "__main__":
    main()
