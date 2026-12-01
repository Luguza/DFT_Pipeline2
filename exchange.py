"""Submit one exchange flow per material: ground-state search, J fit and VAMPIRE Tc."""

from __future__ import annotations

from jobflow_remote import submit_flow
from mp_api.client import MPRester

from atomate2.common.flows.exchange import ExchangeMaker
from atomate2.common.flows.magnetism import MagneticOrderingsMaker
from atomate2.vampire.jobs import VampireMaker
from atomate2.vasp.jobs.core import RelaxMaker, StaticMaker
from atomate2.vasp.sets.core import RelaxSetGenerator, StaticSetGenerator

PROJECT = "dft_pipeline2"
WORKER = "exchange_justus2"
MP_IDS = ["mp-91"]

# More and slower SCF steps, so the statics of frustrated orderings converge.
SCF_SETTINGS = {"NELM": 300, "ALGO": "Normal"}
HEISENBERG_SETTINGS = {"cutoff": 5.0}  # Angstrom


def ground_state_maker() -> MagneticOrderingsMaker:
    """Return the maker that relaxes the orderings to find the magnetic ground state."""
    return MagneticOrderingsMaker(
        static_maker=StaticMaker(
            input_set_generator=StaticSetGenerator(
                user_incar_settings={**SCF_SETTINGS, "EDIFF": 1e-6}
            )
        ),
        relax_maker=RelaxMaker(
            input_set_generator=RelaxSetGenerator(user_incar_settings=SCF_SETTINGS)
        ),
    )


def exchange_maker(name: str) -> ExchangeMaker:
    """Return the maker of the exchange flow named `name`."""
    return ExchangeMaker(
        name=name,
        # Tight EDIFF: the J's come from energy differences of a few meV per ion.
        static_maker=StaticMaker(
            input_set_generator=StaticSetGenerator(
                user_incar_settings={**SCF_SETTINGS, "EDIFF": 1e-7}
            )
        ),
        ground_state_maker=ground_state_maker(),
        heisenberg_settings=HEISENBERG_SETTINGS,
        vampire_maker=VampireMaker(),
    )


if __name__ == "__main__":
    for mp_id in MP_IDS:
        with MPRester() as mp_rester:
            structure = mp_rester.get_structure_by_material_id(mp_id)
        # The ground-state search enumerates its own moments.
        if "magmom" in structure.site_properties:
            structure.remove_site_property("magmom")
        flow = exchange_maker(name=mp_id).make(structure)
        submit_flow(flow, worker=WORKER, project=PROJECT)
