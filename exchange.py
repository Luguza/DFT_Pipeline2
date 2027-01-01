"""Submit one exchange flow per material: relaxation, J fit and VAMPIRE Tc.

Usage: python exchange.py <mp-id> [<mp-id> ...]
"""

from __future__ import annotations

import argparse
import shlex

from jobflow import Flow
from jobflow_remote import set_run_config, submit_flow
from jobflow_remote.config.base import ExecutionConfig
from mp_api.client import MPRester
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
from pymatgen.core import Structure
from pymatgen.io.vampire import MonteCarloSettings

from atomate2.vampire.jobs import VampireMaker
from atomate2.vasp.flows.core import DoubleRelaxMaker
from atomate2.vasp.flows.exchange import ExchangeMaker
from atomate2.vasp.jobs.core import RelaxMaker, StaticMaker
from atomate2.vasp.sets.core import RelaxSetGenerator, StaticSetGenerator

PROJECT = "dft_pipeline2"
# Workers of the project config. A job whose name contains a key below runs on that
# worker; every other job is a Python step of seconds and runs on the login node, so
# the shell loop's fit after each round does not wait in the Slurm queue.
PYTHON_WORKER = "login_justus2"
WORKER_BY_JOB_NAME = {
    "relax": "vasp_justus2",
    "static": "vasp_justus2",
    "run vampire": "vampire_justus2",
    # Enumerates the orderings: minutes of one core, too much for the login node.
    "prepare": "python_justus2",
}

# More and slower SCF steps, so the statics of frustrated orderings converge.
SCF_SETTINGS: dict[str, object] = {"NELM": 300, "ALGO": "Normal"}
D_ORBITAL = 2  # VASP's LDAUL
# Start value: finished flows that gave a usable fit had at most 20 % unusable statics, rejected ones at least 44 %.
MAX_UNUSABLE_SHARE = 1 / 3
# U - J of every magnetic 3d element, whatever the anion: mean linear-response values of
# Moore et al., Phys. Rev. Materials 8, 014409 (2024), Table V.
HUBBARD_U = {"V": 3.52, "Cr": 2.30, "Mn": 4.05, "Fe": 4.38, "Co": 4.60, "Ni": 5.17, "Cu": 6.41}  # eV
# A third of VAMPIRE's default steps: on MnF2, NiO, Cr2O3 and Fe2O3 the Tc moved at most 3 %.
# The scan ends at 1.25 times the model's mean-field Tc (VampireMaker's default).
VAMPIRE_STEPS = MonteCarloSettings(equilibration_steps=5000, averaging_steps=10000)


def hubbard_settings(u_by_metal: dict[str, float]) -> dict[str, dict[str, float]]:
    """Return the INCAR settings that put `u_by_metal`, in eV, on d electrons, whatever the anion."""
    return {
        "LDAUU": u_by_metal,
        "LDAUL": dict.fromkeys(u_by_metal, D_ORBITAL),
        "LDAUJ": dict.fromkeys(u_by_metal, 0),
    }


def relax_maker(scf_settings: dict[str, object]) -> DoubleRelaxMaker:
    """Return the maker that relaxes the input structure with `scf_settings` before the exchange loop."""
    # Twice, as Materials Project does: generated structures may start far from the minimum.
    return DoubleRelaxMaker.from_relax_maker(
        RelaxMaker(input_set_generator=RelaxSetGenerator(user_incar_settings=scf_settings))
    )


def exchange_maker(name: str, relax: bool, u_by_metal: dict[str, float] = HUBBARD_U) -> ExchangeMaker:
    """Return the maker of the exchange flow named `name`, relaxing first if `relax`, with `u_by_metal` in eV."""
    scf_settings = {**SCF_SETTINGS, **hubbard_settings(u_by_metal)}
    return ExchangeMaker(
        name=name,
        # Tight EDIFF: the J's come from energy differences of a few meV per ion.
        static_maker=StaticMaker(
            input_set_generator=StaticSetGenerator(
                user_incar_settings={**scf_settings, "EDIFF": 1e-7}
            )
        ),
        relax_maker=relax_maker(scf_settings) if relax else None,
        vampire_maker=vampire_maker(),
        # Only insulators are in scope; where the gap closes, the energy is not only exchange.
        drop_metallic_orderings=True,
        max_unusable_share=MAX_UNUSABLE_SHARE,
    )


def vampire_maker() -> VampireMaker:
    """Return the maker of the VAMPIRE temperature scan of a fitted model."""
    return VampireMaker(settings=VAMPIRE_STEPS)


def assign_workers(flow: Flow) -> None:
    """Send each job of `flow`, also those it creates later, to its worker."""
    for job_name, worker in WORKER_BY_JOB_NAME.items():
        set_run_config(flow, name_filter=job_name, worker=worker)


def job_record_config(project: str, note: str) -> ExecutionConfig:
    """Return the configuration that writes `project` and `note` to a submit script, where .jfremote/sbatch reads them."""
    # jobflow-remote writes the values unquoted.
    return ExecutionConfig(export={"CTUN_PROJECT": project, "CTUN_NOTE": shlex.quote(note)})


def submit_structure(
    structure: Structure,
    name: str,
    relax: bool = True,
    u_by_metal: dict[str, float] = HUBBARD_U,
    job_record_project: str = PROJECT,
    job_record_note: str = "",
) -> None:
    """Submit the exchange flow of `structure`.

    ctun records its Slurm jobs in `job_record_project` with `job_record_note`. The other
    arguments are those of `exchange_maker`.
    """
    # The flow sets its own moments: ferromagnetic for the relaxation, enumerated for the loop.
    if "magmom" in structure.site_properties:
        structure.remove_site_property("magmom")
    flow = exchange_maker(name, relax, u_by_metal).make(structure)
    assign_workers(flow)
    # Jobs the flow creates later inherit this configuration.
    record_config = job_record_config(job_record_project, job_record_note)
    submit_flow(flow, worker=PYTHON_WORKER, project=PROJECT, exec_config=record_config)


def submit_vampire(model: HeisenbergModel, name: str) -> None:
    """Submit a flow named `name` that runs only the VAMPIRE scan of `model`."""
    flow = Flow([vampire_maker().make(model)], name=name)
    assign_workers(flow)
    submit_flow(flow, worker=PYTHON_WORKER, project=PROJECT)


def submit(mp_id: str) -> None:
    """Submit the exchange flow of the Materials Project structure `mp_id`."""
    with MPRester() as mp_rester:
        structure = mp_rester.get_structure_by_material_id(mp_id)
    submit_structure(structure, name=mp_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mp_ids", nargs="+", help="Materials Project ids to submit.")
    for mp_id in parser.parse_args().mp_ids:
        submit(mp_id)
