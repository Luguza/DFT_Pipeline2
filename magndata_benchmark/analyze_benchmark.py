"""Diagnose, filter and calibrate the Tc of every submitted MAGNDATA material.

Reads each flow's ExchangeDocument, with its VAMPIRE scan, and job states from the
database, so changing a rule or a threshold needs no new DFT. Writes one row per
material, and the calibration with the labels' leave-one-out errors.

Usage, from the repo root: python -m magndata_benchmark.analyze_benchmark <output dir> [--runs <run> ...]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from jobflow_remote import JobController
from jobflow_remote.jobs.data import FlowInfo
from jobflow_remote.jobs.state import FlowState, JobState
from monty.json import MontyDecoder
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
from pymatgen.core import Structure
from pymatgen.io.vampire import VampireOutput
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from emmet.core.tasks import OutputDoc

from atomate2.common.schemas.exchange import ExchangeDocument, StopReason
from exchange import PROJECT
from magndata_benchmark.magndata_mcif import (
    FLOW_NAME_PREFIX,
    HUBBARD_RUN,
    LINEAR_RESPONSE_U_RUN,
    NUCLEAR_SYMPREC,
    SHELL_LOOP_RUN,
    label_of_flow,
    mcif_path_of_label,
    nuclear_structure,
    read_magnetic_structure,
    transition_temperature,
)

# Jobs read from each flow.
EXCHANGE_DOCUMENT_JOB = "build exchange doc"
# The double relaxation: the first job's input carries the ferromagnetic start moments,
# the second job's output is the geometry the exchange loop uses.
RELAXATION_START_JOB = "relax 1"
RELAXATION_END_JOB = "relax 2"
# A static of the exchange loop is named e.g. "static 2 of 6 round 1 MnO", before 2026-12-21 "static 2/6 (round 1)".
STATIC_JOB_PREFIX = "static"
ROUND_LABEL = "round "
IN_PROGRESS_STATES = (FlowState.WAITING, FlowState.READY, FlowState.RUNNING)
# Job fields to load beyond jobflow-remote's default, so JobInfo.run_time is set.
RUN_TIME_FIELDS = ["start_time", "end_time"]

SECONDS_PER_HOUR = 3600.0
MEV_PER_EV = 1000.0
# Induced moments on non-magnetic species (e.g. Sn in FeSn) below this are ignored when
# a fitted ordering is compared with MAGNDATA's.
NONMAGNETIC_MOMENT_THRESHOLD = 0.2  # muB
# A static and a fitted ordering are the same calculation if their total energies agree this well.
SAME_ENERGY_TOLERANCE = 1e-6  # eV

# Filter start values, tuned on the benchmark.
MIN_STATICS_PER_PARAMETER = 2
# Below this mean moment of the lowest ordering, the magnetism is itinerant, out of the
# Heisenberg model's scope.
MIN_GROUND_STATE_MOMENT = 1.0  # muB
# Start value, to be set on the relaxed benchmark run.
MIN_CROSS_VALIDATED_R_SQUARED = 0.9
# Smallest material magnetisation at the scan's lowest temperature for the model's
# Monte Carlo ground state to count as the DFT's lowest ordering.
MIN_GROUND_STATE_ORDER = 0.9

# A moment below 1 muB still counts as spin 1/2, the smallest spin.
MIN_TWICE_SPIN = 1

TABLE_FILE = "benchmark_table.csv"
CALIBRATION_FILE = "calibration.csv"


@dataclass(frozen=True)
class ExchangeDiagnostics:
    """The diagnostics of one flow's ExchangeDocument and its VAMPIRE scan."""

    parent_space_group: int
    stop_reason: StopReason
    rounds: int
    stable_statics: int  # those whose moments stay near the lowest ordering's
    shells: int
    fitted_parameters: int  # E0 and the J's
    ground_state_band_gap: float  # eV, of the DFT's lowest ordering
    metallic_orderings: int  # fitted orderings without a band gap
    cross_validated_r_squared: float
    scanned: bool
    model_ground_state_matches_dft: bool
    mean_moment: float  # muB, of the DFT's lowest ordering
    monte_carlo_tc: float | None  # K; None if not scanned or the specific-heat peak was missed
    mean_field_tc: float  # K


@dataclass(frozen=True)
class RelaxationDiagnostics:
    """What the ferromagnetic relaxation shows of a material: insulating or metallic, localized moments or not."""

    ferromagnetic_band_gap: float  # eV
    ferromagnetic_mean_moment: float  # muB, mean |m| over the sites the relaxation started magnetic


@dataclass(frozen=True)
class MaterialDiagnostics:
    """Everything the filter, the calibration and the report read of one material."""

    entry: str  # MAGNDATA label, the .mcif's stem
    formula: str
    experimental_tc: float  # K
    input_space_group: int
    magndata_ordering_energy: float | None  # meV per magnetic ion above the lowest ordering; None if not fitted
    has_hubbard_u: bool | None  # None without a completed static
    failed_statics: int
    core_hours: float
    relaxation: RelaxationDiagnostics | None  # None without a completed relaxation
    exchange: ExchangeDiagnostics | None  # None without a document or a fit on the stable orderings

    def as_flat_dict(self) -> dict[str, object]:
        """Return the fields of this record and of its relaxation and exchange diagnostics in one dict."""
        fields = asdict(self)
        relaxation: dict[str, object] | None = fields.pop("relaxation")
        exchange: dict[str, object] | None = fields.pop("exchange")
        return {**fields, **(relaxation or {}), **(exchange or {})}


@dataclass(frozen=True)
class ErrorStatistics:
    """How far Tc's are off experiment, each as a factor."""

    geometric_mean_ratio: float  # exp of the mean ln(Tc / Tc_exp): above 1 means too high on average
    mean_error_factor: float  # exp of the mean |ln(Tc / Tc_exp)|
    geometric_standard_deviation: float  # exp of the standard deviation of ln(Tc / Tc_exp)


# --- Loading -------------------------------------------------------------------------


def find_flows_of_runs(controller: JobController, runs: list[str]) -> list[FlowInfo]:
    """Return one exchange flow per material, by label: the newest of the last of `runs` that has the material.

    A flow still in progress replaces no flow of an earlier run.
    """
    flow_by_label: dict[str, FlowInfo] = {}
    for run in runs:
        oldest_first = controller.get_flows_info(
            name=f"{FLOW_NAME_PREFIX} * {run} (*", with_jobs_info=RUN_TIME_FIELDS, sort=[("updated_on", 1)]
        )
        for flow in oldest_first:
            label = label_of_flow(flow.name)
            if label not in flow_by_label or flow.state not in IN_PROGRESS_STATES:
                flow_by_label[label] = flow
    return [flow_by_label[label] for label in sorted(flow_by_label)]


def job_index(flow: FlowInfo, name: str) -> int | None:
    """Return the index of the job of `flow` whose name starts with `name`; newer names end in the material."""
    return next((index for index, job_name in enumerate(flow.job_names) if job_name.startswith(name)), None)


def load_exchange_document(controller: JobController, flow: FlowInfo) -> ExchangeDocument | None:
    """Return the ExchangeDocument of `flow`, or None if its job did not complete.

    Unvalidated, so documents of earlier schema versions load too.
    """
    index = job_index(flow, EXCHANGE_DOCUMENT_JOB)
    if index is None or flow.job_states[index] != JobState.COMPLETED:
        return None
    output = controller.get_job_output(db_id=flow.db_ids[index], load=True)
    # Without its class tag, the decoder decodes the fields but does not validate the document.
    fields = {key: value for key, value in output.items() if not key.startswith("@")}
    document = ExchangeDocument.model_construct(**MontyDecoder().process_decoded(fields))
    # The scan is stored without its class tag, so the decoder leaves it a dict.
    if isinstance(document.vampire_output, dict):
        document.vampire_output = VampireOutput.from_dict(document.vampire_output)
    return document


# --- Diagnostics ---------------------------------------------------------------------


def diagnose(controller: JobController, flow: FlowInfo) -> MaterialDiagnostics:
    """Return the diagnostics of the exchange flow `flow` of one MAGNDATA material."""
    mcif_path = mcif_path_of_label(label_of_flow(flow.name))
    magndata = read_magnetic_structure(mcif_path)
    nuclear = nuclear_structure(magndata)
    document = load_exchange_document(controller, flow)
    return MaterialDiagnostics(
        entry=mcif_path.stem,
        formula=nuclear.composition.reduced_formula,
        experimental_tc=transition_temperature(mcif_path),
        input_space_group=SpacegroupAnalyzer(nuclear, symprec=NUCLEAR_SYMPREC).get_space_group_number(),
        magndata_ordering_energy=(
            None if document is None else energy_above_lowest(document.heisenberg_model, magndata)
        ),
        has_hubbard_u=has_hubbard_u(controller, flow),
        failed_statics=count_failed_round_statics(flow),
        core_hours=core_hours(controller, flow),
        relaxation=diagnose_relaxation(controller, flow),
        exchange=(
            None
            if document is None
            else diagnose_exchange(document, fitted_band_gaps(controller, flow, document.heisenberg_model))
        ),
    )


def diagnose_relaxation(controller: JobController, flow: FlowInfo) -> RelaxationDiagnostics | None:
    """Return the band gap and moments of the ferromagnetic relaxation of `flow`, or None if it has none that completed."""
    end_index = job_index(flow, RELAXATION_END_JOB)
    if end_index is None or flow.job_states[end_index] != JobState.COMPLETED:
        return None
    relaxed = OutputDoc.model_validate(controller.get_job_output(db_id=flow.db_ids[end_index], load=True)["output"])
    if relaxed.structure is None or relaxed.bandgap is None:
        raise ValueError(f"The relaxation of {flow.name} has no output structure or band gap.")
    started_magnetic = np.abs(relaxation_start(controller, flow).site_properties["magmom"]) > 0
    relaxed_moments = np.abs(relaxed.structure.site_properties["magmom"])
    return RelaxationDiagnostics(
        ferromagnetic_band_gap=relaxed.bandgap,
        ferromagnetic_mean_moment=float(np.mean(relaxed_moments[started_magnetic])),
    )


def relaxation_start(controller: JobController, flow: FlowInfo) -> Structure:
    """Return the input of the first relaxation of `flow`: its structure with the ferromagnetic start moments."""
    start_index = job_index(flow, RELAXATION_START_JOB)
    job_doc = None if start_index is None else controller.get_job_doc(db_id=flow.db_ids[start_index])
    if job_doc is None:
        raise ValueError(f"The first relaxation of {flow.name} has no job document.")
    started: Structure = MontyDecoder().process_decoded(job_doc.job.function_args[0])
    return started


def fitted_band_gaps(controller: JobController, flow: FlowInfo, model: HeisenbergModel) -> np.ndarray:
    """Return the band gap of each ordering `model` was fitted to, in eV, from its static in `flow`."""
    statics = [
        OutputDoc.model_validate(controller.get_job_output(db_id=db_id, load=True)["output"])
        for db_id, name, state in zip(flow.db_ids, flow.job_names, flow.job_states, strict=True)
        if is_round_static(name) and state == JobState.COMPLETED
    ]
    band_gaps = []
    for energy in model.energies:
        static = next(
            (s for s in statics if s.energy is not None and abs(s.energy - energy) < SAME_ENERGY_TOLERANCE), None
        )
        if static is None or static.bandgap is None:
            raise ValueError(f"No static of {flow.name} gives the band gap of the ordering at {energy} eV.")
        band_gaps.append(static.bandgap)
    return np.array(band_gaps)


def diagnose_exchange(document: ExchangeDocument, band_gaps: np.ndarray) -> ExchangeDiagnostics:
    """Return the diagnostics of the loop in `document`, of its model's scan and of its orderings' `band_gaps`."""
    model = document.heisenberg_model
    scan = document.vampire_output
    return ExchangeDiagnostics(
        parent_space_group=SpacegroupAnalyzer(
            document.parent_structure, symprec=NUCLEAR_SYMPREC
        ).get_space_group_number(),
        stop_reason=document.stop_reason,
        rounds=len(document.rounds),
        stable_statics=len(model.structures),
        shells=document.shells,
        fitted_parameters=len(model.ex_params),
        ground_state_band_gap=float(band_gaps[np.argmin(model.energies_per_magnetic_ion)]),
        metallic_orderings=int(np.sum(band_gaps == 0)),
        cross_validated_r_squared=model.cross_validated_r_squared,
        scanned=scan is not None,
        model_ground_state_matches_dft=scan is not None and model_ground_state_matches_dft(scan),
        mean_moment=mean_moment(model),
        monte_carlo_tc=document.critical_temperature,
        mean_field_tc=model.mean_field_critical_temperature,
    )


def has_hubbard_u(controller: JobController, flow: FlowInfo) -> bool | None:
    """Return whether the statics of `flow` ran with a Hubbard U, or None if none completed."""
    for name, state, db_id in zip(flow.job_names, flow.job_states, flow.db_ids, strict=True):
        if name.startswith(STATIC_JOB_PREFIX) and state == JobState.COMPLETED:
            return controller.get_job_output(db_id=db_id, load=True)["input"]["is_hubbard"]
    return None


def is_round_static(job_name: str) -> bool:
    """Return whether `job_name` names a static of the exchange loop."""
    return job_name.startswith(STATIC_JOB_PREFIX) and ROUND_LABEL in job_name


def count_failed_round_statics(flow: FlowInfo) -> int:
    """Return how many statics of the exchange loop of `flow` failed."""
    return sum(
        is_round_static(name) and state == JobState.FAILED
        for name, state in zip(flow.job_names, flow.job_states, strict=True)
    )


def model_ground_state_matches_dft(scan: VampireOutput) -> bool:
    """Return whether the fitted model's ground state is the DFT's lowest ordering.

    VAMPIRE starts from that ordering, one material per (sublattice, spin sign). If the
    model prefers another state, some material loses its order even at the lowest
    temperature of the scan.
    """
    lowest_temperature = int(np.argmin(scan.temperature))
    least_ordered = min(material[lowest_temperature] for material in scan.material_magnetisation)
    return least_ordered >= MIN_GROUND_STATE_ORDER


def energy_above_lowest(model: HeisenbergModel, magnetic_structure: Structure) -> float | None:
    """Return how far the DFT puts the ordering of `magnetic_structure` above the lowest one of `model`.

    In meV per magnetic ion; None if `model` was not fitted to that ordering.
    """
    matching_energies = [
        energy
        for ordering, energy in zip(model.structures, model.energies_per_magnetic_ion, strict=True)
        if CollinearMagneticStructureAnalyzer(
            ordering, threshold_nonmag=NONMAGNETIC_MOMENT_THRESHOLD
        ).matches_ordering(magnetic_structure)
    ]
    if not matching_energies:
        return None
    return (min(matching_energies) - min(model.energies_per_magnetic_ion)) * MEV_PER_EV


def mean_moment(model: HeisenbergModel) -> float:
    """Return the mean |m| of the magnetic sites of the DFT's lowest ordering, in muB."""
    lowest = int(np.argmin(model.energies_per_magnetic_ion))
    return float(np.mean(np.abs(model.magnetic_structures[lowest].site_properties["magmom"])))


def core_hours(controller: JobController, flow: FlowInfo) -> float:
    """Return the core-hours all finished jobs of `flow` used: run time times the worker's cores."""
    core_seconds = 0.0
    for job in flow.jobs_info or []:
        if job.run_time is None:
            continue
        resources = controller.project.workers[job.worker].resources or {}
        cores = resources.get("nodes", 1) * resources.get("ntasks_per_node", 1)
        core_seconds += job.run_time * cores
    return core_seconds / SECONDS_PER_HOUR


# --- Filter --------------------------------------------------------------------------


def failed_rules(row: MaterialDiagnostics) -> list[str]:
    """Return the name of each filter rule `row` fails; empty means its Tc is a label."""
    exchange = row.exchange
    if exchange is None:
        return ["no exchange fit"]
    rules = {
        "space group changed": row.input_space_group != exchange.parent_space_group,
        "metallic": exchange.ground_state_band_gap == 0,
        # The J's, and so the Tc, include these orderings; without them the model needs a new fit and scan.
        "metallic ordering fitted": exchange.ground_state_band_gap > 0 and exchange.metallic_orderings > 0,
        "moment too small": exchange.mean_moment < MIN_GROUND_STATE_MOMENT,
        "too few statics": exchange.stable_statics < MIN_STATICS_PER_PARAMETER * exchange.fitted_parameters,
        "fit poor": exchange.cross_validated_r_squared < MIN_CROSS_VALIDATED_R_SQUARED,
        "not scanned": not exchange.scanned,
        "model ground state differs": exchange.scanned and not exchange.model_ground_state_matches_dft,
        "no transition": exchange.scanned and exchange.monte_carlo_tc is None,
    }
    return [rule for rule, failed in rules.items() if failed]


# --- Calibration ---------------------------------------------------------------------


def uncalibrated_tc(row: MaterialDiagnostics) -> float:
    """Return the Monte Carlo Tc of the kept `row` times (S+1)/S, in K, before calibration."""
    exchange = row.exchange
    if exchange is None or exchange.monte_carlo_tc is None:
        raise ValueError(f"{row.entry} has no Monte Carlo Tc, so the filter should have removed it.")
    return exchange.monte_carlo_tc * quantum_spin_factor(exchange.mean_moment)


def quantum_spin_factor(moment: float) -> float:
    """Return (S + 1) / S for the spin S = round(|moment| in muB) / 2, at least 1/2."""
    spin = max(round(abs(moment)), MIN_TWICE_SPIN) / 2
    return (spin + 1) / spin


def log_ratios(predicted: np.ndarray, experimental: np.ndarray) -> np.ndarray:
    """Return ln(predicted / experimental): positive where predicted is too high."""
    return np.log(predicted / experimental)


def log_errors(predicted: np.ndarray, experimental: np.ndarray) -> np.ndarray:
    """Return |ln(predicted / experimental)|, so a factor too high and too low weigh the same."""
    return np.abs(log_ratios(predicted, experimental))


def error_statistics(predicted: np.ndarray, experimental: np.ndarray) -> ErrorStatistics:
    """Return how far the Tc's `predicted` are off the Tc's `experimental`."""
    ratios = log_ratios(predicted, experimental)
    return ErrorStatistics(
        geometric_mean_ratio=float(np.exp(np.mean(ratios))),
        mean_error_factor=float(np.exp(np.mean(np.abs(ratios)))),
        geometric_standard_deviation=float(np.exp(np.std(ratios, ddof=1))),  # sample standard deviation: n - 1
    )


def fit_scale(predicted: np.ndarray, experimental: np.ndarray) -> float:
    """Return the k that minimizes the squared error of ln(k * predicted) against ln(experimental)."""
    return float(np.exp(np.mean(np.log(experimental) - np.log(predicted))))


def leave_one_out_calibrated(predicted: np.ndarray, experimental: np.ndarray) -> np.ndarray:
    """Return each predicted Tc scaled by the k fitted on all the other materials."""
    calibrated = np.empty_like(predicted)
    for index in range(len(predicted)):
        others = np.arange(len(predicted)) != index
        calibrated[index] = fit_scale(predicted[others], experimental[others]) * predicted[index]
    return calibrated


def main() -> None:
    """Diagnose every flow, filter and calibrate, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="Folder for the table and the calibration.")
    parser.add_argument(
        "--runs", nargs="+", default=[LINEAR_RESPONSE_U_RUN],
        help=f"Runs to read, e.g. '{SHELL_LOOP_RUN}' '{HUBBARD_RUN}'. A later run replaces an earlier one's material.",
    )
    arguments = parser.parse_args()
    output_directory: Path = arguments.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    controller = JobController.from_project_name(PROJECT)
    rows = [diagnose(controller, flow) for flow in find_flows_of_runs(controller, arguments.runs)]
    kept = [row for row in rows if not failed_rules(row)]

    predicted = np.array([uncalibrated_tc(row) for row in kept])
    experimental = np.array([row.experimental_tc for row in kept])
    labels = leave_one_out_calibrated(predicted, experimental)
    calibration = pd.DataFrame(
        [
            {"tc": stage, "materials": len(kept), **asdict(error_statistics(tc, experimental))}
            for stage, tc in (("uncalibrated", predicted), ("calibrated leave-one-out", labels))
        ]
    )
    calibration.to_csv(output_directory / CALIBRATION_FILE, index=False)

    table = pd.DataFrame([row.as_flat_dict() for row in rows])
    table["failed_rules"] = ["; ".join(failed_rules(row)) for row in rows]
    kept_entries = [row.entry for row in kept]
    table["uncalibrated_tc"] = table["entry"].map(dict(zip(kept_entries, predicted, strict=True)))
    table["tc_label"] = table["entry"].map(dict(zip(kept_entries, labels, strict=True)))
    table["log_error"] = log_errors(table["tc_label"].to_numpy(), table["experimental_tc"].to_numpy())
    table.to_csv(output_directory / TABLE_FILE, index=False)

    print(table.to_string())
    print(f"\nMonte Carlo Tc times (S+1)/S, k = {fit_scale(predicted, experimental):.3f}:")
    print(calibration.to_string(index=False))


if __name__ == "__main__":
    main()
