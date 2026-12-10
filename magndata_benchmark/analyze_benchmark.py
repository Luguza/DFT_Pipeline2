"""Diagnose, filter and calibrate the Tc of the flow of every .mcif in mcif/.

Reads each flow's ExchangeDocument and job states from the database, refits its model
on the stable orderings with the given number of shells, and reads that
refit's VAMPIRE scan (submitted by submit_refits), so changing a rule or a threshold
needs no new DFT. Writes one row per material, the comparison of
the calibrations, and a parity plot of the labels against experiment.

Usage, from the repo root: python -m magndata_benchmark.analyze_benchmark <output dir> --shells <n>
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jobflow_remote import JobController
from jobflow_remote.jobs.data import FlowInfo
from jobflow_remote.jobs.state import JobState
from monty.json import MontyDecoder
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
from pymatgen.core import Structure
from pymatgen.io.vampire import VampireOutput
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from atomate2.common.schemas.exchange import ExchangeDocument, StopReason, critical_temperature_or_none
from exchange import PROJECT
from magndata_benchmark.magndata_mcif import (
    NUCLEAR_SYMPREC,
    flow_name,
    mcif_paths,
    nuclear_structure,
    read_magnetic_structure,
    refit_flow_name,
    transition_temperature,
)
from magndata_benchmark.refit import Refit, refit_model
from plotting import GRIDLINE, INK_MUTED, SERIES_COLORS

# Jobs read from each flow.
EXCHANGE_DOCUMENT_JOB = "build exchange doc"
VAMPIRE_JOB = "run vampire"
# A static of the exchange loop is named e.g. "static 2/6 (round 1)".
STATIC_JOB_PREFIX = "static"
ROUND_LABEL = "(round "
# Job fields to load beyond jobflow-remote's default, so JobInfo.run_time is set.
RUN_TIME_FIELDS = ["start_time", "end_time"]

BOLTZMANN_MEV_PER_K = 0.08617333262
MEV_PER_EV = 1000.0
SECONDS_PER_HOUR = 3600.0
# Induced moments on non-magnetic species (e.g. Sn in FeSn) below this are ignored when
# the DFT's lowest ordering is compared with MAGNDATA's.
NONMAGNETIC_MOMENT_THRESHOLD = 0.2  # muB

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

# Uncalibrated Tc's that the calibration compares: (a) and (b) of the design.
MONTE_CARLO = "monte_carlo"
MONTE_CARLO_QUANTUM = "monte_carlo_quantum"  # times (S+1)/S
CALIBRATION_CANDIDATES = (MONTE_CARLO, MONTE_CARLO_QUANTUM)
# A moment below 1 muB still counts as spin 1/2, the smallest spin.
MIN_TWICE_SPIN = 1
# A label counts as close if it is within this factor of experiment, above or below.
CLOSE_FACTOR = 1.5

TABLE_FILE = "benchmark_table.csv"
CALIBRATION_FILE = "calibration_comparison.csv"
PARITY_PLOT_FILE = "parity.png"
LABEL_COLOR = SERIES_COLORS[0]  # blue
REMOVED_COLOR = SERIES_COLORS[1]  # aqua


@dataclass(frozen=True)
class ExchangeDiagnostics:
    """The diagnostics of one flow's ExchangeDocument, its refitted model and that model's scan."""

    parent_space_group: int
    stop_reason: StopReason
    rounds: int
    successful_statics: int
    stable_statics: int  # those whose moments stay near the lowest ordering's
    shells: int
    fitted_parameters: int  # E0 and the J's
    cross_validated_r_squared: float
    leave_one_out_by_shells: dict[int, float]  # meV per magnetic ion
    refit_scanned: bool
    model_ground_state_matches_dft: bool
    mean_moment: float  # muB, of the DFT's lowest ordering
    monte_carlo_tc: float | None  # K; None if not scanned or the specific-heat peak was missed
    mean_field_tc: float  # K


@dataclass(frozen=True)
class MaterialDiagnostics:
    """Everything the filter, the calibration and the report read of one material."""

    entry: str  # MAGNDATA label, the .mcif's stem
    formula: str
    experimental_tc: float  # K
    input_space_group: int
    found_magndata_ordering: bool | None  # None without an exchange document
    failed_statics: int
    core_hours: float
    exchange: ExchangeDiagnostics | None  # None without a document or a fit on the stable orderings

    def as_flat_dict(self) -> dict[str, object]:
        """Return the fields of this record and of its exchange diagnostics in one dict."""
        fields = asdict(self)
        exchange: dict[str, object] | None = fields.pop("exchange")
        return {**fields, **(exchange or {})}


# --- Loading -------------------------------------------------------------------------


def find_flow(controller: JobController, mcif_path: Path) -> FlowInfo:
    """Return the newest exchange flow of `mcif_path`, with its jobs' info."""
    flows = controller.get_flows_info(
        name=f"{flow_name(mcif_path)} (*",
        with_jobs_info=RUN_TIME_FIELDS,
        sort=[("updated_on", -1)],
    )
    if not flows:
        raise ValueError(f"No flow named {flow_name(mcif_path)!r}; submit it first.")
    return flows[0]


def load_exchange_document(controller: JobController, flow: FlowInfo) -> ExchangeDocument | None:
    """Return the ExchangeDocument of `flow`, or None if its job did not complete.

    Unvalidated, so documents of earlier schema versions load too.
    """
    index = flow.job_names.index(EXCHANGE_DOCUMENT_JOB)
    if flow.job_states[index] != JobState.COMPLETED:
        return None
    output = controller.get_job_output(db_id=flow.db_ids[index], load=True)
    # Without its class tag, the decoder decodes the fields but does not validate the document.
    fields = {key: value for key, value in output.items() if not key.startswith("@")}
    return ExchangeDocument.model_construct(**MontyDecoder().process_decoded(fields))


def load_refit_scan(controller: JobController, mcif_path: Path, refit: Refit) -> VampireOutput | None:
    """Return the VAMPIRE scan of the refitted model of `mcif_path`, or None if it did not complete.

    Raises if the scanned model is not `refit`'s, i.e. the refit changed since submission.
    """
    flows = controller.get_flows_info(name=refit_flow_name(mcif_path), with_jobs_info=True, sort=[("updated_on", -1)])
    if not flows:
        return None
    flow = flows[0]
    index = flow.job_names.index(VAMPIRE_JOB)
    if flow.job_states[index] != JobState.COMPLETED:
        return None
    job_doc = controller.get_job_doc(db_id=flow.db_ids[index])
    if job_doc is None:
        raise ValueError(f"The VAMPIRE job of {mcif_path.stem} has no job document.")
    scanned: HeisenbergModel = MontyDecoder().process_decoded(job_doc.job.function_args[0])
    if scanned.ex_params != refit.model.ex_params:
        raise ValueError(f"The scan of {mcif_path.stem} is of another model; rerun submit_refits.")
    output = controller.get_job_output(db_id=flow.db_ids[index], load=True)
    return MontyDecoder().process_decoded(output)


# --- Diagnostics ---------------------------------------------------------------------


def diagnose(controller: JobController, mcif_path: Path, shells: int) -> MaterialDiagnostics:
    """Return the diagnostics of the exchange flow of `mcif_path`, refitted with `shells`."""
    flow = find_flow(controller, mcif_path)
    magndata = read_magnetic_structure(mcif_path)
    nuclear = nuclear_structure(magndata)
    document = load_exchange_document(controller, flow)
    refit = None if document is None else refit_model(document.heisenberg_model, document.parent_structure, shells)
    return MaterialDiagnostics(
        entry=mcif_path.stem,
        formula=nuclear.composition.reduced_formula,
        experimental_tc=transition_temperature(mcif_path),
        input_space_group=SpacegroupAnalyzer(nuclear, symprec=NUCLEAR_SYMPREC).get_space_group_number(),
        found_magndata_ordering=(
            None
            if document is None
            else CollinearMagneticStructureAnalyzer(
                lowest_ordering(document.heisenberg_model), threshold_nonmag=NONMAGNETIC_MOMENT_THRESHOLD
            ).matches_ordering(magndata)
        ),
        failed_statics=count_failed_round_statics(flow),
        core_hours=core_hours(controller, flow),
        exchange=(
            None
            if document is None or refit is None
            else diagnose_exchange(document, refit, load_refit_scan(controller, mcif_path, refit))
        ),
    )


def diagnose_exchange(
    document: ExchangeDocument, refit: Refit, scan: VampireOutput | None
) -> ExchangeDiagnostics:
    """Return the diagnostics of the loop in `document`, of its `refit` and of the refit's `scan`."""
    model = refit.model
    return ExchangeDiagnostics(
        parent_space_group=SpacegroupAnalyzer(
            document.parent_structure, symprec=NUCLEAR_SYMPREC
        ).get_space_group_number(),
        stop_reason=document.stop_reason,
        rounds=len(document.rounds),
        successful_statics=len(document.heisenberg_model.structures),
        stable_statics=refit.stable_orderings,
        shells=refit.shells,
        fitted_parameters=len(model.ex_params),
        cross_validated_r_squared=cross_validated_r_squared(model),
        leave_one_out_by_shells=refit.leave_one_out_by_shells,
        refit_scanned=scan is not None,
        model_ground_state_matches_dft=scan is not None and model_ground_state_matches_dft(scan),
        mean_moment=mean_moment(model),
        monte_carlo_tc=None if scan is None else critical_temperature_or_none(scan),
        mean_field_tc=mean_field_tc(model),
    )


def count_failed_round_statics(flow: FlowInfo) -> int:
    """Return how many statics of the exchange loop of `flow` failed."""
    return sum(
        name.startswith(STATIC_JOB_PREFIX) and ROUND_LABEL in name and state == JobState.FAILED
        for name, state in zip(flow.job_names, flow.job_states, strict=True)
    )


def cross_validated_r_squared(model: HeisenbergModel) -> float:
    """Return the share of the orderings' energy variance the fit predicts for orderings it left out.

    That is 1 - PRESS / TSS, and with the leave-one-out error as RMS over the orderings,
    1 - (leave-one-out error / standard deviation of the energies)^2.
    """
    energy_spread = float(np.std(model.energies_per_magnetic_ion)) * MEV_PER_EV
    return 1 - (model.leave_one_out_error / energy_spread) ** 2


def model_ground_state_matches_dft(scan: VampireOutput) -> bool:
    """Return whether the fitted model's ground state is the DFT's lowest ordering.

    VAMPIRE starts from that ordering, one material per (sublattice, spin sign). If the
    model prefers another state, some material loses its order even at the lowest
    temperature of the scan.
    """
    lowest_temperature = int(np.argmin(scan.temperature))
    least_ordered = min(material[lowest_temperature] for material in scan.material_magnetisation)
    return least_ordered >= MIN_GROUND_STATE_ORDER


def lowest_ordering(model: HeisenbergModel) -> Structure:
    """Return the DFT's lowest-energy ordering of `model`, all ions with their output moments."""
    return model.structures[int(np.argmin(model.energies_per_magnetic_ion))]


def mean_moment(model: HeisenbergModel) -> float:
    """Return the mean |m| of the magnetic sites of the DFT's lowest ordering, in muB."""
    lowest = int(np.argmin(model.energies_per_magnetic_ion))
    return float(np.mean(np.abs(model.magnetic_structures[lowest].site_properties["magmom"])))


def mean_field_tc(model: HeisenbergModel) -> float:
    """Return the mean-field Tc of classical unit spins on the model's exchange graph, in K."""
    num_sites = len(model.igraph.structure)
    exchange = np.zeros((num_sites, num_sites))
    for site in range(num_sites):
        for neighbor in model.igraph.get_connected_sites(site):
            exchange[site, neighbor.index] += neighbor.weight
    largest_eigenvalue = float(np.max(np.linalg.eigvalsh((exchange + exchange.T) / 2)))
    return largest_eigenvalue / (3 * BOLTZMANN_MEV_PER_K)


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
        "moment too small": exchange.mean_moment < MIN_GROUND_STATE_MOMENT,
        "too few statics": exchange.stable_statics < MIN_STATICS_PER_PARAMETER * exchange.fitted_parameters,
        "fit poor": exchange.cross_validated_r_squared < MIN_CROSS_VALIDATED_R_SQUARED,
        "not scanned": not exchange.refit_scanned,
        "model ground state differs": exchange.refit_scanned and not exchange.model_ground_state_matches_dft,
        "no transition": exchange.refit_scanned and exchange.monte_carlo_tc is None,
    }
    return [rule for rule, failed in rules.items() if failed]


# --- Calibration ---------------------------------------------------------------------


def uncalibrated_tcs(row: MaterialDiagnostics) -> dict[str, float | None]:
    """Return each candidate Tc of `row` before calibration, keyed by candidate name."""
    exchange = row.exchange
    if exchange is None or exchange.monte_carlo_tc is None:
        return dict.fromkeys(CALIBRATION_CANDIDATES)
    return {
        MONTE_CARLO: exchange.monte_carlo_tc,
        MONTE_CARLO_QUANTUM: exchange.monte_carlo_tc * quantum_spin_factor(exchange.mean_moment),
    }


def quantum_spin_factor(moment: float) -> float:
    """Return (S + 1) / S for the spin S = round(|moment| in muB) / 2, at least 1/2."""
    spin = max(round(abs(moment)), MIN_TWICE_SPIN) / 2
    return (spin + 1) / spin


def compare_calibrations(kept: list[MaterialDiagnostics]) -> pd.DataFrame:
    """Return, per candidate, its scale k and its leave-one-out errors on the kept rows."""
    comparison = []
    for candidate in CALIBRATION_CANDIDATES:
        pairs = [(tc, row.experimental_tc) for row in kept if (tc := uncalibrated_tcs(row)[candidate]) is not None]
        predicted, experimental = np.array(pairs).T
        errors = log_errors(leave_one_out_calibrated(predicted, experimental), experimental)
        comparison.append(
            {
                "candidate": candidate,
                "materials": len(pairs),
                "k": fit_scale(predicted, experimental),
                "median_error_factor": float(np.exp(np.median(errors))),
                "share_close": float(np.mean(errors <= np.log(CLOSE_FACTOR))),
            }
        )
    return pd.DataFrame(comparison)


def log_errors(predicted: np.ndarray, experimental: np.ndarray) -> np.ndarray:
    """Return |ln(predicted / experimental)|, so a factor too high and too low weigh the same."""
    return np.abs(np.log(predicted / experimental))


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


def label_temperatures(kept: list[MaterialDiagnostics], candidate: str) -> dict[str, float]:
    """Return the leave-one-out calibrated `candidate` Tc of each kept entry, in K."""
    pairs = [(row, tc) for row in kept if (tc := uncalibrated_tcs(row)[candidate]) is not None]
    predicted = np.array([tc for _row, tc in pairs])
    experimental = np.array([row.experimental_tc for row, _tc in pairs])
    calibrated = leave_one_out_calibrated(predicted, experimental)
    return {row.entry: float(label) for (row, _tc), label in zip(pairs, calibrated, strict=True)}


# --- Report --------------------------------------------------------------------------


def plot_parity(table: pd.DataFrame, path: Path) -> None:
    """Plot each entry's Tc against experiment on log axes, kept and removed marked, to `path`."""
    labelled = table[table["tc_label"].notna()]
    removed = table[table["tc_label"].isna() & table["monte_carlo_tc"].notna()]
    figure, axes = plt.subplots(figsize=(5.5, 5.5))

    all_values = pd.concat(
        [table["experimental_tc"], labelled["tc_label"], removed["monte_carlo_tc"]]
    )
    limits = np.array([all_values.min() * 0.7, all_values.max() * 1.4])
    axes.fill_between(
        limits,
        limits / CLOSE_FACTOR,
        limits * CLOSE_FACTOR,
        color=GRIDLINE,
        alpha=0.6,
        linewidth=0,
        label=f"within a factor {CLOSE_FACTOR}",
    )
    axes.plot(limits, limits, color=INK_MUTED, linewidth=1)

    series = [
        (labelled, "tc_label", LABEL_COLOR, "o", "label (leave-one-out calibrated)"),
        (removed, "monte_carlo_tc", REMOVED_COLOR, "s", "removed by filter (uncalibrated)"),
    ]
    for rows, column, color, marker, label in series:
        axes.scatter(
            rows["experimental_tc"], rows[column], s=64, color=color, marker=marker,
            edgecolors="white", linewidths=2, label=label, zorder=3,
        )
        for _index, row in rows.iterrows():
            axes.annotate(
                row["formula"], (row["experimental_tc"], row[column]),
                xytext=(5, 4), textcoords="offset points", fontsize=8, color="black",
            )

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(limits)
    axes.set_ylim(limits)
    axes.set_xlabel("experimental Tc (K)")
    axes.set_ylabel("computed Tc (K)")
    axes.grid(color=GRIDLINE, linewidth=0.8)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    axes.legend(frameon=False, fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    """Diagnose every flow, filter and calibrate, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="Folder for the table, the comparison and the plot.")
    parser.add_argument("--shells", type=int, required=True, help="Shells of the refitted models.")
    arguments = parser.parse_args()
    output_directory: Path = arguments.output_directory
    shells: int = arguments.shells
    output_directory.mkdir(parents=True, exist_ok=True)

    controller = JobController.from_project_name(PROJECT)
    rows = [diagnose(controller, path, shells) for path in mcif_paths()]
    kept = [row for row in rows if not failed_rules(row)]

    comparison = compare_calibrations(kept)
    comparison.to_csv(output_directory / CALIBRATION_FILE, index=False)
    best_candidate = str(comparison.loc[comparison["median_error_factor"].idxmin(), "candidate"])
    labels = label_temperatures(kept, best_candidate)

    table = pd.DataFrame([row.as_flat_dict() for row in rows])
    table["failed_rules"] = ["; ".join(failed_rules(row)) for row in rows]
    table["tc_label"] = table["entry"].map(labels)
    table["log_error"] = log_errors(table["tc_label"].to_numpy(), table["experimental_tc"].to_numpy())
    table.to_csv(output_directory / TABLE_FILE, index=False)
    plot_parity(table, output_directory / PARITY_PLOT_FILE)

    print(table.to_string())
    print(f"\nLabels calibrated with {best_candidate}:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
