"""Diagnose, filter and calibrate the Tc of the flow of every .mcif in mcif/.

Reads each flow's ExchangeDocument and job states from the database, so changing a
rule or a threshold needs no new DFT. Writes one row per material, the comparison of
the calibrations, and a parity plot of the labels against experiment.

Usage, from the repo root: python -m magndata_benchmark.analyze_benchmark <output dir>
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from pymatgen.analysis.magnetism.heisenberg import HeisenbergMapper, HeisenbergModel
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from atomate2.common.schemas.exchange import ExchangeDocument, StopReason
from atomate2.common.schemas.magnetism import MagneticOrderingsDocument
from exchange import PROJECT
from magndata_benchmark.magndata_mcif import (
    NUCLEAR_SYMPREC,
    flow_name,
    mcif_paths,
    nuclear_structure,
    read_magnetic_structure,
    transition_temperature,
)

# Jobs read from each flow.
EXCHANGE_DOCUMENT_JOB = "build exchange doc"
GROUND_STATE_JOB = "postprocess orderings"
# A static of the exchange loop is named e.g. "static 2/6 (round 1)".
STATIC_JOB_PREFIX = "static"
ROUND_LABEL = "(round "

BOLTZMANN_MEV_PER_K = 0.08617333262
MEV_PER_EV = 1000.0
SECONDS_PER_HOUR = 3600.0
# Refits with the J's of the 1 to MAX_SHELLS shortest bond lengths.
MAX_SHELLS = 4

# Filter start values, tuned on the benchmark.
MIN_STATICS_PER_PARAMETER = 2
MAX_MOMENT_RATIO = 1.15  # largest over smallest |m| within one sublattice
MAX_RELATIVE_LEAVE_ONE_OUT_ERROR = 0.05  # of the fitted orderings' energy range
# Smallest material magnetisation at the scan's lowest temperature for the model's
# Monte Carlo ground state to count as the DFT's lowest ordering.
MIN_GROUND_STATE_ORDER = 0.9

# Uncalibrated Tc's that the calibration compares: (a) and (b) of the design.
MONTE_CARLO = "monte_carlo"
MONTE_CARLO_QUANTUM = "monte_carlo_quantum"  # times (S+1)/S
CALIBRATION_CANDIDATES = (MONTE_CARLO, MONTE_CARLO_QUANTUM)
# A moment below 1 muB still counts as spin 1/2, the smallest spin.
MIN_TWICE_SPIN = 1
# A label counts as close if it is within this fraction of experiment.
CLOSE_RELATIVE_ERROR = 0.5

TABLE_FILE = "benchmark_table.csv"
CALIBRATION_FILE = "calibration_comparison.csv"
PARITY_PLOT_FILE = "parity.png"
LABEL_COLOR = "#2a78d6"  # blue, first of the repo's series colours
REMOVED_COLOR = "#1baf7a"  # aqua, second
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"


@dataclass(frozen=True)
class ExchangeDiagnostics:
    """The diagnostics read from one flow's ExchangeDocument."""

    parent_space_group: int
    stop_reason: StopReason
    rounds: int
    successful_statics: int
    fitted_parameters: int  # E0 and the J's
    max_moment_ratio: float
    relative_leave_one_out_error: float
    leave_one_out_by_shells: dict[int, float]  # meV per magnetic ion
    model_ground_state_matches_dft: bool
    mean_moment: float  # muB, of the DFT's lowest ordering
    monte_carlo_tc: float | None  # K; None if the specific-heat peak was missed
    mean_field_tc: float  # K


@dataclass(frozen=True)
class MaterialDiagnostics:
    """Everything the filter, the calibration and the report read of one material."""

    entry: str  # MAGNDATA label, the .mcif's stem
    formula: str
    experimental_tc: float  # K
    input_space_group: int
    found_magndata_ordering: bool | None  # None if the ground-state search did not finish
    failed_statics: int
    core_hours: float
    exchange: ExchangeDiagnostics | None  # None if the flow ended without a document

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
        with_jobs_info=True,
        sort=[("updated_on", -1)],
    )
    if not flows:
        raise ValueError(f"No flow named {flow_name(mcif_path)!r}; submit it first.")
    return flows[0]


def load_exchange_document(controller: JobController, flow: FlowInfo) -> ExchangeDocument | None:
    """Return the ExchangeDocument of `flow`, or None if its job did not complete."""
    index = flow.job_names.index(EXCHANGE_DOCUMENT_JOB)
    if flow.job_states[index] != JobState.COMPLETED:
        return None
    output = controller.get_job_output(db_id=flow.db_ids[index], load=True)
    return ExchangeDocument.model_validate(MontyDecoder().process_decoded(output))


def load_ground_state(controller: JobController, flow: FlowInfo) -> Structure | None:
    """Return the ground-state ordering the search of `flow` found, or None if it did not complete."""
    index = flow.job_names.index(GROUND_STATE_JOB)
    if flow.job_states[index] != JobState.COMPLETED:
        return None
    output = controller.get_job_output(db_id=flow.db_ids[index], load=True)
    return MagneticOrderingsDocument.model_validate(MontyDecoder().process_decoded(output)).ground_state_structure


# --- Diagnostics ---------------------------------------------------------------------


def diagnose(controller: JobController, mcif_path: Path) -> MaterialDiagnostics:
    """Return the diagnostics of the exchange flow of `mcif_path`."""
    flow = find_flow(controller, mcif_path)
    magndata = read_magnetic_structure(mcif_path)
    nuclear = nuclear_structure(magndata)
    ground_state = load_ground_state(controller, flow)
    document = load_exchange_document(controller, flow)
    return MaterialDiagnostics(
        entry=mcif_path.stem,
        formula=nuclear.composition.reduced_formula,
        experimental_tc=transition_temperature(mcif_path),
        input_space_group=SpacegroupAnalyzer(nuclear, symprec=NUCLEAR_SYMPREC).get_space_group_number(),
        found_magndata_ordering=(
            None if ground_state is None else CollinearMagneticStructureAnalyzer(ground_state).matches_ordering(magndata)
        ),
        failed_statics=count_failed_round_statics(flow),
        core_hours=core_hours(controller, flow),
        exchange=None if document is None else diagnose_exchange(document),
    )


def diagnose_exchange(document: ExchangeDocument) -> ExchangeDiagnostics:
    """Return the diagnostics of the fit and the Monte Carlo run in `document`."""
    model = document.heisenberg_model
    return ExchangeDiagnostics(
        parent_space_group=SpacegroupAnalyzer(
            document.parent_structure, symprec=NUCLEAR_SYMPREC
        ).get_space_group_number(),
        stop_reason=document.stop_reason,
        rounds=len(document.rounds),
        successful_statics=len(model.structures),
        fitted_parameters=len(model.ex_params),
        max_moment_ratio=max_moment_ratio(model),
        relative_leave_one_out_error=relative_leave_one_out_error(model),
        leave_one_out_by_shells=leave_one_out_by_shells(model, document.parent_structure),
        model_ground_state_matches_dft=model_ground_state_matches_dft(document),
        mean_moment=mean_moment(model),
        monte_carlo_tc=document.critical_temperature,
        mean_field_tc=mean_field_tc(model),
    )


def count_failed_round_statics(flow: FlowInfo) -> int:
    """Return how many statics of the exchange loop of `flow` failed."""
    return sum(
        name.startswith(STATIC_JOB_PREFIX) and ROUND_LABEL in name and state == JobState.FAILED
        for name, state in zip(flow.job_names, flow.job_states, strict=True)
    )


def max_moment_ratio(model: HeisenbergModel) -> float:
    """Return the largest max |m| / min |m| over the sublattices, across all orderings."""
    moments_by_sublattice: defaultdict[int, list[float]] = defaultdict(list)
    for structure, sublattice_ids in zip(model.magnetic_structures, model.sublattice_ids, strict=True):
        for sublattice, magmom in zip(sublattice_ids, structure.site_properties["magmom"], strict=True):
            moments_by_sublattice[sublattice].append(abs(float(magmom)))
    return max(max(moments) / min(moments) for moments in moments_by_sublattice.values())


def relative_leave_one_out_error(model: HeisenbergModel) -> float:
    """Return the fit's leave-one-out error over the energy range of its orderings."""
    energy_range = float(np.ptp(model.energies_per_magnetic_ion)) * MEV_PER_EV
    return model.leave_one_out_error / energy_range


def leave_one_out_by_shells(model: HeisenbergModel, parent: Structure) -> dict[int, float]:
    """Return the leave-one-out error of refits of `model`'s orderings with 1 to MAX_SHELLS shells."""
    return {
        shells: HeisenbergMapper(
            model.structures, model.energies, parent, cutoff=cutoff, symprec=model.symprec
        )
        .get_heisenberg_model()
        .leave_one_out_error
        for shells, cutoff in shell_cutoffs(model).items()
    }


def shell_cutoffs(model: HeisenbergModel) -> dict[int, float]:
    """Return a cutoff that keeps the n shortest bond lengths of `model`, for n = 1 to MAX_SHELLS.

    Only the lengths within the model's own cutoff count, so a model with fewer
    lengths gets fewer entries.
    """
    lengths: list[float] = []
    for length in sorted(model.dists.values()):
        if not lengths or length - lengths[-1] > model.symprec:
            lengths.append(length)
    cutoffs: dict[int, float] = {}
    for shells in range(1, min(MAX_SHELLS, len(lengths)) + 1):
        is_outermost = shells == len(lengths)
        cutoffs[shells] = model.cutoff if is_outermost else (lengths[shells - 1] + lengths[shells]) / 2
    return cutoffs


def model_ground_state_matches_dft(document: ExchangeDocument) -> bool:
    """Return whether the fitted model's ground state is the DFT's lowest ordering.

    VAMPIRE starts from that ordering, one material per (sublattice, spin sign). If the
    model prefers another state, some material loses its order even at the lowest
    temperature of the scan.
    """
    scan = document.vampire_output
    if scan is None:
        return False
    lowest_temperature = int(np.argmin(scan.temperature))
    least_ordered = min(material[lowest_temperature] for material in scan.material_magnetisation)
    return least_ordered >= MIN_GROUND_STATE_ORDER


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
        return ["no exchange document"]
    rules = {
        "space group changed": row.input_space_group != exchange.parent_space_group,
        "too few statics": exchange.successful_statics < MIN_STATICS_PER_PARAMETER * exchange.fitted_parameters,
        "moments unstable": exchange.max_moment_ratio > MAX_MOMENT_RATIO,
        "fit poor": exchange.relative_leave_one_out_error > MAX_RELATIVE_LEAVE_ONE_OUT_ERROR,
        "model ground state differs": not exchange.model_ground_state_matches_dft,
        "no transition": exchange.monte_carlo_tc is None,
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
        relative_errors = np.abs(leave_one_out_calibrated(predicted, experimental) - experimental) / experimental
        comparison.append(
            {
                "candidate": candidate,
                "materials": len(pairs),
                "k": fit_scale(predicted, experimental),
                "median_relative_error": float(np.median(relative_errors)),
                "share_close": float(np.mean(relative_errors <= CLOSE_RELATIVE_ERROR)),
            }
        )
    return pd.DataFrame(comparison)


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
        limits * (1 - CLOSE_RELATIVE_ERROR),
        limits * (1 + CLOSE_RELATIVE_ERROR),
        color=GRIDLINE,
        alpha=0.6,
        linewidth=0,
        label=f"within {CLOSE_RELATIVE_ERROR:.0%}",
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
    output_directory: Path = parser.parse_args().output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    controller = JobController.from_project_name(PROJECT)
    rows = [diagnose(controller, path) for path in mcif_paths()]
    kept = [row for row in rows if not failed_rules(row)]

    comparison = compare_calibrations(kept)
    comparison.to_csv(output_directory / CALIBRATION_FILE, index=False)
    best_candidate = str(comparison.loc[comparison["median_relative_error"].idxmin(), "candidate"])
    labels = label_temperatures(kept, best_candidate)

    table = pd.DataFrame([row.as_flat_dict() for row in rows])
    table["failed_rules"] = ["; ".join(failed_rules(row)) for row in rows]
    table["tc_label"] = table["entry"].map(labels)
    table["log_error"] = np.abs(np.log(table["tc_label"] / table["experimental_tc"]))
    table.to_csv(output_directory / TABLE_FILE, index=False)
    plot_parity(table, output_directory / PARITY_PLOT_FILE)

    print(table.to_string())
    print(f"\nLabels calibrated with {best_candidate}:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
