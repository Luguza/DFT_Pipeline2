"""Draw the results of one exchange flow: its VAMPIRE scan, its J couplings and its ordering energies.

Usage, from the repo root: python -m plots.visualize_results [-id <db_id>]

``db_id`` is the jobflow-remote db_id of any job in the flow (as shown by ``jf job list``);
without it, the most recently completed exchange flow is used. The figures go to
``results/<db_id>_<formula>/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from jobflow_remote import JobController
from jobflow_remote.jobs.data import FlowInfo
from jobflow_remote.jobs.state import FlowState
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel

from exchange import PROJECT
from magndata_benchmark.analyze_benchmark import EXCHANGE_DOCUMENT_JOB, job_index, load_exchange_document
from plots.plot_scans import material_labels, plot_scan
from plots.plotting import GRIDLINE, INK_MUTED, SERIES_COLORS

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Magnetic ordering type -> colour. Fixed assignment, never cycled, so a given
# type keeps its colour across materials and across runs with different type mixes.
ORDERING_COLORS = {
    "FM": SERIES_COLORS[0],  # blue
    "AFM": SERIES_COLORS[7],  # orange
    "FiM": SERIES_COLORS[1],  # aqua
}


def find_exchange_flow(controller: JobController, db_id: str | None) -> FlowInfo:
    """Return the flow of the job `db_id`, or without one the most recently completed exchange flow."""
    if db_id is not None:
        flows = controller.get_flows_info(db_ids=[db_id], with_jobs_info=True)
    else:
        flows = controller.get_flows_info(
            states=FlowState.COMPLETED, sort=[("updated_on", -1)], with_jobs_info=True
        )
    for flow in flows:
        if job_index(flow, EXCHANGE_DOCUMENT_JOB) is not None:
            return flow
    raise SystemExit("No exchange flow found.")


def plot_exchange_graph(model: HeisenbergModel, outdir: Path) -> None:
    """Draw the interaction graph: magnetic sites joined by J couplings.

    Nodes are the magnetic sites of the ground-state interaction graph
    (``HeisenbergModel.igraph``), coloured by spin direction and labelled with
    element, sublattice index and the site moment in muB.

    Edges carry the graph's own weights, which are what VAMPIRE integrates:
    ``J_ij |m_i m_j|`` in meV for the normalized-spin Hamiltonian, so the same
    fitted coupling gives different numbers on bonds between different moments.
    Each edge is annotated with that meV value and coloured by its coupling
    label, e.g. ``J1(Mn1-Mn1)`` (shell, then sublattice pair); the legend maps the
    colour back to the moment-independent fit parameter in meV/muB^2 and the
    bond distance. Intra-site couplings are self-loops.
    """
    graph = model.igraph.graph
    structure = model.igraph.structure
    magmoms = structure.site_properties["magmom"]
    sublattice_ids = model.sublattice_ids[0]  # node index -> sublattice id

    ex_params = {k: v for k, v in model.ex_params.items() if k != "E0"}
    keys = sorted(ex_params, key=lambda k: (model.dists[k], k))
    key_colors = {
        k: SERIES_COLORS[(i + 1) % len(SERIES_COLORS)] for i, k in enumerate(keys)
    }

    def coupling_key(u: int, v: int, weight: float) -> str:
        """Identify which fitted parameter an edge weight came from.

        ``get_interaction_graph`` folds the site moments into the weight, so
        dividing them back out recovers the meV/muB^2 fit parameter to match
        against - comparing the weight itself never matches anything.
        """
        j = weight / abs(magmoms[u] * magmoms[v])
        key = min(keys, key=lambda k: abs(ex_params[k] - j), default="?")
        return key if key in ex_params and abs(ex_params[key] - j) < 1e-6 else "?"

    # Collapse the many periodic-image edges into one per (site pair, coupling).
    seen: set[tuple[int, int, str]] = set()
    edges: list[tuple[int, int, str, float]] = []
    for u, v, data in graph.edges(data=True):
        key = coupling_key(u, v, data["weight"])
        dedup = (min(u, v), max(u, v), key)
        if dedup in seen:
            continue
        seen.add(dedup)
        edges.append((u, v, key, data["weight"]))

    nodes = list(graph.nodes())
    pos = nx.circular_layout(nodes) if len(nodes) > 1 else {nodes[0]: np.zeros(2)}
    pos = {n: np.asarray(p, dtype=float) for n, p in pos.items()}
    centroid = np.mean(list(pos.values()), axis=0)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    def edge_label(xy: np.ndarray, weight: float, color: str) -> None:
        ax.annotate(f"{weight:+.1f}", xy, color=color, ha="center", va="center",
                    fontsize=7.5, fontweight="bold", zorder=5,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white",
                          "ec": "none", "alpha": 0.85})

    # Edges: every inter-site edge is bowed by the same base ``RAD`` so that
    # edges through the centre of the ring do not overlap their own labels;
    # parallel couplings between one pair fan out around it.
    RAD = 0.16
    inter = [e for e in edges if e[0] != e[1]]
    for node_pair in {(min(u, v), max(u, v)) for u, v, _, _ in inter}:
        group = [e for e in inter if (min(e[0], e[1]), max(e[0], e[1])) == node_pair]
        group.sort(key=lambda e: keys.index(e[2]) if e[2] in keys else 99)
        m = len(group)
        for k, (_u, _v, key, weight) in enumerate(group):
            # Draw low index -> high index so the bow direction is consistent.
            u, v = node_pair
            rad = RAD + 0.35 * (k - (m - 1) / 2)
            color = key_colors.get(key, INK_MUTED)
            ax.add_patch(FancyArrowPatch(
                pos[u], pos[v], connectionstyle=f"arc3,rad={rad}", arrowstyle="-",
                color=color, lw=2.5, shrinkA=30, shrinkB=30, zorder=2,
            ))
            # Midpoint of the arc3 quadratic Bezier: the chord midpoint pushed
            # perpendicular by half the control-point offset matplotlib uses.
            delta = pos[v] - pos[u]
            mid = (pos[u] + pos[v]) / 2 + 0.5 * rad * np.array([delta[1], -delta[0]])
            edge_label(mid, weight, color)

    for k, (u, _v, key, weight) in enumerate(e for e in edges if e[0] == e[1]):
        direction = pos[u] - centroid
        if np.linalg.norm(direction) < 1e-9:
            direction = np.array([np.cos(k), np.sin(k)])
        direction = direction / np.linalg.norm(direction)
        r = 0.22
        loop = pos[u] + direction * r
        color = key_colors.get(key, INK_MUTED)
        ax.add_patch(Circle(loop, r, fill=False, zorder=2, lw=2.5, color=color))
        edge_label(loop + direction * r, weight, color)

    # Nodes: coloured by spin, labelled with element, sublattice index and the
    # site moment whose magnitude scales every edge weight touching the node.
    for n in nodes:
        up = magmoms[n] > 0
        ax.scatter(*pos[n], s=3200, zorder=3,
                   color=SERIES_COLORS[0] if up else SERIES_COLORS[5],
                   edgecolors="white", linewidths=2)
        ax.annotate(rf"$\mathrm{{{structure[n].specie.symbol}}}_{{{sublattice_ids[n]}}}$"
                    "\n"
                    rf"${magmoms[n]:+.2f}\,\mu_B$",
                    pos[n], color="white", ha="center", va="center",
                    fontsize=9, fontweight="bold", zorder=4, linespacing=1.4)

    # Legend: one coloured line per coupling label, giving the
    # moment-independent fit parameter behind the meV numbers on the edges.
    handles = []
    for key in keys:
        label = f"{key} = {ex_params[key]:.3f} meV/$\\mu_B^2$,  $d$ = {model.dists[key]:.2f} $\\AA$"
        handles.append(Line2D([0], [0], color=key_colors[key], lw=2.5, label=label))
    if handles:
        ax.legend(handles=handles, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=9,
                  handlelength=1.6, borderaxespad=0.0,
                  title=r"edge labels: $J_{ij}\,|m_i m_j|$ in meV (VAMPIRE ucf)",
                  title_fontsize=8)

    ax.set_title(f"{model.formula} exchange couplings", pad=2)
    ax.set_aspect("equal")
    ax.margins(0.18)
    ax.axis("off")
    fig.tight_layout()

    out = outdir / "exchange_graph.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_ordering_energies(model: HeisenbergModel, outdir: Path) -> None:
    """Bar plot of the DFT energy of every ordering, coloured by ordering type.

    These are the energies the Heisenberg fit was built on, per magnetic ion and
    measured from the ground state, so the bars share a true zero baseline and
    orderings in supercells of different size compare directly.

    The type (FM / AFM / FiM) is classified by pymatgen's
    ``CollinearMagneticStructureAnalyzer`` from ``magnetic_structures``, which
    holds the magnetic ions only - induced moments on the nonmagnetic sites
    therefore cannot tip the classification. Bars are sorted by energy; the tick
    keeps the original index, which is what the ``ex_mat`` rows refer to.
    """
    energies = model.energies_per_magnetic_ion
    types = [
        CollinearMagneticStructureAnalyzer(structure, make_primitive=False).ordering.value
        for structure in model.magnetic_structures
    ]

    order = sorted(range(len(energies)), key=lambda i: energies[i])
    de = [(energies[i] - energies[order[0]]) * 1000 for i in order]  # meV per ion
    colors = [ORDERING_COLORS.get(types[i], INK_MUTED) for i in order]

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(order))
    ax.bar(x, de, width=0.72, color=colors, zorder=2)

    # Type chip under every bar. The ground state sits at the zero baseline, so
    # its bar has no height to carry a colour; the chip row shows its type (and
    # every other one) independently of bar height.
    ax.scatter(
        x,
        [-0.028] * len(x),
        marker="s",
        s=42,
        color=colors,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
        zorder=3,
    )
    ax.tick_params(axis="x", length=0, pad=14)

    # Value on every cap: identity is never colour-alone, and aqua sits below
    # 3:1 against the page, so the labels double as the required relief.
    for xi, d in zip(x, de, strict=True):
        ax.annotate(
            f"{d:.0f}",
            (xi, d),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK_MUTED,
        )

    present = [t for t in ORDERING_COLORS if t in set(types)]
    handles = [Patch(facecolor=ORDERING_COLORS[t], label=t) for t in present]
    if any(t not in ORDERING_COLORS for t in types):
        handles.append(Patch(facecolor=INK_MUTED, label="other"))

    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in order])
    ax.set_xlabel("Ordering index")
    ax.set_ylabel(r"$E - E_\mathrm{gs}$ (meV / magnetic ion)")
    ax.set_title(f"{model.formula} magnetic ordering energies")
    ax.margins(y=0.12)  # headroom for the cap labels
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRIDLINE, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, frameon=False)
    fig.tight_layout()

    out = outdir / "ordering_energies.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    """Draw the figures of the chosen flow into its folder in results/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-id", "--db_id", help="db_id of any job in the flow (default: latest completed exchange flow)")
    db_id: str | None = parser.parse_args().db_id

    controller = JobController.from_project_name(PROJECT)
    flow = find_exchange_flow(controller, db_id)
    document = load_exchange_document(controller, flow)
    if document is None:
        raise SystemExit(f"{flow.name} has no exchange document yet.")
    model = document.heisenberg_model
    outdir = RESULTS_DIR / f"{min(flow.db_ids)}_{document.formula_pretty}"
    outdir.mkdir(parents=True, exist_ok=True)

    if document.vampire_output is not None:
        plot_scan(
            document.vampire_output,
            material_labels(model),
            document.critical_temperature,
            experimental_tc=None,
            title=flow.name,
            path=outdir / "scan.png",
        )
    plot_exchange_graph(model, outdir)
    plot_ordering_energies(model, outdir)
    print(f"{flow.name}: figures in {outdir}")


if __name__ == "__main__":
    main()
