# DFT_Pipeline2

Master-thesis pipeline: DFT exchange constants (J) and Monte Carlo Curie/Néel
temperatures (Tc) for magnetic materials, as training labels. The workflow itself lives
upstream in atomate2 (`ExchangeMaker`, `VampireMaker`); this repo submits it, benchmarks
it against MAGNDATA and analyses the results.

## Layout

- [exchange.py](../exchange.py): builds and submits one exchange flow per material
  (relax, ordering statics, Heisenberg fit, VAMPIRE scan). Settings live at its top.
- [magndata_benchmark/](../magndata_benchmark/): benchmark on MAGNDATA materials.
  `select_benchmark.py` selects new materials into `mcif/`; `submit_benchmark.py`
  submits the shell-loop flows; `analyze_benchmark.py` reads
  their documents, then filters, calibrates and scores the labels.
- [plots/](../plots/): figures and scenes (benchmark results and error diagnosis, scans,
  per-flow plots, Crystal Toolkit scenes). Nothing in the benchmark imports it.
- [notes/](../notes/): design notes. These are the source of truth for the design;
  read them, don't restate them here.
- `results/` (gitignored): analysis output downloaded from the cluster.

## Where the design stands

Read in this order:

1. [notes/project_status.md](../notes/project_status.md): the big picture, where the
   benchmark stands, avenues closed and open, and what comes next. Keep it current.
   Its check log is [notes/exchange_redesign_checks.md](../notes/exchange_redesign_checks.md);
   its section "Current stopping rule" is the current redesign target of the exchange
   loop (shell loop, dropped-J guard, Monte Carlo confirmation).
2. [notes/exchange_workflow_design.md](../notes/exchange_workflow_design.md): the
   original design (2026-12-02). Its accuracy targets are relative errors; the
   analysis now scores ln(Tc / Tc_exp) by its mean, mean absolute value and standard
   deviation, each reported as a factor exp(·).
3. The other notes are background on single questions (energy units, the mixed-size
   supercell bug, shell checks).

## Dependencies

`pyproject.toml` pins the user's forks by branch: atomate2 `exchange-workflow`,
pymatgen and pymatgen-core `luguza/atomate2-exchange-workflow`. jobflow-remote is the
official PyPI release. Local clones sit next to this repo (`../atomate2`, `../pymatgen`,
`../pymatgen-core`). A change there reaches this repo only after a push and a
`uv lock --upgrade-package <name>`.

Run the atomate2 exchange tests with this repo's venv (the atomate2 venv lacks
`pymatgen.io.vampire`):
`PYTHONPATH=src ../DFT_Pipeline2/.venv/Scripts/python -m pytest tests/common/test_exchange.py -o addopts=""`
from `../atomate2`.

## Running on the cluster (justus2)

All DFT runs and all DB reads happen on justus2. The jobflow-remote project
`dft_pipeline2` is configured only there (`~/.jfremote`); this machine cannot reach the DB.

- Reach it through the ctun tunnel (`cluster-tunnel` skill). Example:
  `ctun -t justus2 run -- bash -lc 'cd /lustre/work/ws/ws1/ka_qa7606-dft_pipeline/DFT_Pipeline2 && source .venv/bin/activate && PYTHONPATH=. python -m magndata_benchmark.analyze_benchmark ...'`
- From Git Bash, set `MSYS_NO_PATHCONV=1` and write remote paths as `~/...`.
- Light DB-read analyses may run on the login node. Anything heavier goes through Slurm.
- Submitting jobs spends compute: confirm with the user first unless they asked for it.
- The runner's jobs get their ctun project from [.jfremote/sbatch](../.jfremote/sbatch),
  linked into `.venv/bin`. Set the link again after rebuilding `.venv` (command in the file).

### Code reaches the cluster only through git

Never copy changed repo code into the cluster checkout with `ctun upload`. Commit
locally (after the user approves the message), push, `git pull` on justus2, then
submit or run. `git status` there should show no tracked edits.

Why: every submitted DFT run must match a citable commit. An upload once left the
relaxed benchmark (2026-12-04) running from an uncommitted file.

Scratch scripts outside the repo may be uploaded; the shared scratch folder is
`/lustre/work/ws/ws1/ka_qa7606-dft_pipeline/claude_scratch/`.

## Upstream PRs and issues

GitHub user Luguza. Check live state with `gh pr view` / `gh issue view`; never comment
on them (draft text for the user instead).

pymatgen (materialsproject/pymatgen):

- #4667: HeisenbergMapper gave wrong J's for mixed-size supercells. Fixed by #4700
  (merged 2026-10-24; breaking: shared parent-cell sublattices).
- #4697, #4698 → #4699 (merged 2026-09-23): MagneticStructureEnumerator duplicate
  pruning, whole-motif-flip strategy.
- #4664: HeisenbergModel `as_dict`/`from_dict` round trip.
- #4804 (merged 2026-11-30): leave-one-out error of the Heisenberg fit.
- #4786 (open): restore VAMPIRE I/O as `pymatgen.io.vampire`. Meanwhile it lives on the
  pymatgen-core fork branch `luguza/atomate2-exchange-workflow`.

atomate2 (materialsproject/atomate2):

- #1528 (open): port of atomate1's ExchangeWF. The rewrite lives on branch
  `exchange-workflow`; the user plans to merge it into #1528 and ping the reviewers
  (JaGeo, esoteric-ephemera, computron, kaueltzen).
- Open review point (computron, 2026-11-11, comment 6805859583): k-point meshes must be
  commensurate with the parent cell across supercells. Not done yet: the statics use
  StaticSetGenerator's per-cell reciprocal density. The plan is the parent mesh as VASP
  generating vectors; VASP accepts them with ISMEAR -5 (checked 2026-12-07), but
  pymatgen's input set replaces ISMEAR -5 by 0 for them (see pymatgen-core below).
  The other point (leave-one-out stopping) is done via #4804.

pymatgen-core (materialsproject/pymatgen-core):

- #343 (open): ISMEAR -5 replaced by 0 for generating-vector KPOINTS (`sets.py`,
  `np.prod(kpoints.kpts) < 4`). shyuep answered with draft PR #344 (same fix as the
  fork branch `luguza/tetrahedron-generating-vectors`), not merged as of 2026-12-08.
  Cherry-picked into the pinned branch `luguza/atomate2-exchange-workflow` (2026-12-08);
  drop it on the next rebase once #344 is merged.

## Temporary: sort the jobs of FeF3 and CoF3 (delete this section once done)

The four flows of FeF3 (0.581) and CoF3 (0.334), submitted 2026-12-31, started before the
flows passed their ctun project and note. Their first jobs are sorted, but later ones
land in the ctun project `dft_pipeline2` (or `.../linear_response_u`) without a note.
Flows submitted later sort themselves.

When all four flows have finished:

1. Read the Slurm job IDs of each flow from the jobflow-remote database: the jobs whose
   `uuid` is in the flow's `jobs`, field `remote.process_id`, without worker `login_justus2`.
2. For each flow, run
   `ctun -t justus2 jobs edit <ids> --project <project> --note "<note>"` with
   - project `dft_pipeline2/magndata_benchmark/linear_response_u/relaxed`, or `.../experimental`
     for the flows named `... experimental structure`;
   - note `FeF3 (0.581), <variant>: linear-response U, Fe 4.38 eV, first material on jobflow-remote 1.0.2`
     or `CoF3 (0.334), <variant>: linear-response U, Co 4.60 eV, to compare with the earlier run with the Materials Project U`,
     where `<variant>` is `relaxed` or `experimental structure`.

   The user approved this project and these notes on 2026-12-31.
3. Check with `ctun -t justus2 projects list`, then delete this section and commit.
