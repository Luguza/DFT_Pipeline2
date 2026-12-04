# Exchange workflow for high-throughput Tc labels

Design note, 2026-12-02. Status: implemented, benchmark not yet run; open decisions at the end.

## Goal

A Tc for every input structure, without manual steps. The workflow always finishes; it makes
no judgement. An analysis script decides which Tc's become labels.

| Target | Value | Measured on |
| --- | --- | --- |
| Accuracy of labels | median \|Tc − Tc_exp\| / Tc_exp ≤ 25 %, and ≥ 75 % within 50 % | after leave-one-out calibration |
| Labelled share, insulators (oxides, halides, chalcogenides) | ≥ 90 % | — |
| Labelled share, intermetallics and pnictides | ≥ ~50 % | — |
| Labelled share overall | ~75–80 % | follows from the two above |
| Cost per material | bounded; median and maximum fixed after the first chunk | core-hours |

Why these values: with fixed MP U values, the J's scatter by about 30 % (NiO J2: −12.7
against −19.0 meV), and Tc scales roughly with J. Box size, geometry and readout add
5–10 %. After calibration this leaves a scatter of about 0.3 in ln Tc: a median error of
~20–25 % and ~80 % within 50 %. Tighter targets would need hybrid functionals or computed
U values, at about 10× the cost.

Why the labelled share is split: of the 88 in-scope MAGNDATA entries with ≤ 10 atoms, 35
are intermetallics or pnictides, 34 oxides or halides, 19 chalcogenides or nitrides (25 % of
all in-scope entries are intermetallics). Itinerant Fe and Co intermetallics will mostly be
filtered out; Mn pnictides with local moments may work.

The targets need about 50 materials to measure: with ~8 labels, a 75 % share has an
uncertainty of about ±15 %.

Scope for now: 3d magnetic elements, collinear, commensurate ground states. Metals and other
chemistries must not break the workflow.

## What the first benchmark showed

From [results/benchmark_2026-12-02/README.md](../results/benchmark_2026-12-02/README.md):

1. **Monte Carlo works.** With the INS J's, VAMPIRE gives the literature's classical
   Tc (NiO 310 K, MnO 80 K).
2. **DFT+U J's of the clean insulators are within ~35 % of INS.** With (S+1)/S applied
   to the classical Tc, NiO and MnO both land at −22 / −23 % of experiment (n = 2).
3. **The Tc readout is wrong for type-II antiferromagnets** (NiO: 58 K instead of 205 K).
   The specific-heat peak is right.
4. **Most failures were robustness, not physics.** One failed static stopped the whole
   flow (6 flows). The absolute 1 meV/ion stop needed 5 rounds for MnO. Fe₃O₄'s fit gave
   a canted model, and the metals' moments collapsed.

## Workflow: three changes

The flow: ferromagnetic double relaxation (optional) → paramagnetic parent → D-optimal
rounds of statics → Heisenberg fit (5 Å) → VAMPIRE → `ExchangeDocument`.

**No ground-state search** (decided 2026-12-04). The search relaxed every ordering to pick
the lowest one's geometry, but the parent symmetrization then removes that ordering's
distortion, and the loop enumerates its orderings again. Symmetrization keeps the volume
and the free Wyckoff coordinates, so the relaxation itself matters: it gives DFT
geometries for generated (SymmBFN) structures, which have no experimental geometry. It
relaxes ferromagnetic, the only ordering that keeps the parent's space group. The
benchmark relaxes too, so the calibration is fitted on the same kind of geometry.

1. **Failed statics of the exchange loop are skipped.** `OnMissing.NONE` on each
   `exchange round`; `collect_orderings` drops the missing results. The next round's
   D-optimal step picks the next best candidate on its own. If fewer than 2 statics
   succeed, the round raises: no model can be fitted.
   A failed relaxation still stalls the flow: jobflow-remote leaves its children
   WAITING. The analysis counts such a flow as unlabelled ("no exchange document").
   Why skip and not retry: custodian already retries. Its ladder was exhausted after one
   step (we start at ALGO Normal, and ISMEAR −5 blocks ALGO All), and the failed SCFs were
   2–6 orders of magnitude from EDIFF. More retries in the same direction won't converge
   them.
2. **At most `max_rounds` rounds** (start: 3), with stop reason `max_rounds`. This bounds
   the cost per material.
3. **Tc from the specific-heat peak.** Request `output:mean-specific-heat` and add
   `specific_heat` to `VampireOutput` (pymatgen-core); `critical_temperature` reads its
   peak. This replaces the sublattice-drop readout, which is wrong for NiO.

**Setting, no code:** DFT_Pipeline2 passes `max_temperature` = 1500 K instead of the fixed
1000 K to `VampireMaker`, so Fe₂O₃ (955 K) isn't cut off.

## Analysis

One script in DFT_Pipeline2 reads the database. The `ExchangeDocument` already holds the
Heisenberg model with every ordering's structure, moments and energy, the parent structure
and each round's LOO; jobflow-remote holds every job's state and input. Changing a rule or
a threshold needs no new DFT.

**Diagnostics, computed from the database:**

| Diagnostic | From |
| --- | --- |
| Space group of the input and of the relaxed parent | the .mcif's nuclear cell, `parent_structure` |
| Failed statics | job states |
| Moment stability, per sublattice | the orderings' moments in the Heisenberg model |
| Fit quality: LOO / energy range per magnetic ion | the model's energies and LOO |
| Model ground state against the DFT's lowest ordering | VAMPIRE's material magnetisations at the lowest temperature |
| Mean-field Tc | the J's |
| Refits with 1–4 shells | the orderings, as `refit_cutoff.py` did |

**Filter.** A Tc becomes a label only if all of these hold (start values, tuned on the
benchmark):

| Rule | Start value | Would have removed |
| --- | --- | --- |
| Exchange document exists | — | flows stalled in the relaxation |
| Space group unchanged | — | hcp Fe |
| Enough successful statics | ≥ 2 × fitted parameters | — |
| Moments stable | max \|m\| / min \|m\| ≤ 1.15 per sublattice | Ni, FeCo, Fe (1.67–2.42 μB) |
| Fit good | LOO / energy range ≤ 5 % | — (Fe passes at ~3 %, so the moment rule is needed) |
| Model ground state = DFT's lowest ordering | least-ordered VAMPIRE material ≥ 0.9 at the lowest temperature | Fe₃O₄ (canted), partly |
| Transition found | specific-heat peak inside the scan, not at its edge | — |

How the ground-state rule works: VAMPIRE starts from the DFT's lowest ordering, one
material per (sublattice, spin sign). If the model prefers another state, some material
loses its order even at the lowest temperature. Its margin is thin for NiO: the four
type-II Néel vectors are nearly free, so the order is ~0.97 at 5 K and drops below 0.8 by
~40 K. The scan must keep starting at 5 K.

**Calibration.** Fitted on the filtered benchmark materials:

- (a) Tc_label = k · Tc_MC, or
- (b) Tc_label = k · (S+1)/S · Tc_MC, with S = round(|m| in μB) / 2, at least 1/2.

Choose by leave-one-out over the benchmark materials, so the reported error isn't fitted on
itself.

## Candidates for the workflow later

Only if the benchmark shows they're needed:

- **Model size chosen by the data** (nested 1–4 shells, smallest one close to the best LOO).
  The offline refits test it first. In the workflow it would also steer the D-optimal
  selection.
- **Stop criterion relative to the energy range** instead of the absolute 1 meV/ion. NiO
  would have stopped at 0.83 / ~72 ≈ 1.2 %. The cost per round in the chunk shows whether
  it matters.

## Out of scope for now

Constrained moments (they don't fix non-Heisenberg energies, and Ni's moment does shrink when
disordered), DFT+U consistency control across orderings, noncollinear and incommensurate ground
states, quantum Monte Carlo, 4f compounds.

## Benchmark: first chunk

Ten MAGNDATA entries from the kcist table (3d only, collinear, commensurate, T ≥ 30 K,
≤ 10 atoms), with MAGNDATA's experimental structure as input. Their .mcif files are in
`magndata_benchmark/mcif/`; every file there is submitted and analysed.

| Group | Materials (MAGNDATA entry, T_exp in K) |
| --- | --- |
| Rocksalt monoxides | NiO (1.800, 525), CoO (1.69, 290) |
| Rutile fluoride | MnF₂ (0.15, 67) |
| Corundum oxides | Cr₂O₃ (0.59, 343), Fe₂O₃ (0.65, 955) |
| Chalcogenide semiconductor | MnTe (0.800, 323) |
| Mn pnictides, local moments | BaMn₂As₂ (0.18, 625), Mn₂As (1.132, 573) |
| Itinerant Fe and Co metals, expected to be filtered out | FeSn (1.452, 373), Co₃Sn₂S₂ (0.860, 177) |

Six insulators and four metals, close to the scope's mix. MnO is left out: it is already
benchmarked.

Measured per material: all diagnostics above, whether the filter keeps it,
|ln(Tc_label / Tc_exp)|, whether the loop's lowest ordering is MAGNDATA's, rounds,
core-hours.

**Go for the larger set (~50 materials)** if all of these hold:

- The filter keeps at least 5 of the 6 insulators.
- Most kept materials are within 50 % after leave-one-out calibration.
- The filter keeps no metal whose Tc is off by more than 50 %. FeSn and Co₃Sn₂S₂ are
  expected to be removed.
- The cost per material is measured, so its bound can be set.

With 10 materials this is a plausibility check, not a statistic.

## Where the changes go

| Change | Repo / file |
| --- | --- |
| Skip failed statics, `max_rounds` | atomate2 `common/jobs/exchange.py`, `common/flows/exchange.py`, `common/schemas/exchange.py` (stop reason) |
| Ferromagnetic `relax_maker` in place of `ground_state_maker` | atomate2 `common/flows/exchange.py` |
| Specific heat and its peak as Tc | pymatgen-core `io/vampire.py` |
| `max_temperature`, `submit_structure` | DFT_Pipeline2 `exchange.py` |
| MAGNDATA input, submission | DFT_Pipeline2 `magndata_benchmark/magndata_mcif.py`, `submit_benchmark.py` |
| Diagnostics, filter, calibration, parity plot | DFT_Pipeline2 `magndata_benchmark/analyze_benchmark.py` |

## Open decisions

1. **Start values** (rounds 3; filter: fit 5 %, moment ratio 1.15), tuned on the
   benchmark? *Recommended: yes.*
2. **Relax or experimental lattice** for the benchmark? Decided: relax, as production
   will.
3. **Starting moments by valence:** now or after the benchmark? *Recommended: after. MP's
   high-spin defaults suit most 3d oxides, and the Ni failure was a metal.*
4. **Energy-difference Tc as a stand-in label:** decided: not used, too crude. It is not
   computed.
