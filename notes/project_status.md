# Project status: Tc labels from DFT exchange

As of 2026-12-07. Update this note when an avenue closes or a new one opens.

## Big picture

The thesis needs Curie and Néel temperatures (Tc) for many magnetic materials as
training labels. Experimental Tc's are too few, so they come from a workflow. DFT+U
energies of several magnetic orderings are fitted to a Heisenberg model. VAMPIRE
Monte Carlo runs on that model and gives Tc. A calibration factor fitted on
MAGNDATA materials with known Tc corrects it. A filter decides which Tc's become labels.

The workflow lives upstream, so others can cite and reuse it:

- atomate2 `ExchangeMaker` (PR #1528): relaxation, ordering statics, fit, VAMPIRE.
- pymatgen: the Heisenberg fit (`HeisenbergMapper`) and the ordering enumeration.
- pymatgen-core: the VAMPIRE input and output (`pymatgen.io.vampire`).

This repo submits the workflow, benchmarks it on MAGNDATA and analyses the results.
The targets and the original design are in
[exchange_workflow_design.md](exchange_workflow_design.md).

## Where we stand

The workflow runs end to end. It isn't ready for a production run yet: too few
materials get a label, and the label error is still above the target.

Relaxed benchmark (2026-12-04): 10 MAGNDATA materials, ferromagnetic relaxation, 5 Å
fit in the loop. Labels come from the 4-shell refit on stable orderings, calibrated
leave-one-out (k = 0.98):

| Measure | Now | Target |
| --- | --- | --- |
| Labelled share | 4 of 10 (40 %) | ~75–80 % |
| Median error | factor 1.43 | about factor 1.25 |
| Within a factor 1.5 | 2 of 4 | ≥ 75 % |
| Cost per material | ~130 core-hours mean, up to ~400 (FeSn) | bounded |

With the loop's own 5 Å fit, 5 materials pass (k = 0.87, median factor 1.26, 3 of 5
within 1.5). With 4 or 5 labels, neither the error nor k can be pinned down.

The design note gives its accuracy targets as relative errors (median ≤ 25 %, ≥ 75 %
within 50 %). The analysis now measures errors as factors, because −50 % and +100 %
are equally wrong. The target column above is restated as factors.

## Avenues closed, with their results

**Port of atomate1's ExchangeWF (June–October 2026).** The port ran, but the J's were
wrong. Reason: `HeisenbergMapper` mixed extensive and intensive energies when orderings
lived in different-sized supercells. Reported as pymatgen #4667 and fixed by #4700.
The ordering enumerator kept duplicate orderings; fixed by #4699. Both fixes are merged.

**Fixed set of orderings, replaced by a selection loop (November 2026).** atomate1
computed a fixed set of orderings. The rewrite picks orderings round by round by
D-optimal design, weighs each by its compute cost, and stops on the fit's leave-one-out
error (pymatgen #4804). Why: a fixed set either wastes statics or leaves J's
undetermined.

**First benchmark (2026-12-02).** Its results:

- Monte Carlo works: with neutron-scattering J's, VAMPIRE gives the literature's
  classical Tc for NiO and MnO.
- DFT+U J's of the clean insulators are within ~35 % of the neutron values.
- The Tc readout from the sublattice magnetisation was wrong for NiO, so Tc now comes
  from the specific-heat peak.
- Most failures were robustness: one failed static stopped a whole flow. Failed statics
  are now skipped, and the rounds are capped.

**Ground-state search (dropped 2026-12-04).** It relaxed every ordering to pick the
lowest one's geometry. But the parent symmetrization removed that distortion again, and
the loop enumerated the orderings a second time. A ferromagnetic relaxation replaced it:
ferromagnetic is the only ordering that keeps the parent's space group.

**Energy difference as a stand-in Tc.** Rejected as too crude, so it isn't computed.

**Relaxed benchmark (2026-12-04 to 2026-12-07).** 418 jobs and ~1,300 core-hours. It
showed:

- Which materials pass the filter matters more than the cutoff. Where the fit is good,
  the 5 Å fit and the 4-shell refit give nearly the same Tc (Cr2O3 135 vs 130 K, Fe2O3
  620 vs 635 K, NiO 250 vs 255 K).
- The number of shells needed depends on the material: 2 for NiO and MnF2, 4 for Cr2O3
  and Fe2O3. Any fixed rule loses a material. With 4 shells MnF2 has too few statics;
  with 5 Å FeSn passes with a Tc that is 3× too high.
- Statics whose moments drift corrupt the fit. FeSn has 9 stable orderings out of 23,
  and its 5 Å fit on all 23 gives 1159 K against 373 K. The refit therefore uses only
  stable orderings (moments within 15 % of the lowest ordering's).
- The DFT's lowest ordering isn't MAGNDATA's for MnTe, CoO and NiO.
- A static's cost grows as about N^1.5 in its atom count. The D-optimal step now
  weighs supercells by cost^1.5 (atomate2 `9485a87b`; theory gives between N and N²).

## Avenues open now, and why

The checks behind these are logged in
[exchange_redesign_checks.md](exchange_redesign_checks.md).

**Shell count chosen per material.** Why: no fixed cutoff serves all materials. The
shell sweep showed that Tc settles once the shell count is high enough (within 2 %),
and that a mean-field Tc agrees with an energy-based estimate where the fit is good.
Implemented in atomate2 (2026-12-10): loop over shells; converge when the fit at k is
good (CV R² ≥ 0.95), no J moved from k-1 within 2 standard errors, no J is dropped and
the predicted lowest ordering is computed. A replay on the benchmark's statics
converges MnF2, NiO, Cr2O3 and Fe2O3 with the same Tc in 8–14 statics instead of
12–36; see "Current stopping rule" in
[exchange_redesign_checks.md](exchange_redesign_checks.md).

**Commensurate k-point meshes across supercells.** Why: a reviewer of atomate2 #1528
asked for it, because a per-cell k-point density puts k-point error into the
energy differences. Result so far: VASP accepts generating-vector KPOINTS and builds
the right mesh, also with the tetrahedron method. pymatgen's input set silently
replaces ISMEAR −5 with 0 for this mode; a fix with a test is on the pymatgen-core
fork branch `luguza/tetrahedron-generating-vectors`, issue drafted, not yet posted. MnF2 hardly depends on
the mesh, so a metal or a non-diagonal supercell must show the effect.

**Wrong DFT ground states (MnTe, CoO, NiO).** Why first: a wrong ground state gives a
wrong label whatever the fit. Candidate causes: the U values, an ordering the
enumeration misses, or a relaxation into the wrong basin. Not yet investigated.

**A filter without MAGNDATA.** Why: production has no reference ordering. The filter
may only use the workflow's own output: stable statics per parameter, cross-validated
R² ≥ 0.9, a moment of at least 1 µB, and the model's ground state matching the DFT's
lowest ordering. Not yet checked on the benchmark.

## Next

0. Shell-loop benchmark, submitted 2026-12-10 overnight: MnF2, NiO, Cr2O3, Fe2O3,
   Mn2As and FeSn on their relaxed parents, commensurate parent mesh (atomate2
   `d4bda830`, pymatgen `bbd97a3c`). Compare its Tc and statics with the replay in
   [exchange_redesign_checks.md](exchange_redesign_checks.md).
   Then restructure (decided 2026-12-10, no change in results): the exchange matrix
   is the design matrix, so pymatgen should build it in one function, used by the
   fit, its dropped-J step, the predicted energies and atomate2's selection.
   `ParentCell.design_matrix` and the sign matrix in `_exchange_matrix` now
   duplicate it. atomate2 should map each candidate onto the parent once, not on
   every call. Open: candidates have no energy, and the mapping depends on the
   shell count. The details are for whoever does it.
1. Build the open avenues into the loop: stable orderings, shells per material,
   commensurate k-points. Explain the wrong ground states first.
2. Check the MAGNDATA-free filter on the benchmark.
3. Run 30–50 MAGNDATA materials with known Tc. Report the labelled share (insulators
   and intermetallics apart), the median error factor, the share within 1.5, and the
   core-hours per material. The share and the cost decide whether a large dataset fits
   the compute budget: at 40 % yield, 60 % of the compute buys no label.
4. Alongside: merge the upstream pieces. pymatgen needs the cutoff in shells, and
   pymatgen-core the VAMPIRE I/O (issue #4786). atomate2 #1528 needs the rewrite and
   answers to the review points.

## Not checked

The live state of the upstream PRs, the U values used, and whether the enumeration
contains NiO's MAGNDATA ordering.
