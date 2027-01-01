# Project status: Tc labels from DFT exchange

As of 2027-01-01. Update this note when an avenue closes or a new one opens.

## Big picture

The thesis needs Curie and Néel temperatures (Tc) for many magnetic materials as
training labels. Experimental Tc's are too few, so a workflow computes them. DFT+U
energies of several magnetic orderings are fitted to a Heisenberg model. VAMPIRE
Monte Carlo on that model gives Tc. A calibration factor fitted on MAGNDATA materials
with known Tc corrects it. A filter decides which Tc's become labels.

The workflow lives upstream, so others can cite and reuse it: atomate2
`ExchangeMaker` (PR #1528), pymatgen's Heisenberg fit and ordering enumeration, and
pymatgen-core's VAMPIRE I/O. The original design and targets are in
[exchange_workflow_design.md](exchange_workflow_design.md).

## Where we stand

The workflow runs end to end. It is not ready for production: too few materials get a
label, and the error is above target. Last full benchmark (relaxed, 2026-12-04,
10 materials, ~1,300 core-hours):

| Measure | Now | Target |
| --- | --- | --- |
| Labelled share | 4 of 10 (40 %) | ~75–80 % |
| Median error | factor 1.43 | about factor 1.25 |
| Within a factor 1.5 | 2 of 4 | ≥ 75 % |
| Cost per material | ~130 core-hours mean, up to ~400 (FeSn) | bounded |

Errors are measured as factors, because −50 % and +100 % are equally wrong. Since
2026-12-22 the analysis scores r = ln(Tc / Tc_exp) before and after the calibration by
three factors: the geometric mean ratio exp(mean r), the mean error factor exp(mean |r|)
and the geometric standard deviation exp(std r). It no longer uses the median and the
share within a factor 1.5.

The shell loop (2026-12-11) replaced the fixed cutoff. On MnF2, NiO, Cr2O3 and Fe2O3
it converges with the same Tc as the fixed-cutoff refit, in 10–16 statics instead of
12–36 and 32–53 core-hours each. See
[exchange_redesign_checks.md](exchange_redesign_checks.md).

The 40-material run was submitted on 2026-12-17 (commit `b090a53`; atomate2 `16deb2b9`,
pymatgen `a197296f`, pymatgen-core `76b52d2f`). It covers 25 anion compounds and
15 intermetallics, drawn by `select_benchmark.py`. Each material gets the full flow
`magndata <label> shell loop`: double relaxation, shell loop, VAMPIRE scan. The
intermetallics are in, although the loop has not converged on a metal yet: the run
measures what they cost. Expected cost: ~5,000 core-hours at the last benchmark's mean.

Result of the 40-material run (analysed 2026-12-20, `results/benchmark_2026-12-20/`):
31 materials have an experimental Tc. With U (anion compounds) the uncalibrated Monte
Carlo Tc comes out too low (median ratio 0.70, 1.06 with (S+1)/S); without U
(intermetallics) too high (median 1.45). The errors come mainly from the DFT
(moments, ground state, U), not from the fit: CV R² is high for the insulators.

**Hubbard U test run** (`magndata <label> hubbard u`, U from the Materials Project oxide
values for every metal, `submit_hubbard_test.py`): anion compounds that had run without
U. MnS 269 → 66 K (exp. 152), MnPS3 223 → 77 K (exp. 78), MnPSe3 235 → 57 K (exp. 74):
moments ~4.5 µB, gaps open, CV R² ≥ 0.995, ~400 instead of 1,060 core-hours. CoPS3
failed: Co in mixed spin states, fewer than 2 stable orderings, and atomate2 stops with
a `ValueError` instead of a clean stop (bug, not fixed). FeCuS2, Cr2S3, CrN and RbCoBr3
were submitted on 2026-12-21 and are still queued. `analyze_benchmark --runs "shell loop"
"hubbard u"` takes the U run for a material once its flow has finished.

**Where the Tc error comes from** (2026-12-22, `results/j_literature_2026-12-22/`, thesis
section "Exchange constants against neutron data"): 10 benchmark materials have neutron
J's in Alaei et al., Sci. Data 12, 1832 (2025), with the classical Monte Carlo Tc of these
J's. Tc_DFT/Tc_exp splits into (Tc_DFT/Tc_neutron-J) × (Tc_neutron-J/Tc_exp). The Monte
Carlo part is near constant: median 0.70, and 0.99 with (S+1)/S (log spread 0.07). The J
part carries the scatter: median 0.86 with U (log spread 0.23, 0.63–1.26), factor 2–4.5
without U. So the next round should improve the J's (U, weaker shells), not the Monte
Carlo. The neutron-J Tc's come from the dataset's code; our VAMPIRE matches them only on
MnO and NiO so far.

## Lessons from closed avenues

- Mixed-size supercells gave wrong J's in `HeisenbergMapper` (pymatgen #4667, fixed by
  #4700); the enumerator kept duplicates (fixed by #4699).
- A fixed set of orderings wastes statics or leaves J's undetermined. The loop picks
  orderings by D-optimal design, weighted by cost^1.5 (a static costs ~N^1.5 in atoms).
- One failed static used to stop a whole flow. Failed statics are now skipped.
- Tc comes from the specific-heat peak; the sublattice magnetisation misread NiO.
- With neutron J's, VAMPIRE reproduces the classical Tc of NiO and MnO. DFT+U J's of
  clean insulators are within ~35 % of neutron values.
- A ground-state search by relaxing every ordering was undone by symmetrization. A
  ferromagnetic relaxation replaced it (the only ordering that keeps the space group).
- Statics whose moments drift corrupt the fit (FeSn: 9 of 23 stable, 1159 K vs 373 K
  exp.). Fits use only stable orderings (moments within 15 % of the lowest ordering's).
- No fixed cutoff serves all materials (2 shells for NiO, MnF2; 4 for Cr2O3, Fe2O3).
- An energy difference as a stand-in Tc is too crude.
- (S+1)/S is always applied before the calibration (decided 2026-12-22), no longer chosen
  by it: with exact J's it brings classical Monte Carlo to experiment within a log spread
  of 0.07. S = round(|m|)/2 rounds 4.5 µB down (Fe2O3 gets S = 2).
- Metals are out of scope (decided 2026-12-28): labels only for magnetic insulators. Energy
  mapping is accurate only for insulating states with well-defined local moments (Zhang
  2021, Xiang 2013). Mn2As and FeSn did not converge in the loop either. Metals would need
  another method, e.g. Liechtenstein exchange constants.

## Open avenues

**The Hubbard U.** Since 2026-12-28 [exchange.py](../exchange.py) gives V to Cu one U each,
whatever the anion: U − J from linear response (Moore 2024, Table V, oxides), fixed before
any new Tc is seen. The Materials Project values used before were fitted to oxide reaction
energies (Jain 2011), and by default only oxides and fluorides got them. Every result above
used the old values. First results with the new U are in the table below. On the four
materials with both runs (relaxed), the mean error factor is 1.18 with the old U and 1.30
with the new one, mostly from NiO and VClO. The new U stays: choosing it by these Tc's would
tune it on the test set.

**Experimental or relaxed structure** (decided 2027-01-01). The main benchmark computes on the
experimental structure (`magndata <label> linear-response U experimental structure`), which
keeps the error of a relaxed geometry out of the Tc. The relaxed run
(`magndata <label> linear-response U`) stays as a test of the sensitivity to the geometry.
Tc / Tc_exp, with the Monte Carlo Tc times (S+1)/S before the calibration; ΔV is the volume
change of the relaxation with the new U:

| Material | Old U, relaxed | New U, relaxed | New U, experimental | ΔV |
| --- | --- | --- | --- | --- |
| MnF2 | 1.15 | 1.11 | 1.18 | +0.8 % |
| MnO | 0.74 | 0.70 | 0.72 | +0.6 % |
| NiO | 0.99 | 1.27 | 1.14 | −2.7 % |
| VClO | 0.82 | 0.70 | 1.04 | +5.1 % |
| FeF3 | not run | 1.38 | 1.51 | −2.9 % |

Mean error factor with the new U: 1.32 relaxed, 1.24 experimental; without VClO 1.29 for both.
VClO is layered: relaxation stretches c by 2.6 % and halves J2 (−1.35 to −0.68 meV). Why J2
halves is not checked, nor is the Monte Carlo noise of these Tc's.

**Which materials are insulators.** Every material is treated alike. New ones are taken only
if Materials Project lists a band gap (decided 2026-12-30). A listed gap of zero proves
nothing (Cr2O3 and Fe2O3 have one), so real insulators are lost, and the benchmark score
holds for materials with a computed gap, not for all insulators. DFT+U
may open a gap in a real metal; the benchmark must show how often.

**Metallic orderings and wasted statics** (decided 2027-01-01). The analysis gives no label if
the lowest of all computed orderings has no band gap. The loop leaves any other metallic
ordering out of the fit, and queues no more statics once more than a third of them failed or
were left out. Refits of 31 finished flows with a gap: 8 had a metallic higher ordering. Without
it, MnPS3, Cr2S3 and CrN keep enough orderings and their mean-field Tc moves by at most 1.3 %;
the other 5 (CoF3, MnPSe3, RbCoBr3, Ba2Mn3(SbO)2, SrMnBi2) have too few left. The third is a
start value from the same flows. CoF3 stays without a label: Co3+ converges to several
electronic states, or not at all, with the old and the new U. Its two linear-response-U flows
were stopped on 2027-01-01. The DFT settings stay the same for all materials.

**Commensurate k-point meshes.** The loop uses the parent mesh as VASP generating
vectors (atomate2 #1528 review point). Needs pymatgen-core #344 (ISMEAR −5 fix; on the
pinned fork branch until merged). Its effect on the energies is unshown: MnF2 hardly
depends on the mesh, so a metal or a non-diagonal supercell must show it.

**Wrong DFT ground states (MnTe, CoO).** The DFT's lowest ordering is not
MAGNDATA's. A wrong ground state gives a wrong label whatever the fit. Candidate
causes: the U values, an ordering the enumeration misses, or the wrong relaxation
basin. Not investigated.

NiO and MnO are not such cases (checked 2026-12-31). The loop computes MAGNDATA's
ordering, and it lies only 0.04–0.05 meV per magnetic ion above the lowest one, in the
shell-loop and both linear-response-U runs. In both orderings all second neighbours are
antiparallel and J1 cancels, so the J1-J2 model cannot tell them apart. The analysis
now reports this energy (`magndata_ordering_energy`) instead of a yes or no on the
lowest ordering alone.

**Moment stability as a filter (undecided).** Dropping a material when more than 10 %
of its orderings are unstable would hit 2 of 17 materials with a gap but 14 of 24
metals, and cut the labels from 20 to 14 with a worse median error (×1.51 → ×1.76).

**A filter without MAGNDATA.** Production has no reference ordering, so the filter may
use only the workflow's output: stable statics per parameter, CV R² ≥ 0.9, a moment of
at least 1 µB, and the model's ground state matching the DFT's lowest ordering. Not
checked on the benchmark.

## Next

Method (decided 2026-12-30): the benchmark is one set, all 54 MAGNDATA materials that pass
the rules of `select_benchmark.py`, not a random draw. Freeze every rule and threshold
before they run with the linear-response U on the experimental structures. Ten of them were also used in development, and
the thesis says so; the other 44 have never run. Report the Tc before the calibration first.

1. Restructure, with no change in results (decided 2026-12-10): the exchange matrix is
   the design matrix, so pymatgen should build it in one function, used by the fit,
   its dropped-J step, the predicted energies and atomate2's selection.
   `ParentCell.design_matrix`, the sign matrix in `_exchange_matrix` and atomate2's
   `design_matrix` duplicate it now. atomate2 should map each candidate onto the
   parent once. Open: candidates have no energy, and the mapping depends on the shell
   count. Check against the shell-loop run's Tc and statics.
2. Explain the wrong ground states of MnTe and CoO.
3. Check the MAGNDATA-free filter on the benchmark.
4. Run 30–50 MAGNDATA materials with known Tc (running since 2026-12-17, 40 materials). Report the labelled share
   of the insulators, mean error factor and geometric standard deviation of the labels and the
   core-hours per material. Share and cost decide whether a large dataset fits the
   compute budget.
5. Alongside: merge the upstream pieces (atomate2 #1528, pymatgen #4786, the cutoff in
   shells).

   Draft for the text of #1528 (numbers from 2027-01-01; update them after the rerun):

   ```markdown
   **Why the loop checks the leave-one-out R²**

   Each round fits few orderings with almost as many parameters, so the plain R² can be high even if the model predicts nothing. The loop therefore checks how well a fit to all other orderings predicts the one left out. This needs no extra DFT.

   49 finished test fits, with a limit of 0.95:

   - 36 pass both, e.g. NiO: plain R² 0.9998, leave-one-out R² 0.997.
   - 7 fail both, e.g. BaYCo2O5: 0.43 and -2.7.
   - 6 pass only the plain R², e.g. Sr(MnAs)2 (14 orderings, 7 parameters): 0.98 and -29; Mn3GaC (5 orderings, 4 parameters): 0.99 and -4.6.

   So the plain R² would have accepted 6 of the 13 fits that the leave-one-out R² rejects.
   ```

   The 6: La(MnAu2)2, CrN, MnPSe3, Ca(MnGe)2, Mn3GaC and Sr(MnAs)2, all run without U. The 36
   are final fits of a loop that goes on until the leave-one-out R² reaches 0.95, so they
   favour agreement; the fits of earlier rounds are not checked.

## Not checked

The U values used and the four "shell loop cheap mc" VAMPIRE flows (2026-12-11) of unknown origin.
