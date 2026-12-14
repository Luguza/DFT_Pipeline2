# Exchange loop redesign: checks and current rule

Question: how many shells does Tc need, and how does the workflow find that out per
material? Check scripts sit in `/lustre/work/ws/ws1/ka_qa7606-dft_pipeline/claude_scratch/`
on justus2 (not in git). Refits use only stable orderings (`refit.stable_ordering_indices`).

## Current stopping rule (implemented 2026-12-10)

Loop over shell steps (shell counts that add a J the candidate pool resolves). Round k
computes orderings for step k (D-optimal per cost, starting with the model's predicted
lowest uncomputed ordering) and fits k-1 and k on the stable orderings. Decision:

1. A J dropped at k, or fewer than 2 stable orderings per parameter: more orderings.
2. CV R² at k < 0.95, or a J moved from k-1 to k by more than 2 combined standard
   errors (a new J counts as 0 at k-1): next shell.
3. The predicted lowest ordering not computed yet: more orderings.
4. Else converged, keeping the fit at k.

Ends otherwise as model limited (CV R² poor at the last step), shells exhausted,
candidates exhausted or budget reached (max_statics 60); these keep the fit at k, or
at k-1 if k dropped a J. Thresholds 0.95 and 2σ are untuned.

## Shell-loop run (2026-12-11)

Real DFT on the relaxed parents, parent k-mesh (atomate2 `d4bda830`, pymatgen
`bbd97a3c`). All four converged, with no failed static and no dropped J. Same shell
count and mean-field Tc (within 1 %) as the replay on the old statics, with 2 statics
more each. Mn2As and FeSn were not run (too expensive).

| Material | k | Statics | Tc MF | Tc MC | Core-hours |
| --- | --- | --- | --- | --- | --- |
| MnF2 | 3 | 10 | 72 K | 55 K | 32 |
| NiO | 3 | 10 | 368 K | 260 K | 36 |
| Cr2O3 | 5 | 16 | 191 K | 135 K | 52 |
| Fe2O3 | 6 | 16 | 805 K | 640 K | 53 |

The relaxed benchmark used 8, 12, 36 and 36 statics. Cr2O3 and Fe2O3 have CV R² < 0
at k = 2 and 3; the fit becomes good only at k = 4.

## Findings behind the rule (2026-12-07 to 2026-12-10)

- Beyond the needed cutoff, Tc changes < 2 %. Too few shells gives a far too low Tc
  (Fe2O3 55 K, Cr2O3 19 K mean field).
- Monte Carlo Tc moves ≤ 4 % between k-1 and k where mean field is stable (MnF2,
  NiO, Cr2O3, Fe2O3). No clean case shows mean field passing and Monte Carlo failing,
  so the loop has no Monte Carlo check.
- `HeisenbergMapper` silently drops a J whose column is a linear combination of the
  others (UserWarning only). Its energy goes into E0 and shorter J's; the fit still
  looks good, but Monte Carlo uses wrong J's. A dropped J is a label in `model.dists`
  missing from `model.ex_params`. Hence rule 1.
- A shell step that adds no J gives the same Tc by construction; it must not count as
  a stability step. Hence the loop steps only over shells that add a J.
- Mn2As: J1 halves when J5 enters (9.4 → 4.0 meV, J5 = 2.1 ± 0.2 meV). That is
  truncation, not aliasing. Its stable orderings cannot resolve J4, so it has no
  converged answer.
- A J-stability rule alone passes FeSn's poor fit at k = 2 (~760 K vs 373 K exp.);
  it needs the CV R² check.
- With n ≈ p orderings the fit is exact and agreement is fake. About 2 orderings per
  parameter are needed.
- Background: Li, von Malottki, Rignanese, arXiv:2608.25628 (2026): shell sums can be
  exactly linearly dependent for a supercell geometry; a sequential rank test on the
  structure finds them.

## Generating-vector KPOINTS (2026-12-07)

VASP accepts generating-vector KPOINTS (no shift line) with ISMEAR −5 and builds the
folded parent mesh. pymatgen's input set replaced ISMEAR −5 by 0 for this mode
(pymatgen-core #343/#344). On MnF2 the energy per parent cell hardly depends on the
mesh (0.006 meV), so MnF2 cannot show the effect. Non-diagonal supercells not tested.
