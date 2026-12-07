# Exchange workflow redesign: checks run on the benchmark

Question: how many shells does Tc need, and how should the workflow find that out
without knowing it a priori? Scripts live in the claude scratch folder on justus2:
`/lustre/work/ws/ws1/ka_qa7606-dft_pipeline/claude_scratch/` (copies of the session
scratchpad; not in git). All refits use the stable orderings of each material's
benchmark flow (`refit.stable_ordering_indices`).

## 2026-12-07 Shell sweep (DB read only, no jobs) — `shells_vs_tc.py`

Refit with 1–6 shells; mean-field Tc (largest eigenvalue of the J matrix / 3 k_B)
against the anchor Tc = 2/3 (E0 − E_lowest) / k_B.

- Cutoff needed for Tc: MnF2 2, NiO 2, Cr2O3 4, Fe2O3 4, Mn2As 1 shell(s).
  Too few shells: Fe2O3 55 K → 802 K, Cr2O3 19 → 187 K (mean field).
- Beyond that cutoff Tc changes < 2 %; mean-field Tc ≈ anchor where the fit is good.
- MnTe, CoO: no cutoff gives a good fit (model-limited). FeSn best at 2 shells.
  Ba(MnAs)2, Co3Sn2S2: too few stable orderings to fit.

## 2026-12-07 Subset replay (DB read only) — `anchor_replay.py`

Refit on round ≤ r and cell ≤ n× subsets to see if the anchor drifts with fewer orderings.

- Anchor drifts up to 30–40 % in the smallest subsets (Mn2As 480 vs 708 K, MnTe 144 vs
  ~196 K, NiO 482 vs 362 K): E0 absorbs unresolved shells, E_lowest misses the ground state.
- With n ≈ p the fit is exact and mean-field Tc = anchor by construction (fake agreement).
- With ~2× orderings per parameter the anchor is within ~5 % of the full set.
- Fe2O3 rounds ≤ 2: mean-field 67 K at 1 and 2 shells (fake plateau); only the anchor
  (753 K) flags it.

Resulting design proposal: loop over shells; converged when Tc_MF(k) ≈ Tc_MF(k+1) ≈
anchor with ~2× redundancy and good CV-R²; compute the model's predicted lowest
candidate if not yet computed (MAPS-style ground-state check).

## 2026-12-07 Monte Carlo check (10 VAMPIRE jobs) — `submit_shell_mc.py`, `read_shell_mc.py`

Why: the convergence criterion above is mean-field only; check that Monte Carlo Tc is
also stable between k and k+1 shells.
Flows `magndata mcshells<k> <entry> relaxed`:
MnF2 (0.15) k=2,3; NiO (1.800) 2,3; Cr2O3 (0.59) 4,5; Fe2O3 (0.65) 4,5; Mn2As (1.132) 1,4.

Result (9 of 10 done; NiO k=3 still running), Tc in K, mean field → Monte Carlo:

| Material | k | MF k / k+1 | MC k / k+1 | MC change |
| --- | --- | --- | --- | --- |
| MnF2 | 2, 3 | 73 / 72 | 55 / 55 | 0 % |
| Cr2O3 | 4, 5 | 187 / 189 | 130 / 135 | 4 % |
| Fe2O3 | 4, 5 | 802 / 796 | 635 / 620 | 2 % |
| Mn2As | 1, 4 | 702 / 708 | 450 / 515 | 14 % |
| NiO | 2, 3 | 368 / 368 | 250 / — | — |

All model ground states match the lowest DFT ordering. Mn2As breaks the mean-field
criterion: MF agrees to 1 %, MC moves 14 %, because adding J5 halves J1 (9.4 → 4.0
meV/muB²) and redistributes the coupling without changing its total.

## 2026-12-07 ISMEAR = −5 with generating-vector KPOINTS — `submit_kpoint_test.py`, `read_kpoint_test.py`

Why: commensurate meshes need VASP's generating-vector KPOINTS mode; untested with the
tetrahedron method. Found while preparing: pymatgen's `Kpoints` writes this mode
without the shift line.

The benchmark's MnF2 parent static has a Gamma 7×5×5 mesh: odd on every axis, so no 2×
supercell fits it (the commensurability problem itself). Test, flow
`magndata kpointtest 0.15 2x1x1`: MnF2's lowest parent-cell ordering ('static 2/8 (round 1)'),
(1) parent cell on Gamma 7×6×5, (2) cell doubled along axis 1 with generating vectors
(1/7, 0, 0), (0, 1/3, 0), (0, 0, 1/5); both ISMEAR −5, benchmark INCAR, EDIFF 1e-7.
Pass: both run and E(2x1x1)/2 = E(parent) to ~0.1 meV. Diagonal cell only: the
non-diagonal case is still to check (VASP's IBZKPT for a √2×√2 cell).

Result (2026-12-07):

- VASP accepts the generating-vector KPOINTS without the shift line and builds the right
  mesh: "generate k-points for: 7 3 5" (= parent 7×6×5 folded), 32 irreducible points.
- But the supercell ran with ISMEAR = 0, SIGMA 0.2, not −5: pymatgen's input set
  (`pymatgen-core io/vasp/sets.py:760`) replaces ISMEAR −5 by 0 when `np.prod(kpoints.kpts) < 4`;
  for generating vectors that product is 0. So ISMEAR −5 with generating vectors is still untested.
- E(2×1×1)/2 − E(parent) = −0.14 meV per 6-atom cell (mixes Gaussian vs tetrahedron, so not
  a clean comparison). Parent 7×5×5 vs 7×6×5: 0.006 meV, so MnF2 hardly depends on the mesh
  and cannot show the commensurability effect itself.
- Rerun with ISMEAR −5 forced (Slurm job 23340975, `claude_scratch/kpointtest_ismear5/`, inputs
  copied, only ISMEAR/SIGMA changed): VASP runs the tetrahedron method with generating vectors
  (TETIRR 303 inequivalent tetrahedra, 7×3×5 mesh, 32 irreducible points), converged, 2 min.
  E(2×1×1)/2 − E(parent) = −0.1406 meV per 6-atom cell, identical to the ISMEAR 0 run
  (gapped insulator). Residual 0.07 meV per Mn: not from the k-mesh, source unknown.

## 2026-12-07 Dropped J's (finding from another session, checked against the shell sweep)

`HeisenbergMapper` drops every J whose spin-sign column is a linear combination of E0
and the shorter J's, with only a UserWarning ("The orderings cannot separate ...").
Its energy is absorbed into E0 and the shorter J's (if S4 = 2·S1 in every ordering, the
fitted J1 is really J1 + 2·J4). The fit still reproduces the computed energies, so
leave-one-out error and CV R² look fine, but Monte Carlo on a large lattice uses wrong
J's. A dropped J shows as a label in `model.dists` missing from `model.ex_params`.

Seen in the shell sweep:

- Mn2As: 1, 2 and 3 shells give the same model (LOO 8.11 meV); the 4-shell fit has
  J1, J2, J3, J5: J4 dropped. The loop's 5 Å fit on all 45 orderings resolved J4; the
  moment-stability filter (23 of 45 stable) removed the orderings that carried it.
  At 6 shells J6 is missing too.
- FeSn: J5 dropped at 5 shells. MnF2: the 6th J dropped. Cr2O3, Fe2O3, NiO: no drops
  up to 6 shells.
- Ba(MnAs)2, Co3Sn2S2: the refit drops every J (too few stable orderings).

Consequence for the Monte Carlo check above: the Mn2As 1 vs 4 shells comparison is
between models with dropped J's, so its 14 % jump is not clean evidence against the
mean-field criterion. Mn2As has no converged answer: its stable orderings cannot
resolve shell 4. It passes today's filter at 1213 K vs 573 K experiment; the alias is a
candidate cause, not proven.

## Current stopping rule (proposal, 2026-12-07)

Loop over shells k = 1, 2, ...; select orderings (D-optimal) that resolve k+1 shells
with ~2 orderings per parameter. Stop as converged only when all hold:

1. No dropped J at k or k+1, on the orderings actually fitted (after the moment
   filter). A step with a dropped J never counts as a stability step.
2. Mean-field Tc(k) ≈ Tc(k+1) ≈ anchor Tc (~5 %), with good CV R² (cheap pre-check).
3. Monte Carlo Tc(k) ≈ Tc(k+1) (~5 %), as confirmation (one VAMPIRE scan ~1 h per k).
4. Ground-state check: the model's predicted lowest candidate has been computed.

When a J is dropped: rank-test the candidate pool (spin-sign columns, structure only,
no DFT). If the pool can separate J_k, run another round (D-optimal picks the new
direction). If it cannot, or the budget is spent: stop, keep the last fully resolved
shell count, flag the result "shell unresolvable". Larger or differently shaped
supercells would fix it, but that is a cost decision, not a loop step.

Other outcomes: model-limited (CV R² poor at every cutoff: MnTe, CoO), budget reached
(resume with continue). Tolerances are untuned choices.

Background: Li, von Malottki, Rignanese, arXiv:2608.25628 (2026): shell sums can be
exactly linearly dependent for a supercell geometry; found from structure alone by a
sequential rank test; only J's from independent shells transfer.
