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

Resulting design proposal: loop over shells; converged when Tc_MF(k-1) ≈ Tc_MF(k) ≈
anchor with ~2× redundancy and good CV-R²; compute the model's predicted lowest
candidate if not yet computed (MAPS-style ground-state check).

## 2026-12-07 Monte Carlo check (10 VAMPIRE jobs) — `submit_shell_mc.py`, `read_shell_mc.py`

Why: the convergence criterion above is mean-field only; check that Monte Carlo Tc is
also stable between k-1 and k shells.
Flows `magndata mcshells<k> <entry> relaxed`:
MnF2 (0.15) k=2,3; NiO (1.800) 2,3; Cr2O3 (0.59) 4,5; Fe2O3 (0.65) 4,5; Mn2As (1.132) 1,4.

Result, Tc in K, mean field → Monte Carlo:

| Material | k-1, k | MF k-1 / k | MC k-1 / k | MC change |
| --- | --- | --- | --- | --- |
| MnF2 | 2, 3 | 73 / 72 | 55 / 55 | 0 % |
| Cr2O3 | 4, 5 | 187 / 189 | 130 / 135 | 4 % |
| Fe2O3 | 4, 5 | 802 / 796 | 635 / 620 | 2 % |
| Mn2As | 1, 4 | 702 / 708 | 450 / 515 | 14 % |
| NiO | 2, 3 | 368 / 368 | 250 / 260 | 4 % |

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

## 2026-12-09 Is Mn2As's J1 halving aliasing? (DB read only) — `j_aliasing.py`

Why: in a converged, well-conditioned fit a new small J should not move J1 by half.
Refit on stable orderings, 1–5 shells, J's with standard errors (SE), the largest
correlation between two J estimates, and the condition number of the J columns.

- Mn2As: k = 1, 2, 3 give the same model (3 J's: the nearest bond of each sublattice
  pair already holds them). k = 4 targets 5 J's, fits 4 (J4 dropped): J1 9.36 ± 1.51 →
  4.04 ± 0.91, new J5 = +2.07 ± 0.24, corr(J1, J5) = −0.67, condition number 11 (≤ 4 for
  the others).
- So the halving is truncation, not aliasing: J5 is large and well determined, and the
  3-J model's J1 absorbed it. The shift (5.3) is far beyond the SEs. The 4-shell model
  is still incomplete (J4 dropped).
- MnF2, Cr2O3, Fe2O3, NiO: once the needed shell is in, the J's stay within their SEs as
  shells are added. Their correlations reach |0.74|, so correlation alone does not flag
  aliasing. The SEs drop ~10× when the needed shell enters (Cr2O3 J1 0.41 → 0.04).

Consequences for the stopping rule: a shell step that adds no J (Mn2As k = 1 → 3) gives
the same Tc by construction, so it must not count as a stability step. In the loop,
Mn2As's k-1 → k step with the new J's is blocked by the dropped-J guard, so the case
that motivated the Monte Carlo confirmation is caught without it. No clean k-1 / k pair
so far shows mean field passing and Monte Carlo failing.

## 2026-12-09 J-stability rule vs Tc rule (DB read only) — `j_stability.py`

J rule between shell steps k-1 and k: every shared J agrees within 2 combined SEs, every
new J is within 2 SEs of zero, every SE ≤ 10 % of the largest |J|. Tc rule: mean-field
Tc(k-1) ≈ Tc(k) ≈ anchor (5 %), CV R² ≥ 0.9. Both: no dropped J. First step k that
passes, on the stable orderings, all and cumulative rounds ≤ r.

- MnF2, NiO: both stop at k = 3 (72 K, 368 K).
- Cr2O3, Fe2O3: J rule one step later (k = 6 vs 5) on most subsets, because the new J
  is 2.1–2.6 σ; Tc differs < 1 %. Early subsets: SE 50–370 % blocks k ≤ 3 for both.
- MnTe, CoO: neither stops (SE 40–175 %, CV R² ≤ 0.1): model-limited either way.
- Mn2As: dropped J at every step; neither stops.
- FeSn: J rule stops at k = 2 (742–781 K, exp 373 K); Tc rule never stops (CV R²
  0.89, or MF 690/781). The J rule alone passes a poor fit; it needs the CV R² check.
- Ba(MnAs)2, Co3(SnS)2: too few stable orderings for either.
- A passed step can be followed by a significant J (NiO k = 4: 17 σ; MnF2 3.2 σ),
  with Tc unchanged.

## 2026-12-10 Replay of the implemented loop (no DFT) — `dump_statics.py`, `replay_loop.py`

The atomate2 shell loop (rule below) run with the benchmark's computed statics as the
candidate pool: each "static" returns the benchmark energy and output moments.

| Material | Stops | k | Statics (benchmark) | Tc_MF |
| --- | --- | --- | --- | --- |
| MnF2 | converged | 3 | 8 (8) | 72 K |
| NiO | converged | 3 | 8 (12) | 369 K |
| Cr2O3 | converged | 5 | 12 (36) | 192 K |
| Fe2O3 | converged | 6 | 14 (36) | 809 K |
| Mn2As | candidates exhausted, keeps k = 1 | 1 | 51 (51) | 702 K |
| FeSn | candidates exhausted at k = 4 | 4 | 23 (23) | 682 K |

- Mn2As: shell steps 1, 4, 5, 6. At k = 4 J4 stays dropped: most new statics are
  unstable, so the rounds add 1–2 orderings each (27 rounds). The real pool (306) would
  end at max_statics.
- FeSn: half its statics unstable; CV R² never passes 0.95 for long. Ends on the pool
  in the replay, on max_statics in a real run.
- Parent meshes: MnF2 6×6×8 (density mesh 5×5×7), NiO 12×12×12 (9×9×9), Cr2O3 and
  Fe2O3 6×6×6 (5×5×5); 1 of 51 Mn2As and 5 of 23 FeSn orderings do not fit theirs.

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

Background: Li, von Malottki, Rignanese, arXiv:2608.25628 (2026): shell sums can be
exactly linearly dependent for a supercell geometry; found from structure alone by a
sequential rank test; only J's from independent shells transfer.
