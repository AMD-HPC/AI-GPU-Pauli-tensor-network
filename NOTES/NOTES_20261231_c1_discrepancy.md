# C(1) discrepancy: 1-GPU golden −0.896086 vs exact −0.895581 (31 Dec 2026)

**CORRECTED — see `NOTES_20261231_cf_c1_gauge.md`.**

The boundary explanation below was refuted by CF's experiments (same source (1,1,1)
gives the correct value on a different card; gram64 also gives the correct value
for any source). The true cause is SVD gauge freedom: degenerate Schmidt values
at step 1 let gesvd return any rotation of that pair; the diagonal BP is gauge-
sensitive, so different cards / SVD routines give different C(1). This is not a
code bug but a known limitation of the chi-vector BP approximation.

**Superseded analysis (kept for reference):**

## Exact formula

CF's formula: C(1) = cos(0.9π) · cos¹²(0.1) = **−0.895581** for any interior
site with 6 bonds (all neighbors interior). Independently verified against the
star-graph exact matrices.

## 3-GPU run: correct

`logs/zslab_5x5x15_k3_chi17_c188.log`: center = site 187 (0-based) = **(2,2,7)**
in the 5×5×15 lattice (1-based `--center=188`). At step 1, the lightcone reaches
(2,2,6) and (2,2,8) — both interior. All 6 lightcone neighbors have degree 6.
Result: C(1) = **−0.895583** (2e-6 of exact). ✓

## 1-GPU golden: boundary effect

`logs/golden_1gpu/5x5x9_chi17_nl.log` uses `main_pauli_sweep_cubic5x5x9` without
`--center`. Auto-center code picks the **first** site with maximum degree (site
traversal order). For the 5×5×9 open cubic lattice (x fastest: id = z·25+y·5+x):
the first interior (degree-6) site is **(x=1, y=1, z=1)** = site id 31 (0-based),
printed as `center=31` in the header.

At step 1, the lightcone extends 1 bond in all directions:
- (1,1,0) — z=0, **boundary**, degree 5 (no −z bond). ← the culprit
- (0,1,1), (2,1,1), (1,0,1), (1,2,1), (1,1,2) — all interior, degree 6.

Site (1,1,0) is at the z=0 boundary: its psi tensor has shape [χ,...,D] with
5 bond indices (not 6). `vertex_scalar_diag` for this site differs from an
interior site. BP on the small lightcone sub-lattice is not exact when boundary
sites are included; the Bethe cancellation of loop corrections fails at the
asymmetric boundary vertex.
Result: C(1) = **−0.896086**. Off by 5e-4 (0.06%).

## The 5×5×6 run gives the same wrong C(1)

Golden README: C(1) = −0.896086 for BOTH 5×5×6 (χ=18) and 5×5×9 (χ=17). The
same auto-center logic applies to 5×5×6; the first interior site is again at
z=1 (and that z=1 center again has z=0 in the step-1 lightcone). Identical cause.

## Testable prediction

Run 1-GPU with an interior center far from all boundaries:
center (2,2,4) in 5×5×9 = site 112 (0-based) = `--center=113` (1-based). At step 1,
the lightcone reaches z=3 and z=5 — both interior. Prediction: C(1) = **−0.895581**.

```bash
docker exec 8abc3c8695f5 bash -c "cd /scratch/MPF/CppSim && \
  NV_KEEP=1 ./main_pauli_sweep_cubic5x5x9 17 1 1e-10 --state=NL --center=113 \
  > logs/5x5x9_chi17_center113_1step.log 2>&1"
```

## Impact on the paper

None. The paper uses the 3-GPU 5×5×15 run, which gives the correct C(1) = −0.895583.
The golden set's C(t) table in the README was written before this analysis; it remains
accurate as a record of the auto-centered 1-GPU run, with the caveat added here.

## Code path

Both `autocorrelation_with_bp` (1-GPU) and `partial_log_ct` (zslab) initialize
ct_bp chi-vectors from `extract_diagonal(gate_messages)` and converge with the
same center-aware `bp_update`. The convergence is not the issue (5 iters to
1.19e-7 residual for the 1-GPU). The difference is purely in the boundary site
included in the step-1 lightcone.

---
*Paolo D'Alberto (AMD) · Claude (Anthropic)*
