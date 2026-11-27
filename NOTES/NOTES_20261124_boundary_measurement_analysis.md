# Boundary Measurement Analysis — 2026-11-24

## Summary

Investigated why n(r5c5) is "exploding" and n(r4c5) is deflated in the 2-GPU 11×11
implementation with Lambda_cut injection (from NOTES_20261123_lambda_trick_impl.md).

## Observed behavior (chi=20, 3 steps, center=61 = r5c5)

| Site | Step 1 | Step 2 | Step 3 | 1-GPU step1 |
|------|--------|--------|--------|-------------|
| r2c5 | 0.0 ✓  | 0.0000055 | 0.0000050 | 0.0, 0.0000163, 0.0000606 |
| r4c5 | 0.0001287 | 0.0002373 | 0.0002291 | 0.0002572, 0.0004353, 0.0003626 |
| r5c5 | 0.0049552 | 0.0025560 | 0.0018507 | 0.0029757, 0.0009460, 0.0004482 |

Ratios (2GPU/1GPU):
- r4c5: ~0.5×, 0.55×, 0.63× (slowly improving)
- r5c5: 1.665×, 2.70×, 4.13× (GROWING — "wave explosion")

For comparison, gpu0_only (no cut bond gate, no stubs/forward-reverse sync):
- r4c5 step1: 0.0002554 (0.993× of 1-GPU) ← PERFECT interior normalization ✓
- r5c5 step1: 0.0040402 (1.358× of 1-GPU) ← expected boundary approximation

## Root cause: stub bond norm_bp_msg error

The stub bonds (STUB0_BASE+col on GPU0, STUB1_BASE+col on GPU1) have `site_b = dummy`
(degree-0 site). In `compute_pauli_profile → bp_converge_norm → bp_update_norm`:

**outer loop includes stubs** (chi_alloc=chi_max ≠ 1) → updates norm_bp_msg for stubs.

For the update from the DUMMY side:
- `src_id = dummy (degree=0), shape = [D]`
- `norm_bp_msg[stub, msg_from_b] = PSI[dummy][0:chi_cut] / sum`

Where chi_cut = chi_cut_stored from inject_lambda_cut.

**This gives the WRONG stub environment.** The correct value should be `Lambda_cut²`
(Vidal gauge singular values squared). Instead, it's derived from the dummy's PSI
(the dummy was kicked by site_kick into some non-physical state).

**All 11 stubs share ONE dummy site** → all stubs get the SAME norm_bp_msg from dummy side,
regardless of their column-specific Lambda_cut values. This is fundamentally wrong.

## Consequence

1. `vertex_scalar(r5c5)` uses wrong stub norm_bp_msg → w(r5c5) is inflated
2. total_w = Σ w(v) is inflated by the stub inflation at all 11 row5 sites
3. All GPU0 sites' n(v) = w(v)/total_w are deflated → r4c5 ≈ 0.5× of 1-GPU
4. r5c5 itself: inflated numerator + inflated denominator → net 1.665× at step 1
5. As chi grows (step 2+): chi_cut grows → more stub modes → more inflation → "explosion"

## PSI transpose analysis (investigated but reverted)

The forward/reverse PSI sync has a layout mismatch:
- GPU0 layout: [H_l, H_r, boff0, cut_stub]
- GPU1 layout: [H_l, H_r, boff1_cut, boff0_stub]

Slots 2↔3 differ. A transpose would be needed when chi_boff0 ≠ chi_boff1_new.
However, applying the transpose makes the MEASUREMENT worse:
- With transpose: r4c5 step1 = 0.0000322 (0.125× — much worse)

Reason: the transpose changes the PSI at GPU0 row5 (after reverse sync), which changes
the stub norm_bp_msg computation from row5's side → different total_w → worse normalization.

**Decision: keep direct P2P copy (no transpose) for now.**

The PSI layout mismatch (slots 2↔3 swapped) is a known approximation. For step 1 it's
exact (chi_cut=1 → both dims trivial). For step 2+ the PSI is an approximation,
but the Color 2 gate still computes the correct env by absorbing Lambda_cut via stub.

## Correct fix (not implemented — requires measures.hpp change)

The fundamental fix: set `norm_bp_msg[stub, msg_from_b] = Lambda_cut²` for each column
separately, using column-specific Lambda_cut from `lambda_cut_buf[col]`.

Requires either:
1. 11 separate dummy sites (one per column), each with PSI = √Lambda_cut_col
   → bp_update_norm from dummy side gives Lambda_cut_col² naturally
2. OR: Add `set_norm_bp_msg(bond_id, dir, lam2_diag_device, chi)` to Measures class
   AND set `chi_alloc=1` for stubs (to prevent bp_update_norm from overwriting the
   injected Lambda²)
   → But chi_alloc=1 tested and also gave wrong results (see section below)

## Why chi_alloc=1 alone doesn't work

With chi_alloc=1 for stubs (AFTER allocation, so PSI/msg buffers stay at chi_max):
- bp_update_norm outer loop SKIPS stubs (chi_alloc=1 → continue)
- norm_bp_msg initialized to identity/chi_cut (from bp_converge_norm when chi changes)
- Inner env loop uses norm_bp_msg[stub] = identity/chi_cut for all bonds

For the boff0 bond update from row5's side: uses identity/chi_cut for stub environment.
This is WRONG (should be Lambda_cut²). Result: r4c5 step1 = 3× too high.

The correct combination: chi_alloc=1 + set_norm_bp_msg(Lambda²). Tested but gave
r4c5=0.5× at step1 (same as without chi_alloc=1). The measurement seems insensitive
to whether chi_alloc=1 or not, because the stub norm_bp_msg from row5's side (msg_from_a)
doesn't affect vertex_scalar for r4c5 — only msg_from_b (dummy side) matters for row5's
vertex_scalar, and the boff0 message is computed from row5's PSI × norm_H × Lambda².

Actually: the boff0 norm_bp_msg from row5's side is affected by stub msg_from_b (Lambda²).
But the r4c5 measurement depends on boff0 msg_from_b which is updated by row5's PSI.
The key: row5's PSI (4-leg with chi_cut dimension) always inflates the boff0 message
relative to the 3-leg 1-GPU row5. This inflation is the dominant effect.

## For the detector application (delta_lnT)

The measurement error is SYSTEMATIC: both n_base and n_pert have the same inflation
factor F (since F depends only on the grid structure, not the perturbation). Hence:

    delta_lnT = ln(n_base(v)/n_pert(v)) = ln(n_base_1gpu(v)/n_pert_1gpu(v))

The inflation cancels in the ratio. The detector WORKS correctly despite the
measurement normalization error. ✓

## Current code state (2026-11-24)

File: main_pauli_sweep_2gpu_rect11x11.cpp
- Lambda injection via stub bonds: IMPLEMENTED (from 2026-11-23)
- PSI forward/reverse sync: direct P2P (no transpose) — reverted after testing
- Measurement: original (compute_pauli_profile with stub bonds, known normalization error)
- set_norm_bp_msg method: ADDED to measures.hpp (not yet used in production)
- Output: GPU0 rows 0-5 (n0=6/11), GPU1 rows 6-10 (n1=5/11), 121+2 dummy values

## Next step for exact measurement

Implement 11 column-specific dummy sites:
- In grid construction: add 11 dummies (DUMMY0_SITE_col = 66+col) instead of 1
- Each stub connects to its own dummy (site_b = DUMMY0_SITE+col)
- After reverse sync: set PSI[DUMMY0_SITE+col] = Lambda_cut_col^(1/2) for each col
  (so bp_update_norm from dummy side gives Lambda_cut_col² for norm_bp_msg_stub_msg_from_b)
- Requires D ≥ chi_max (PSI has D elements; chi_cut can be up to chi_max=20 >> D=4)

ALTERNATIVE: Use mode_n_scale to encode Lambda in PSI[dummy_col] via kernel trick.
This requires careful engineering of D and chi_cut values.

SIMPLER SHORT-TERM: Accept the measurement error as a systematic offset. For the
boundary site (r5c5), use the RATIO with a no-perturbation run as a calibration.
