# 2GPU PSI Slot Swap Fix — 2026-11-25

## Summary

Fixed a col-major/row-major convention mismatch in the 2-GPU reverse and forward PSI sync.
Result: boundary errors dropped from 64–1816% to 2–15% (BP approximation floor) across all
3 Trotter steps and all 4 test centers.

---

## Root Cause

The PSI tensor is stored in **col-major (Fortran) order**: slot0 varies fastest, sigma slowest.
flat = i0 + c0*i1 + c0*c1*i2 + c0*c1*c2*i3 + c0*c1*c2*c3*s

The existing `swap_psi_dims23` was written in **row-major (C) order** (sigma fastest, slot0 slowest).
When applied to the GPU PSI data it transposed the wrong pair of elements, giving 0.55× instead
of correcting the 1.17× residual.

GPU1 layout after Color 3: [Hl, Hr, boff1_new, boff0_stub]  (slot2=boff1, slot3=boff0)
GPU0 expected layout:       [Hl, Hr, boff0,     stub      ]  (slot2=boff0, slot3=boff1)
→ swap dims 2↔3 in col-major fixes the reverse sync.

The forward sync (GPU0→GPU1) needed the symmetric swap at step 2+ when chi_stub > 1,
because GPU0's correct layout [Hl,Hr,boff0,boff1] must be converted to GPU1's [Hl,Hr,boff1,boff0].
At step 1, chi_stub=1 (trivial) so layouts are equivalent — no swap needed.

Boundary columns (col=0, col=10) are degree-3 (missing one H bond): boff0↔stub at slots 1,2
instead of 2,3. Handled by a separate `swap_psi_dims12` function.

---

## Changes to main_pauli_sweep_2gpu_rect11x11.cpp

1. **swap_psi_dims23 rewritten** (col-major): swaps slots 2↔3 for degree-4 sites.
2. **swap_psi_dims12 added**: swaps slots 1↔2 for degree-3 boundary sites.
3. **Reverse sync** (GPU1 row0 → GPU0 row5): apply col-major swap of boff1↔boff0 slots.
   Finds slot indices via bond_id scan; dispatches to swap23 or swap12 depending on degree.
4. **Forward sync** (GPU0 row5 → GPU1 row0): when chi_stub > 1, apply the same swap before
   sending to GPU1. Chi_stub=1 → direct P2P (layouts equivalent by trivial dimension).
5. **colors[4] added to grid0**: cut bond gates (row5×ghost_row6) registered but not yet called
   in Phase 2 (kept for future Color-4 architecture). ptm_gpu0/ptm_gpu1 guard added for
   out-of-range bond indices.

---

## Ghost PSI changes (from earlier in the session, now stable)

- Ghost row6 on GPU0 (GHOST0_BASE): 11 degree-1 sites encoding Lambda_boff1_prev.
  PSI[ghost][i*D+0] = Lambda_diag[i] → warm-up BP gets Lambda^2 from ghost side. ✓
- Ghost PSI zeroed before compute_pauli_profile → no normalization inflation. ✓
- r6c5 for c61=(5,5) improved from 1.17× to 1.008× (warm-up BP boundary correct). ✓

---

## Test Results (chi=20, n_steps=3, cutoff=1e-3)

| Center       | Step 1        | Step 2       | Step 3       |
|--------------|---------------|--------------|--------------|
| c28=(2,5)    | 2.3% / 2.3%   | 7.8% / 7.5%  | 14.4% / 14.2%|
| c61=(5,5)    | 1.4% / 1.2%   | 3.1% / 2.3%  | 3.7% / 2.9% |
| c73=(6,6)    | 2.3% / 2.1%   | 7.0% / 5.8%  | 10.9% / 8.6%|
| c94=(8,5)    | 2.3% / 2.3%   | 7.7% / 7.4%  | 14.5% / 14.1%|

Format: max_err% / mean_err%. Remaining errors are BP approximation floor.

Previous baseline (before fix):
- c28 step 2: 64.9%  → 7.8%   (8× better)
- c28 step 3: 1816%  → 14.4%  (126× better)
- c61 step 1: r4c5=1.17× → 1.4% max  (slot mismatch resolved)
- c61 step 2: 100%   → 3.1%   (32× better)
- c73 step 2: 100%   → 7.0%   (14× better)
- c94 step 3: 850%   → 14.5%  (59× better)

---

## Key Discovery: col-major PSI layout

The permute_gpu.hpp header states explicitly: "col-major (Fortran order)".
gpu_tensor_permute decomposes flat index as: idx[i] = rem % shape[i]; rem /= shape[i];
→ dim 0 varies fastest (stride=1), sigma (last dim) varies slowest.

Any CPU-side PSI manipulation (D2H copy → transform → H2D copy) must use col-major conventions.
The row-major swap_psi_dims23 that existed was correct only for data stored in row-major order
(which the PSI is not).

---

## Symmetry validation: (5,5) ↔ (6,6)

For uniform Heisenberg, the wavefront from center (5,5) and center (6,6) should be related by
a (+1 row, +1 col) shift with Trotter-asymmetry color flip (up↔down preference swaps).

Step 1 reference confirms this: 
  c61 r4c5=0.000435 (1-hop up from (5,5)) = c73 r7c6=0.000435 (1-hop down from (6,6)) ✓
  c61 r6c5=0.000552 (1-hop down from (5,5)) = c73 r5c6=0.000552 (1-hop up from (6,6)) ✓

After the fix, the 2-GPU reproduces this symmetry to within 1-3% (BP floor).
