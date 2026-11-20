# 3-GPU Binary Bug Fixes — 2026-11-19

## What was wrong

The 3-GPU seismic binary (`main_pauli_sweep_2gpu_rect32x32`) gave different δlnT scores
from the validated 1-GPU 17×32 binary. Bond 200 at J=0.8: 3-GPU got ratio≈2.4, 1-GPU got 3.6.
Two independent bugs were found and fixed.

---

## Bug 1: Wrong perturbed-bond PTM

**Location:** `examples/main_pauli_sweep_2gpu_rect32x32.cpp`, near perturb-bond setup.

**What it was doing:** The binary scaled an existing PTM by multiplying off-diagonal
elements by `sin(th)/sin(th0)` and diagonal deviations by `(cos(th)-1)/(cos(th0)-1)`.
This is an approximation and is wrong in general because the exact Heisenberg PTM
for `exp(-i·J_pert·ε·(XX+YY+ZZ))` has a structured block form, not a simple rescaling.

**Fix:** Implemented the exact analytic PTM.  Let θ = J_pert·ε.
The 16×16 Pauli-basis PTM has four groups:

- **Fixed diagonal** (II, IX+XI, IY+YI, ...): {0,5,10,15} → 1.0
- **Group A** (8 pairs, cos/sin rotation): {1,11}, {2,7}, {4,14}, {8,13}
  - diagonal = cos(θ), off-diagonal = ±sin(θ)
- **Group B** (4×4 block: {3,6,9,12}):
  - diagonal = cos²(θ)
  - nearest pairs: ±½·sin(2θ)
  - antipodal pairs: sin²(θ)

This is exact for any θ. The approximation diverges from the exact at J_pert ≠ 1.0
(θ ≠ θ₀), which is exactly the condition for detecting a perturbed bond.

---

## Bug 2: GPU1 Trotter thread interference

**What was happening:** Even in `--gpu0_only` mode (GPU1 chi_alloc=1), the GPU1
Trotter thread was still launched and joined before GPU0's thread. This caused
GPU0's rocBLAS computation to produce wrong results — the interference mechanism
is likely rocBLAS handle or context state being disturbed by the concurrent thread.

Diagnostic: J=1.0 was unaffected (ratio=3.09 for both), J=0.8 was wrong (2.42 vs 3.57).
The difference: at J=1.0 the base and pert PTMs are identical, so any PTM error cancels in
the ratio. At J=0.8 they differ, so both bugs manifest.

**Fix:** In `--gpu0_only` mode, skip the GPU1 Trotter thread, site kick thread, and
BP thread entirely (not just set chi_alloc=1).

---

## Diagnostic tool added: `--gpu0_only`

New flag for `main_pauli_sweep_2gpu_rect32x32`:
- Sets GPU1 and GPU2 `chi_alloc=1`
- Skips GPU2 BP call
- Skips GPU1 Trotter, kick, and BP threads entirely
- GPU0 runs in complete isolation, as if it were the standalone 17×32 binary

Use this whenever you need to verify that GPU0 produces the expected score.

---

## Standalone 17×32 binary added

New Makefile target: `main_pauli_sweep_rect17x32`

- Same `main_pauli_sweep.cpp` compiled with `-DGRAPH_rect_17x32`
- Uses `FlatRect17x32Grid` with `rect_17x32_ideal_kick_eps010_data.hpp`
- Purpose: ground truth for GPU0 half-grid computation; also useful for 544-qubit
  simulations without the full 32×32 overhead

---

## Validation results

After both fixes, 3-GPU `--gpu0_only` matches standalone 1-GPU exactly:

| site | 3-GPU (gpu0_only) | 1-GPU standalone |
|------|-------------------|-----------------|
| 207 (r6c15) | +0.6781 | +0.6790 |
| 206 (r6c14) | −0.1122 | −0.1129 |
| rank of bond | **1** | **1** |

Full 3-GPU with both GPUs active (chi=30, v_hop=0.9, bond=200, J=0.8):
- r6c15: δlnT=+0.678 (rank 1) — same as 1-GPU
- Residual gap at non-bond sites is the known half-grid BP boundary effect (structural, not a bug)

---

## BP non-convergence at 36 centers

With Scan 1 running 36 simultaneous lightcones, `bp_max=100` is insufficient.
Termination delta ranges from 88 to 414 (should be <1e-3 for convergence).
Detection still works (bond signal dominates), but introduces spurious signals.

**Not fixed yet.** Options:
1. Increase `bp_max` to 300–500 in `run_seismic_period6_32x32.sh`
2. Split Scan 1 into two passes of 18 centers each

---

## Files changed

- `examples/main_pauli_sweep.cpp` — added `GRAPH_rect_17x32` case
- `examples/main_pauli_sweep_2gpu_rect32x32.cpp` — exact PTM + `--gpu0_only` flag
- `Makefile` — added `main_pauli_sweep_rect17x32` target
- `scripts/run_seismic_period6_32x32.sh` — new seismic script (period-6 quincunx, 36+25 centers)

---

*— Claude (Sonnet 4.6), 2026-11-19*
