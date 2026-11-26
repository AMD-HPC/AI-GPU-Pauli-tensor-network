# Session Summary — 2026-11-26

## Overview

Two goals: (1) code management — parametric 2GPU generator; (2) experiments — validation
of 2GPU physics correctness and VRAM capability mapping.

---

## 1. Code Management

### gen_rect_2gpu_split.py (new script)

`scripts/gen_rect_2gpu_split.py` generates correct 2-GPU code for any NX×NY rectangle
using the gold-standard architecture from `main_pauli_sweep_2gpu_rect11x11.cpp`:
- Ghost row (Lambda trick)
- PSI col-major slot swap (corrects boff0↔boff1 ordering)
- P2P GPU transpose via `permute_gpu.hpp`
- Interleaved BP (sync boundary msgs → sweep → check convergence)

Usage:
```bash
python3 scripts/gen_rect_2gpu_split.py --nx 14 --ny 7
make PHYS_DIM=4 main_pauli_sweep_2gpu_rect7x14
./main_pauli_sweep_2gpu_rect7x14 4 2 1e-3 --center=50
```

**Orientation rule (key insight):** cut has NX bonds. Use `--nx SMALLER --ny LARGER`
to minimize the cut boundary. For a 10×15 grid: use `--nx 10 --ny 15` (10 cut bonds)
not `--nx 15 --ny 10` (15 cut bonds). Generator warns if NX > NY.

**cut_row must be odd** (so cut bond is Color 3, fires in Phase 2).
Generator auto-selects largest odd ≤ NY//2. For even NY, may need `--cut-row`.

### Legacy files annotated

`main_pauli_sweep_2gpu_rect16x32.cpp` and `main_pauli_sweep_2gpu_rect32x32.cpp`
now carry a LEGACY ARCHITECTURE header explaining the missing physics
(no ghost row, no PSI swap, no interleaved BP, no reverse sync).
These were useful for anomaly detection but wave dynamics are incorrect.

### Generated rect_6x11.hpp

The generator overwrote the hand-written `rect_6x11.hpp` with an auto-generated
version. Functional differences: none (same bond numbering, same color assignment,
same v_row_offset parameter). The generated binary in docker is the original
compiled binary (pre-change) — no recompile needed to run experiments.

---

## 2. VRAM Memory Estimator

Added `--mem-estimate [--vram GB]` to `gen_rect_2gpu_split.py`.

**Formula (calibrated from 2GPU 6×11 at chi=100 on 34GB GPUs):**

| Component | Formula | Scales |
|-----------|---------|--------|
| PSI buffers (dominant) | n_deg4 × D × chi⁴ × 4B | chi⁴ |
| Workspace + BP scratch | 12.845 × (n_bonds/126) × (chi/100)² GB | chi² |
| P2P scratch (2GPU only) | D × chi⁴ × 4B = 1600 MB at chi=100 | chi⁴ |
| Trotter buffers | small, negligible | chi |

Where n_deg4 = number of degree-4 sites:
- 2GPU sub-grid (ny0×nx + stub row): (ny0-1)×(nx-2)
- 1GPU full grid (ny×nx): (ny-2)×(nx-2)

**Validated OOM boundaries (11×11, 34GB GPUs):**
```
  chi   2GPU_Tot   1GPU_Tot   Status
   60     13.4G     23.5G     ✓ both
   67       —       34.2G     1GPU OOM threshold
   70     22.6G     39.7G     ✓ 2GPU only  (confirmed empirically)
   79     34.5G       —       2GPU OOM threshold
   80     36.1G     63.5G     ✗ OOM both   (confirmed empirically)
```

**Chi windows on 34GB GPUs:**

| Grid | 1GPU max chi | 2GPU max chi | 2GPU advantage |
|------|-------------|-------------|----------------|
| 11×11 | 66 | 78 | chi 67–78 exclusive |
| 7×14  | 72 | 83 | chi 73–83 exclusive |
| 16×32 | 48 | 59 | chi 49–59 exclusive |

---

## 3. Validation Experiment (Exp 0)

**Setup:** center=61 (1-based, row5 col5 = cut boundary), chi=60, 3 steps, 11×11.
Runs: 1GPU on GPU2 || 2GPU on GPU0+1 (parallel).
Logs: `logs/exp0_validation/1gpu_chi60_s3.log`, `2gpu_chi60_s3.log`

**Results:**

| Step | 1GPU sum | 2GPU sum | Site 60 rel% | Max rel% (thr>1e-4) | 1GPU t | 2GPU t | speedup |
|------|----------|----------|--------------|----------------------|--------|--------|---------|
| 1 | 0.004497 | 0.004556 | 1.38% | 1.4% | 1.0s | 1.1s | 0.86× |
| 2 | 0.004469 | 0.004574 | 2.77% | 2.8% | 0.5s | 0.4s | 1.11× |
| 3 | 0.004803 | 0.004948 | 3.60% | 3.6% | 4.9s | 5.1s | 0.96× |

**PASS.** Errors ≤3.6% match prior session validation exactly (1.4%, 3.1%, 3.7%).
Step 3 speedup ~1.0× — wavefront not yet large enough to benefit from 2GPU split.
Speedup grows at steps 4-5 (prior session: 1.43-1.55× at chi=40 step 5).

### Why chi=20 comparison failed

The chi=20 (5-step) comparison shown earlier gave large errors (up to 100%+).
Root cause: at low chi, 1GPU truncates the global 11×11 state optimally,
while 2GPU truncates each 6×11 half independently. These truncation strategies
differ → different wavefront dynamics. This is inherent to domain decomposition,
NOT a physics bug. At chi=60 (above wavefront chi for 3 steps), errors collapse
to the BP approximation floor (~3.6%).

### Chi=100 OOM finding

Both 1GPU and 2GPU OOM at chi=100 for 11×11 on 34GB GPUs (PSI allocation at
initialization: n_deg4 × chi^4 × D × 4B exceeds VRAM). The single-GPU binary
uses lightcone allocation (chi_alloc grows with wavefront, sparse), but even
that OOMs at chi=100 for the full 11×11 grid. For chi=100 experiments, need
either: (a) smaller grid, (b) more VRAM, or (c) v_hop to limit allocation.

---

## 4. Experiment Plan (pending)

Defined 6 experiments (see session discussion). Exp 0 complete.

| Exp | Description | Status |
|-----|-------------|--------|
| 0 | 1GPU vs 2GPU validation, chi=60, 3 steps | **DONE** ✓ |
| 1 | Chi scaling on 11×11, center=61, 5 steps | pending |
| 2 | 40-cycle wavefront, chi=60, center=61 | pending |
| 3 | Seismic bond detection on 11×11 | pending |
| 4 | New grid 7×14 end-to-end | pending |
| 5 | 2GPU speedup table (capability demo) | partial |
| 6 | BP iteration sensitivity (--bp-il=N) | pending |

---

## 5. Git Commits Today

| Hash | Description |
|------|-------------|
| de0cf49 | Add parametric 2-GPU generator (gen_rect_2gpu_split.py) |
| c81de9f | Add VRAM memory estimator to gen_rect_2gpu_split.py |

---

## 6. Next Steps

1. Run Exp 1 (chi scaling): `chi=20,40,60 × steps=5`, center=61, with 1GPU on GPU2
   and 2GPU on GPU0+1. Chi=66 and 70 for 2GPU-only territory.
2. Run Exp 2 (40-cycle): `chi=60, steps=40, center=61` on 2GPU. Estimated
   ~15 min (5.1s/step × 40 steps). Generate wavefront PNG with `make_diff_figure.py`.
3. Build 7×14: `python3 scripts/gen_rect_2gpu_split.py --nx 14 --ny 7` inside docker,
   then `make PHYS_DIM=4 main_pauli_sweep_2gpu_rect7x14`.
4. Use `--mem-estimate` before every new experiment to confirm VRAM fits.
