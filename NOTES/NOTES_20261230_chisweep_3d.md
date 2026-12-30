# 3D Chi-Sweep Results and Memory Analysis — 2026-12-30

## Experiments completed

Chi-sweep on `main_zslab_cubic5x5x15_k3_c5_9`, center=188 (bulk site (2,2,7)),
15 steps, NV_KEEP=1, cutoff=1e-10, 3×MI100 (Node 1).

| chi | log file | status |
|-----|----------|--------|
| 10  | `logs/zslab_5x5x15_k3_chi10_c188.log` | done, 15 steps |
| 12  | `logs/zslab_5x5x15_k3_chi12_c188.log` | done, 15 steps |
| 14  | `logs/zslab_5x5x15_k3_chi14_c188.log` | done, 15 steps |
| 17  | `logs/zslab_5x5x15_k3_chi17_c188.log` | done, 15 steps (payoff run) |
| 18  | OOM — HIP out of memory at psi alloc | aborted |
| 20  | OOM — same | aborted |

**Chi=17 is the hard ceiling for 5×5×15 on 3×MI100.**

---

## C(t) chi-convergence table

Exact anchor: C(1) = −0.896086 for any bulk degree-6 site.
3-GPU run reports −0.895583 (0.06% step-1 BP-exchange artifact, documented).

| t  | chi=10   | chi=12   | chi=14   | chi=17   |
|----|----------|----------|----------|----------|
|  1 | −0.8956  | −0.8956  | −0.8956  | −0.8956  |
|  2 | +0.8034  | +0.8017  | +0.8012  | +0.8005  |
|  4 | +0.6999  | +0.6773  | +0.6569  | +0.6372  |
|  6 | +0.6043  | +0.5692  | +0.5393  | +0.5182  |
|  8 | +0.5589  | +0.4904  | +0.4422  | +0.4149  |
| 10 | +0.5535  | +0.4593  | +0.3845  | +0.3581  |
| 12 | +0.5540  | +0.4452  | +0.3530  | +0.3276  |
| 15 | −0.5395  | −0.4389  | −0.3374  | −0.2966  |

**Reading:**
- Chi=10 hits a **truncation wall** at |C| ≈ 0.55 by step 8; barely moves after.
- Chi=12 walls around |C| ≈ 0.44.
- Chi=14 and chi=17 still decay at step 15; they differ by ~12% → NOT converged.
- Paolo's prediction confirmed: C(t) keeps drifting across chi values in 3D.

**Paper conclusion:** 3D convergence requires chi >> 17. Multi-GPU is not a convenience
but a physical necessity — a single MI100 at chi=17 would not finish in useful time, and
chi >> 17 is inaccessible on 3×MI100.

---

## VRAM usage (measured, rocm-smi)

| chi | VRAM per GPU | % of 32 GB | outcome |
|-----|-------------|------------|---------|
| 10  | ~1 GB       | 3%         | OK      |
| 12  | ~3 GB       | 9%         | OK      |
| 14  | ~7 GB       | 22%        | OK      |
| 17  | ~22 GB      | 68%        | OK      |
| 18  | —           | ~100%      | OOM     |
| 20  | —           | ~188%      | OOM     |

---

## Memory estimator (fixed 2026-12-30)

Script: `scripts/cubic3d_complexity.py` (commit c3f8b37)

Two bugs fixed:
1. **D_phys=2 for psi** (old code used D=4 = D_ptm, overestimating psi by 2×).
   Workspace/BP correctly use D_ptm=4 (PTM dimension = D_phys²).
2. **Periodic x,y** (old code used open boundaries; every site in x,y has degree 2
   in each direction → all interior sites are degree-6, not a mix of 4/5/6).

New flags: `--ghost-top N`, `--ghost-bottom N` for z-slab ghost layers (degree=1).

**Validation at chi=17, 5×5×6 slab (ghost-top=1):**
- Predicted: 22.7 GB / 71%
- Measured:  ~22 GB / 68%  ✓

**Chi=10..25 table for 5×5×6 slab (ghost-top=1):**

| chi | ws+bp MB | psi MB  | total MB | GB   | VRAM% | status |
|-----|----------|---------|----------|------|-------|--------|
|  10 |   129    |    820  |    950   |  0.9 |   3%  | OK     |
|  12 |   383    |   2439  |   2823   |  2.8 |   9%  | OK     |
|  14 |   965    |   6131  |   7098   |  7.1 |  22%  | OK     |
|  16 |  2149    |  13631  |  15783   | 15.8 |  49%  | OK     |
|  17 |  3092    |  19594  |  22688   | 22.7 |  71%  | TIGHT  |
|  18 |  4356    |  27588  |  31946   | 31.9 | 100%  | OOM ✓  |
|  19 |  6024    |  38132  |  44159   | 44.2 | 138%  | OOM    |
|  20 |  8195    |  51840  |  60038   | 60.0 | 188%  | OOM    |

**Key insight:** workspace + BP scratch scale as chi^6 and cannot be avoided regardless
of lattice shape. At chi=20, workspace+BP alone = 8.2 GB; at chi=23, 18.9 GB.
Even a 1-real-layer slab cannot escape this floor.

---

## Why not 5×5×9?

Paolo asked: 5×5×9 split at z=3,5 → largest slab = 5×5×4 (ghost-top=1).

| chi | total MB | VRAM% | status |
|-----|----------|-------|--------|
|  17 |  13.0 GB |  41%  | OK     |
|  18 |  18.3 GB |  57%  | OK     |
|  19 |  25.3 GB |  79%  | TIGHT  |
|  20 |  34.4 GB | 108%  | OOM    |

Gain: chi goes from 17 (on 5×5×15) to 19 (on 5×5×9) = **+2 chi**.
Paolo's verdict: "2 chi difference — little." Not worth the geometry change.

**Hard ceiling on 3×MI100:** chi≈19–20 for any 3D cubic geometry.
Workspace+BP dominates at high chi; thinner slabs help only marginally.

---

## Next steps (analysis, not more runs)

1. Extract timing (TIME lines) from chi=10,12,14,17 logs → §4 timing table
2. Generate n(v,t) maps (receiver plane z=4) from NV_KEEP=1 logs → figures
3. Run `scripts/cubic_nvt_compare.py` across chi=10/12/14/17 → chi→chi' distances
4. Fill in §4, §5, §6 of `papers/cubic3d/cubic3d.tex`
5. Abstract and discussion after all numbers are in

The chi-sweep is complete. No further simulation runs needed for the 3D paper.
