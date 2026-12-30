# Harden, timing table, and payoff prep (2026-12-29)

## 1. Harden at golden χ

Both multi-GPU configs validated against the 1-GPU goldens at operational χ.

### 2-GPU 5×5×6, χ=18 (cut z=3)

vs `logs/golden_1gpu/5x5x6_chi18_nl.log`. Log: `logs/zslab_k2_chi18_harden.log`.

| step | golden | 2-GPU | \|Δ\| | rel % |
|------|--------|-------|-------|-------|
| 1 | −0.896086 | −0.896084 | 2.0e-6 | 0.0002 |
| 2 | +0.800599 | +0.800547 | 5.2e-5 | 0.0065 |
| 3 | −0.720009 | −0.720063 | 5.4e-5 | 0.0075 |
| 4 | +0.633176 | +0.633248 | **7.2e-5** | **0.011** |
| 5–10 | … | … | ≤ 2.4e-5 | ≤ 0.005 |

No boundary residual. All FP32 round-off. Max |Δ| = 7.2e-5 at step 4.

### 3-GPU 5×5×9, χ=17 (cuts z=3,5)

vs `logs/golden_1gpu/bpfix/5x5x9_chi17_keep.log` (NV_KEEP=1 on both sides; avoids
restart-bug at steps 6-7). Log: `logs/zslab_k3_chi17_harden.log`.

| step | golden (NV_KEEP) | 3-GPU (NV_KEEP) | \|Δ\| | rel % |
|------|-----------------|-----------------|-------|-------|
| 1 | −0.896086 | −0.896084 | 2.0e-6 | 0.0002 |
| 4 | +0.637344 | +0.637422 | **7.8e-5** | **0.012** |
| 10 | +0.341951 | +0.342004 | 5.3e-5 | 0.016 |

No boundary residual. Max |Δ| = 7.8e-5 at step 4. Same character as χ=8 (4.8e-5);
scales modestly with χ as expected from FP32 accumulation.

**Conclusion:** the z-slab split is exact at both golden χ values. The 15-17% boundary
residual from the 2D per-domain normalisation does NOT appear in 3D — the cross-cut
machinery is clean.

---

## 2. Timing table: 1/2/3 cards on 5×5×9 at χ=14

Generated `main_zslab_cubic5x5x9_k1` (no cuts, single card) via `gen_cubic_split.py`.
Also regenerated `cubic_5x5x9.hpp` and `cubic_5x5x6.hpp` inside docker to add the
`z_offset=0` default arg (backward-compatible; byte-identical at offset 0). This fixed
the two-arg constructor call in the k=1 and k=2 programs.

Run: 20 steps, `--observables=ct`. Log: `logs/timing_5x5x9_chi14.log`.

| Config | mean s/step (steps 15–20) | Speedup | Ideal | Efficiency |
|--------|--------------------------|---------|-------|-----------|
| k=1 (1 card) | 108.0 | 1.00× | 1.00× | 100% |
| k=2 (2 cards, cut z=3) | 68.5 | **1.58×** | 1.50× | **105%** |
| k=3 (3 cards, cuts z=3,5) | 52.1 | **2.07×** | 2.25× | **92%** |

Ideal = 1 / (tallest_slab / NZ): k=2 → 9/6 = 1.50×; k=3 → 9/4 = 2.25×.

k=2 super-linear (105%): smaller per-slab working set fits better in cache/HBM bandwidth.
k=3 at 92%: second cut adds sync overhead (~8%). Both are strong.

All three configs are identical until step ~4 (χ not yet saturated, source slab
dominates). k=3 saturates earliest (~step 7) and flattest. The divergence after step 4
is the multi-GPU story. See `figs/timing_5x5x9_chi14.png` (`scripts/plot_timing_zslab.py`).

---

## 3. Payoff prep: 5×5×15

- Generated `include/cubic_5x5x15_ideal_kick_eps010_data.hpp` (3212 KB) via
  `gen_cubic_graph.py 5 5 15` + `build_ptm.py IDEAL_KICK`.
- Generated `examples/main_zslab_cubic5x5x15_k3_c5_9.cpp` via `gen_cubic_split.py
  --nx 5 --ny 5 --nz 15 --cuts 5,9`. Slabs: z0-5 (6 layers), z5-9 (5 layers),
  z9-14 (6 layers). New slab header: `include/cubic_5x5x5.hpp`.
- Binary `main_zslab_cubic5x5x15_k3_c5_9` built.

**Center decision (Paolo):** use the geometric center (x=2, y=2, z=7), `--center=188`
(1-based). Rationale:
- Physics story: 5×5×9 (source z=4) → z-bounce at step 4; 5×5×15 (source z=7) →
  z-bounce at step 7. The 3 extra open steps ARE the point of the taller cube.
- Load balance: source in slab 1 (GPU1), wavefront symmetric → all three cards engage
  from an earlier step than with source at z=1.
- C(1) = −0.896086 still applies (6 neighbours, fully bulk).

Command for the payoff run:
```
./main_zslab_cubic5x5x15_k3_c5_9 17 15 1e-3 --cards=0,1,2 --center=188
```
Correctness anchors: C(1) = −0.896086; early steps match 5×5×9 (size-independent
until wave hits z-face at step 7).

---

*Paolo D'Alberto (AMD) - notes with Claude (Anthropic)*
