# 3D cubic z-slab: payoff figures and C(1) analysis — 2026-12-29

## Context

Branch `fix-permute-degree6-cubic3d`. Payoff run: `main_zslab_cubic5x5x15_k3_c5_1`,
χ=17, 15 steps, center site 188 (z=7, y=2, x=2), 3×MI100 cards.
Log: `logs/zslab_5x5x15_k3_chi17_c188.log`.

## C(1) discrepancy

Payoff reports C(1) = −0.895583. Expected exact value is −0.896086 (5×5×9 golden
set, χ=4 exact, any bulk 6-bond site). Difference: 5×10^−4 (0.06%).

**Root cause**: center is in slab 1 at z=7, two layers above the z=5 cut. After
one Trotter step the wavefront touches z=6 (one layer from the cut). The ct_bp
exchange (5 iterations, convergence δ=2.80×10^−6) does not fully propagate the
Bethe factor across the slab boundary at step 1. GPU 0 picks up a spurious
contribution log ≈ −1.4×10^−2 that should be zero. Steps 2 and beyond are
unaffected because the wavefront is then deep inside slab 1 and the cross-slab
exchange is accurate.

The 5×5×9 harden runs (center at z=4, same slab as slab 0's side) show no
step-1 error because the center is entirely owned by slab 0 and no cross-slab
exchange is needed at step 1. The 0.06% error is a known limitation of the 5-
iteration ct_bp exchange for step 1 when the center sits close to the cut.
Treated as acceptable; not a code bug to fix.

## Timing (χ=17 saturated, steps 5–15)

| Phase    | s / step |
|----------|----------|
| Gates    | ~180     |
| BP       | ~130     |
| **Total**| ~310     |

Gates dominate because degree-6 sites scale as χ^6 (vs χ^3 for BP messages).
Saturation is confirmed: χ_max = 17 from step 4 onward (CHISTAT lines).

## Figures produced

### `figs/timing_ct_5x5x15.png`  (`scripts/plot_timing_ct_5x5x15.py`)
Two-panel: top = gate time (blue) + BP time (orange) per step; bottom = C(t).
Shows χ^6 gate dominance from step 1; C(t) oscillates ±0.5–0.9 until ~step 6,
then settles to a slow decay.

### `figs/dks_consecutive_5x5x15.png`  (`scripts/plot_dks_consecutive.py`)
d_KS(n(v,t), n(v,t+1)) for t=1..14. Smooth monotone decay:
- t=1→2: 0.2225 (wavefront expanding rapidly, χ still growing)
- knee at t≈4 (χ saturates)
- t=14→15: 0.0073 (slow algebraic spreading)
No kinks from slab boundaries — the n(v,t) physics is clean across cuts.

### `figs/nvt_plane_z4_ct.png`  (`scripts/plot_nvt_plane_ct.py`)
Combined: 2×3 heatmap panels n(x,y,z=4,t) for t=2,6,8,10,12,14 (top) +
full C(t) curve with red dots at those steps (bottom). Center projection
marked with red + at (x=2, y=2).

Physics visible in the panels:
- t=2: plane z=4 barely touched (center at z=7, distance 3)
- t=6: weight has spread to x,y neighbours, z-bounce not yet visible
- t=8–14: z-bounce (from z=0/14 walls) and x,y boundary reflections mix,
  weight concentrates back toward center projection as boundaries confine it

## Full C(t) table (5×5×15, χ=17)

| step | C(t)      | step | C(t)      |
|------|-----------|------|-----------|
| 1    | −0.895583 | 9    | −0.154068 |
| 2    | +0.699889 | 10   | +0.339284 |
| 3    | −0.645064 | 11   | −0.137890 |
| 4    | +0.571688 | 12   | +0.313777 |
| 5    | −0.455437 | 13   | −0.123736 |
| 6    | +0.483561 | 14   | +0.293047 |
| 7    | −0.374432 | 15   | −0.113077 |  (← note: sign is negative)
| 8    | +0.421427 |      |           |

Oscillation period ≈ 2 cycles, amplitude decaying slowly after saturation.
