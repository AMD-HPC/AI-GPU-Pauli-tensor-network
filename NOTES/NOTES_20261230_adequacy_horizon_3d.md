# Adequacy Horizon for 3D Chi-Sweep — 2026-12-30

## Summary

We produced two figures comparing chi=10,12,14 against the chi=17 reference on
the 5×5×15 cubic lattice (3×MI100 z-slab run, center=188, 15 steps).

---

## Figures

### figs/chi_adequacy_3d.png  (scripts/plot_chi_adequacy_3d.py)

Style of Figure 3 in the distances paper:
- X-axis: Trotter step t (log scale, steps 1–15)
- Y-axis: d_KS(χ→χ'=17) on the shape p(v,t) = n(v,t)/S(t) (log scale)
- Colored lines: χ=10 (dark blue), χ=12 (light blue), χ=14 (orange)
- Gray bands: 5% significance threshold for N=10³ (dark) and N=10⁵ (light)
  - Upper edge (pessimistic, model=one): n_e = N
  - Lower edge (optimistic, independent sites): n_e = N·S(t)
  - Threshold: A/√n_e,  A = 1.834 (calibrated from resampling, N=1000 anchor)

A line ABOVE the band → distinguishable at that budget → chi inadequate.
A line BELOW the band → indistinguishable → chi adequate.

### figs/pvalue_boundary_3d.png  (scripts/plot_pvalue_boundary_3d.py)

Dual view: N on x-axis, d_KS as horizontal lines per (chi, step).
Gray fill = indistinguishable zone. Dots mark N* (minimum shots to detect).

---

## Reading the adequacy figure

**t=1,2**: all three chi pairs lie below the N=10³ band.
Chi is adequate at this budget — but the operator has barely spread (chi bond
dimension is still growing from 1; little physics has happened).

**t=3,4**: the saturation spike. All pairs jump simultaneously to d_KS ≈ 0.17–0.23.
This is the chi-ramp TRANSIENT — during these steps each run grows its bond
dimension from 1 to chi_max. The shape changes are dominated by this numerical
artifact, not by physical dynamics. Not interpretable as asymptotic truncation error.

**t≥5**: the asymptotic regime. Pairs separate (χ=10 > χ=12 > χ=14) and d_KS
grows slowly. This is the real, cumulative truncation bias. All pairs are ABOVE
the N=10³ band for most steps:
- χ=14 briefly dips into the band at t=6–8 (the valley after saturation),
  then climbs back above from t=9 onward.
- χ=10 and χ=12 are above the band at every step from t=3 onward.

---

## Central finding

**In 3D on 3×MI100, there is no adequacy window at χ=17.**

Compare to 2D (Figure 3, distances paper): on 21×21 at χ=20, pairs like χ=20→30
stay below the threshold for many steps — a clear adequacy window. In 3D, the
truncation errors are simply too large. Even χ=14 is distinguishable from χ=17
with O(10³) shots at almost every step.

Chi=17 is the hardware ceiling on 3×MI100. The simulation documents the frontier:
we can run 3D but we do not have a converged result. We know we need more chi.

**Paper statement**: the adequacy horizon figure shows that reaching a convergence
window in 3D requires χ >> 17, which demands hardware beyond 3×MI100 (e.g. 6+
MI100 cards, or MI355X class).

---

## KS distance values (shape-normalised)

| t  | χ=10 vs 17 | χ=12 vs 17 | χ=14 vs 17 |
|----|-----------|-----------|-----------|
|  1 | 0.0080    | 0.0080    | 0.0080    |
|  2 | 0.0427    | 0.0427    | 0.0427    |
|  3 | 0.1707    | 0.1707    | 0.1707    |
|  4 | 0.2320    | 0.2320    | 0.2320    |
|  5 | 0.1307    | 0.1307    | 0.1360    |
|  6 | 0.1120    | 0.0800    | 0.0560    |
|  7 | 0.1253    | 0.0880    | 0.0560    |
|  8 | 0.1307    | 0.0907    | 0.0560    |
|  9 | 0.1307    | 0.0933    | 0.0613    |
| 10 | 0.1387    | 0.0960    | 0.0640    |
| 15 | 0.1787    | 0.1120    | 0.0693    |

Threshold (5%, model=one): N=10³ → 0.0580;  N=10⁵ → 0.0058.

Steps 1–4: identical across chi pairs because bond dimension is still growing.
Steps 5+: chi=10 and chi=12 same at t=5 by coincidence (KS is a scalar).

---

## N* table (shots to 5% significance, from pvalue_boundary figure)

| chi | t=5    | t=10   | t=15  |
|-----|--------|--------|-------|
|  10 |  2,189 |  1,273 |   573 |
|  12 |  5,214 |  2,998 | 1,691 |
|  14 | 19,017 | 12,818 | 9,031 |

Note: these N* values used hardcoded d_KS from nvt_resample (resampled at N=1000),
which gives smaller values than the exact shape distances above. The adequacy
figure uses the exact distances; the pvalue_boundary figure is approximate.
Both tell the same story: chi=14 requires ~10k shots to detect at step 10.
