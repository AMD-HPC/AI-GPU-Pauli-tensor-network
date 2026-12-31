# d_KSL vs d_KS — 3D Adequacy Horizon Comparison — 2026-12-31

## Context

The adequacy horizon figure for the 5×5×15 chi-sweep originally used d_KSL
(level KS — 1D KS on sorted site values).  The 2D distances paper uses d_KS
(2D CDF KS from corner).  We asked: are these consistent, and does the choice
of metric change the conclusions?

---

## Metrics defined

**d_KSL** (level KS):
- Sort all 375 p(v,t) = n(v,t)/S(t) values into a 1D CDF and take the
  two-sample KS statistic.
- Ignores spatial arrangement; sensitive to shifts in the value distribution.
- Threshold calibrated via resampling; ≈ A/sqrt(n_e) with A ≈ 1.834.

**d_KS** (3D CDF KS):
- For each site (x,y,z) as anchor, compute F(x,y,z) = sum of p over all
  x'≤x, y'≤y, z'≤z (3D cumsum CDF from one corner).
- Take the max over all 8 corner orientations.
- Sensitive to spatial mis-registration; not sensitive to uniform magnitude shifts.
- Threshold calibrated via resampling per step (varies with the shape of p_true).

Script: scripts/plot_chi_adequacy_3d_ks.py
Figure: figs/chi_adequacy_3d_ks.png

---

## Thresholds (calibrated, N=10^4 pessimistic, 500 null pairs per step)

d_KSL(1e4): ~0.07–0.085 (grows with S(t)); d_KSL(1e6): ~0.006–0.009
d_KS3D(1e4): ~0.022–0.024 (stable);       d_KS3D(1e6): ~0.002–0.003

d_KS3D threshold is ~3× lower than d_KSL, but d_KS3D values are also ~5× lower,
so the signal-to-threshold ratio is worse for d_KS3D in this geometry.

---

## Results: status at N=10^4 / N=10^6

| chi | t=5–8  | t=9–15 | summary |
|-----|--------|--------|---------|
| d_KSL  χ=10  | ABOVE/ABOVE | ABOVE/ABOVE | clearly wrong at any budget |
| d_KSL  χ=12  | ABOVE/ABOVE | ABOVE/ABOVE | clearly wrong at any budget |
| d_KSL  χ=14  | below/below | below/ABOVE | borderline: needs 10^6 shots to detect |
| d_KS3D χ=10  | ABOVE/ABOVE | ABOVE/ABOVE | clearly wrong at any budget |
| d_KS3D χ=12  | ABOVE/ABOVE | ABOVE/ABOVE | clearly wrong at any budget |
| d_KS3D χ=14  | below/ABOVE | below/ABOVE | borderline: needs 10^6 shots to detect |

Both metrics tell the SAME story:
- χ=10 and χ=12: statistically distinguishable from χ=17 at N=10^4.
- χ=14: not distinguishable at N=10^4 but distinguishable at N=10^6 (t≥9).

---

## Physical interpretation

d_KSL is large because lower χ shifts weight magnitudes (truncation spreads
weight differently).  d_KS3D is small because the SPATIAL ARRANGEMENT of weight
is preserved — χ=12,14 reproduce the right pattern but wrong scale.

χ=14 is "spatially correct but magnitudinally wrong."  The adequacy question
depends on what you are trying to certify:
  - If you care about WHERE the weight is → d_KS3D → χ=14 is borderline
  - If you care about HOW MUCH weight is at each site → d_KSL → χ=14 is borderline

Both converge to the same conclusion at N=10^6.  At N=10^4 neither detects χ=14,
but C(t) already shows 12% error at t=15 — the statistical test is not powerful
enough at this budget.

---

## Comparison bands: N=10^4 and N=10^6

Each band has an upper edge (pessimistic, n_e=N) and a lower edge (optimistic,
n_e=N·S(t)).  The 3D CDF bands are narrower and lower (d_KS3D values are smaller).

The two N values match the distances paper (N=10^4 and N=10^6).

---

## Gram64 timing (COMPLETE)

Log: logs/zslab_5x5x15_k3_chi17_gram64_c188.log

Saturated gate time (steps 5–15): ~94 s/step vs gesvd ~181 s/step → 1.9× speedup.
C(t) BP cost unchanged (~19–25 s/step, same computation).
C(t) values agree to 4 significant figures at every step.

| step | gesvd gates | gram64 gates | speedup |
|------|-------------|--------------|---------|
|    5 |      168.8  |        90.3  |  1.87×  |
|   10 |      180.3  |        94.8  |  1.90×  |
|   15 |      183.2  |        95.1  |  1.93×  |

Paper §4 and Figure 1 updated to show both variants.
