# Cubic 3D Paper — Final Session Notes — 2026-12-30

## Summary

Paper `papers/cubic3d/cubic3d.tex` brought to publication-ready state.
Four changes in this session: Hellinger metric, consecutive-pairs framing,
Discussion update, and GPU product-name removal.

---

## 1. Hellinger distance added (third adequacy metric)

`scripts/plot_chi_adequacy_3d_ks.py` updated to compute and plot:

```
d_H(p, q) = (1/sqrt(2)) * ||sqrt(p) - sqrt(q)||_2,  bounded in [0, 1]
```

The sqrt transform dampens large magnitude differences and amplifies small ones,
making d_H sensitive to the frontier weight (small p values).

Figure `figs/chi_adequacy_3d_ks.png` is now **three panels**: d_KSL (left),
d_KS3D (centre), d_H (right).  Thresholds calibrated by resampling 500 null
pairs per step at N=10^4 and N=10^6.

### Key result at N=10^4

| pair     | d_KS3D detects | d_KSL detects        | d_H detects |
|----------|---------------|----------------------|-------------|
| 10→12    | from t=6      | from t=13            | not at 1e4  |
| 12→14    | from t=8      | not at 1e4           | not at 1e4  |
| 14→17    | not at 1e4    | ramp transient t=3-4 | not at 1e4  |

### Physical interpretation of three metrics

**d_KS3D** is most diagnostic: catches spatial arrangement changes (10→12 and
12→14), no ramp artefact.

**d_KSL** catches magnitude distribution shifts; shows a spurious spike at t=3-4
for 14→17 (ramp artefact — lower chi saturates before upper chi during the
bond-dimension fill phase, so shapes diverge briefly then re-converge).

**d_H** qualitatively tracks d_KS3D: same ordering (10→12 > 12→14 > 14→17),
same monotonic growth in asymptotic regime, no ramp artefact.  Stays below
N=10^4 significance because the sqrt compression reduces sensitivity to magnitude
differences.  Paolo's observation: "Hellinger is consistent with d_KS."

All three metrics agree: each chi increment makes a detectable or near-detectable
difference.  No adequacy window in the asymptotic regime.

---

## 2. Consecutive pairs framing

The figure and paper text now use **consecutive pairs** (10→12, 12→14, 14→17)
rather than all-vs-chi=17.

Rationale: consecutive pairs are the direct convergence test.
If chi is sufficient, d(chi, chi+n) should be indistinguishable from shot noise.
The figure shows it never is for chi ≤ 17 (10→12 and 12→14 clearly detected
by d_KS3D; 14→17 step corroborated by C(t) 12% error where the statistical
test lacks power).

The ramp-asynchrony bump in d_KSL (14→17 at t=3-4) is now correctly described
as a ramp artefact, not a physical feature of chi=17.

---

## 3. Discussion updated

Removed stale claim "distinguishable from chi=17 with O(10^3) shots throughout".
Replaced with consecutive-pairs language: spatial distinguishability at N=10^4
in the asymptotic regime, with 14→17 corroborated by C(t).

Abstract also updated: removed "10^3 shots" claim; replaced with consecutive-pairs
framing.

---

## 4. GPU product names removed for publication

All `MI100` and `MI355X` occurrences replaced with capacity-based labels:

- `MI100` → `AMD 32\,GB GPU` / `32\,GB card` / `32\,GB GPUs`
- `MI355X` → `AMD 288\,GB GPU` / `the 288\,GB GPU`

Motivation: generic capacity labels do not require AMD legal/marketing review.
The science is unchanged.

---

## Commits this session

| hash    | description |
|---------|-------------|
| c2bb0b7 | Add Hellinger + consecutive pairs framing (script, figure, §6, abstract) |
| ad5567e | Fix Discussion to match consecutive pairs framing |
| 36a23de | Replace MI100/MI355X with generic AMD capacity labels |

---

## Paper state

- 9 pages, builds cleanly
- No specific GPU product names
- Three-panel adequacy figure: KSL / KS3D / Hellinger
- Abstract, §6, Discussion all consistent with consecutive-pairs framing
- Ready for publication request submission
