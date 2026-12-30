# The z-direction is correct: 5x5x6 vs 5x5x9 and the wave bounce in n(v,t) (28 Dec 2026)

*Paolo D'Alberto (AMD) - Claude (Anthropic)*

Follow-on to the degree-6 permute fix and the new cubic sizes
(NOTES_20261227_cubic3d_fmean_zero_fix.md, NOTES_20261228_cubic_sizes_feasibility.md).

## The question (Paolo)

Two cubes with the same cross-section and different height, 5x5x6 and 5x5x9, must show
*the same behaviour* until the wavefront bounces off the z-boundary. If the spatial-z
bonds were treated differently from x and y, the two would differ in the *bulk*, not just
at the face. So the comparison is a test of the z-direction, not a request to change the
model. n(v,t) carries the same information as C(t) but spatially resolved, so the bounce
shows up as a *deformation* of the map at the reflecting face.

## Setup

- Source: the program auto-picks the first degree-6 site (main_pauli_sweep.cpp:371), which
  is (1,1,1) = site 31 in *both* lattices (printed center=31). apply_lightcone only sets
  per-bond chi (no site renumbering), so PAULI_NLOC indices are the plain s = z*25 + y*5 + x.
- Gate: identical on all six colours (x/y/z even/odd) - the isotropic 3D XXZ bond with the
  strong spin-Z ZZ (angle 1) and weak XX+YY (angle 0.1). Nothing singles out spatial z.
- Prediction: the maps agree on every shared site until the wavefront, leaving the source
  at z=1, reaches the far z-face z=5 (4 hops); there 5x5x6 has a wall and reflects, while
  5x5x9 (z up to 8) lets the wave pass. So the only growing difference must sit at z=5.

## Result (chi=8, single state NL, 10 steps)

n(v,t), max|dn| over the shared box z=0..5 and where it sits:

| step | max\|dn\| shared | where | reading |
|---|---|---|---|
| 1-2 | 0.000 (bit-identical) | - | bulk identical |
| 3 | 1.5e-7 | (0,1,1) near source | global-BP noise (different total size) |
| 4 | 1.3e-6 | (1,1,5) far z-face | wavefront reaches z=5 |
| 5-10 | up to 2.8e-5 | (1,1,5)/(1,0,4) far z-face | reflection grows |

The difference lives *only* at the far z-face; the bulk is bit-zero for the first two steps.
That localisation is the point: truncation error would be spread over the bulk, a bug in the
z-bonds would show in the bulk; a reflection shows at the wall, at the correct arrival time.

CDF distances (distances paper Eqs. 1-4, generalised to 3D: orthant F(i,j,k), level L=x+y+z),
shape p = n/S over the shared box, S compared separately:

| step | S_A | S_B | d_KS | d_KSL | d_tv | d_H |
|---|---|---|---|---|---|---|
| 1-2 | = | = | 0.000 | 0.000 | 0.000 | 0.000 |
| 3 | 4.03 | 4.03 | 1.0e-7 | 7e-8 | 1.9e-7 | 3.2e-6 |
| 4 | 4.50 | 4.50 | 1.5e-6 | 1.3e-6 | 1.7e-6 | 3.1e-5 |
| 10 | 8.51 | 8.51 | 2.3e-5 | 1.6e-5 | 2.3e-5 | 1.0e-4 |

d_KS(t) is flat zero until the bounce, then rises monotonically - the single curve that
says "the two systems are identical until the wave hits the wall." The shared-box size S(t)
matches to ~1e-4 relative (the reflection keeps a hair more weight in 5x5x6).

## Reading

The spatial-z direction is handled correctly and the isotropic 3D Hamiltonian is
self-consistent: 5x5x6 and 5x5x9 are the same system, site by site, until the shorter
cube's wave reflects off z=5. No Hamiltonian change is needed. (The earlier worry that z
might need a different gate is answered by the bulk being bit-identical.)

## Scripts

- scripts/cubic_nvt_compare.py (new): compares n(v,t) of two cubes with the same
  cross-section and different height. Restricts to the shared box, normalises each to its own
  shared mass, and reports the distances-paper measures generalised to 3D (orthant CDF
  d_KS, level CDF d_KSL on L=x+y+z, d_tv, d_H) plus the max|dn| map and the z-profile.
- scripts/map_distances.py is the paper's 2D implementation (KS00/KS4c/KSall, radial KSr,
  W1 earth-mover on the 2D grid, numpy+scipy). cubic_nvt_compare.py is its 3D sibling for
  the unequal-height case; W1 and the radial profile are not yet generalised to 3D.

## Pending

- chi=16 same-chi run (GPU 2) to confirm the z-face difference is chi-independent (physical),
  not truncation - the clincher. (chi=8 already rules truncation out by localisation.)
- Golden 1-GPU set: 5x5x6 chi=18, 5x5x9 chi=17 (running, GPU 0/1). The acceptance metric for
  the future 3-GPU z-slab split is a CDF distance within tolerance, not a bit-match (BP/gauge
  reconvergence forbids bit-match). These multidimensional CDF measures are that metric.

## Smoothness rail on the runs already made (Paolo asked)

The rail (distances paper Sec. 7, scripts/plot_rail_walkforward.py) is the step-to-step CDF
distance d(t->t+1) within one run, with a walk-forward score: predict log10 d_KS one step
ahead from the run's own past, flag a residual above a threshold (one-sided). It needs no
reference run, so it runs on any n(v,t) log already produced. Added as a mode to
cubic_nvt_compare.py (LOG NX NY --rail), reusing the 3D CDF measures and a pure-python port
of the walk-forward.

chi=8, both cubes: d_KS(t->t+1) falls 0.21 -> 0.02 as the light cone fills (steps 1-5), then
flattens around 0.02-0.04. One step is flagged, 5->6 at +6.7 sigma, *identically in both
heights* (same score). That identity is the tell: it is a feature of the shared early
dynamics, not a per-run defect. Two reasons it fires and should not be read as an anomaly:

- A 5-cube reflects immediately: the source (1,1,1) is one hop from three faces, so the wave
  bounces from step 2-3 and the "rail is monotone after the cone fills" premise (true on the
  paper's 21x21 open runs over 60 steps, start=12) does not hold on this geometry.
- Tuning: on a 10-step run only start=2, min_train=3 is possible, so the fit sees the steep
  initial decay only and over-predicts continued falling; any flattening scores high.

So the rail is self-contained and runs on the existing tests, but on these small/short cubes
it is dominated by boundary reflections and the single flag is that. The clean isolation of
the z-bounce is the two-cube shared-box comparison (the rail of a single run mixes all three
faces). The rail is the consistency tool for the larger/longer runs.

## Figure

scripts/plot_cubic_zbounce.py -> figs/fig_cubic_zbounce_chi8.png (chi=8). Top: the four CDF
distances between the two maps over the shared box vs step (identical at steps 1-2, onset at
the z=5 wall, monotone rise). Bottom: the z-profile down the source column, 5x5x6 (solid) and
5x5x9 (dashed) on top of each other through z<=5, then 5x5x9 runs on to z=6,7,8. Regenerate at
golden chi (18/17) when those runs finish.

## chi=16 confirmation (the clincher)

Re-ran both heights at the *same* chi=16 (GPU 2, 8 steps) to test whether the z-face
difference is physical (chi-independent) or truncation (shrinks with chi).

| step | d_KS chi=8 | d_KS chi=16 | max|dn| site chi=16 |
|---|---|---|---|
| 1-2 | 0.000 | 0.000 | (0,0,0) identical |
| 3 | 1.0e-7 | 3.1e-7 | (0,1,1) near source |
| 4 | 1.5e-6 | 1.9e-6 | (2,1,5) far z-face |
| 5 | 2.6e-6 | 5.9e-6 | (2,1,5) far z-face |
| 6 | 5.5e-6 | 1.4e-5 | (0,1,5) far z-face |

- Steps 1-2 bit-identical at both chi.
- The difference is chi-independent at onset and, if anything, *grows* with chi (sharper
  wavefront = stronger reflection), the opposite of a truncation artifact, and stays
  localised at the far z-face (z=5/z=4) at both chi.
- S(t) is larger at chi=16 (less weight truncated), as expected.

Truncation is ruled out: the 5x5x6 vs 5x5x9 difference is the physical z-boundary reflection.
The spatial-z direction is correct and the isotropic 3D Hamiltonian is self-consistent. Done.
