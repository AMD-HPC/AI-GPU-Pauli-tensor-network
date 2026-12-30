# Golden set — 1-GPU cubic reference (for eventual 3-GPU validation)

Single-GPU (MI100, 32 GB) reference runs for cubic lattices whose z-height is
divisible by 3, so the upcoming 3-GPU z-slab split can reproduce them and be
validated against these numbers.

- Code commit: 24991b6 (degree-6 permute fix + 5x5x6/5x5x9 lattices),
  branch fix-permute-degree6-cubic3d.
- Date: 2026-12-28.
- Model: IDEAL_KICK, epsilon=0.1 (CUBIC_*_IDEAL_KICK_EPS010).
- State: --state=NL (single state = max chi on one GPU; pure dynamics).
- Cutoff: 1e-10 (tight — keep everything up to chi_max). Steps: 10.
- Single-GPU chi ceilings (measured): 5x5x6 -> chi<=18, 5x5x9 -> chi<=17
  (chi^6 psi tensors are the memory wall).

## Runs (log file per config)

| lattice | chi | file |
|---------|-----|------|
| 5x5x6 | 8  | 5x5x6_chi8_nl.log  (fast baseline) |
| 5x5x6 | 18 | 5x5x6_chi18_nl.log (max chi) |
| 5x5x9 | 8  | 5x5x9_chi8_nl.log  (fast baseline) |
| 5x5x9 | 17 | 5x5x9_chi17_nl.log (max chi) |

Command (each): ./main_pauli_sweep_cubic{tag} {chi} 10 1e-10 --state=NL

## What to compare (3-GPU must reproduce)

- STEP t C_nl ...  — center autocorrelation C(t). Bulk/boundary-independent at
  early t; C(1)=-0.896086, C(2)=+0.805089 across z-heights at this commit.
- FMEAN t all X    — mean Pauli weight (lattice-wide).
- PAULI_NL / PAULI_NLOC t ... — per-site n(v,t) profile (the spatial observable).
- CHISTAT t ...    — bond-dimension distribution (min/mean/max).

Tolerance for the 3-GPU match: BP/gauge reconvergence makes exact bit-match
unlikely across a lattice split; compare C(t) and n(v,t) to ~1e-3 relative.

## COMPLETE (28 Dec 2026)

All four runs finished, 10 steps each (chi=8 baselines + chi=18/17 golden), on commit 24991b6.
Golden C(t), center autocorrelation:

| step | 5x5x6 chi=18 | 5x5x9 chi=17 |
|---|---|---|
| 1 | -0.896086 | -0.896086 |
| 2 | +0.800599 | +0.800716 |
| 3 | -0.720009 | -0.720972 |
| 4 | +0.633176 | +0.637344 |
| 6 | +0.519820 | +0.528502 |
| 8 | +0.403274 | +0.413494 |
| 10 | +0.328764 | +0.341951 |

- C(1)=-0.896086 identical (the 3D 6-neighbour value); C(2) identical to 4 digits.
- C(t) diverges with t (step 3 at the 4th digit, ~4% by step 10): the z-boundary reflection
  (5x5x6 has the nearer far-face) plus the small chi difference (18 vs 17). Same effect the
  n(v,t) comparison isolates cleanly (NOTES_20261228_cubic_zbounce_nvt_cdf.md).
- chi saturates at the ceiling (18 / 17) by step 2 (CHISTAT min=mean=max).
- These are the 1-GPU reference for the future 3-GPU z-slab split; acceptance = CDF distance
  within tolerance (scripts/cubic_nvt_compare.py), not a bit-match.

## CAVEAT: 5x5x9 chi=17 n(v,t) corrupted at steps 6-8 (found by the rail)

The within-run smoothness rail (scripts/cubic_nvt_compare.py --rail) flagged step 5->6 of the
5x5x9 chi=17 run at +30 sigma. Cause: the total weight S(t)=sum PAULI_NLOC (the mean Pauli
size) jumps non-physically:

  step 5: 7.94   step 6: 56.77   step 7: 51.26   step 8: 12.22   (should grow smoothly ~9,11,13)

S is the average number of non-identity sites and cannot exceed 225 nor swing like this. This
is the known n(v,t) normalization jump (squared network + BP-message restart,
NOTES nvt_squared_network_finding, 2026-12-12), severe on this run. C(t) is unaffected (smooth
decay, BP residual ~1e-6) because C(t) uses a different measure. The 5x5x6 chi=18 run is clean
(S grows smoothly 1.5->15.9; rail a smooth ~0.03 plateau).

Status: C(t) golden is good for both heights. The 5x5x9 chi=17 n(v,t) is NOT usable at steps
6-8; to fix, rerun with BP messages kept across bond-dimension changes (the messages-kept path
that removes the jump). The rail is the detector for this.

## Optimization profile: this golden set is the "slow" (conservative) path

Deliberate. The golden set is the accuracy ANCHOR, so it runs on the default numeric path and
anything faster gets validated against it, not the other way round. From the run config line
(Scalar=float, qr=householder, no CPPSIM_SVD / CPPSIM_STREAMS):

ON in these runs:
- FP32 (Scalar=float) throughout.
- QR = Householder (default).
- SVD = gesvd (default; CPPSIM_SVD unset).
- 1 stream, no colour lanes (CPPSIM_STREAMS unset).
- --state=NL (single state = 1/4 memory; this is what lets chi reach 17/18 on one card).
- Lightcone chi-allocation ON (bonds outside the cone at chi=1 — also the trigger of the
  n(v,t) restart jump, see NOTES_20261228_cubic_nvt_bp_restart.md).

NOT used (available, opt-in):
- --qr=cholesky64 (Gram in FP64) and --svd=gram64 (Gram SVD in FP64): mixed precision, 5-9x
  faster and matches double (NOTES_20261130/20261202). The golden set does NOT use them.
- FP64 build; multi-GPU split (3D z-slab not built yet).

So: new / scaling / production cubic runs should use --svd=gram64 --qr=cholesky64 for speed, and
be checked against this slow golden set (C(t) and the 3D CDF distances of n(v,t)) to confirm the
fast path matches. The slow path is the reference; the fast path is what we scale with.

## FAST single test (mixed precision) vs the slow golden - validated (28 Dec)

5x5x9 chi=17, NV_KEEP=1 --svd=gram64 --qr=cholesky64, 1 lane. (2 lanes --streams=2 OOM at this
ceiling size: a lane allocates a second gate workspace; lanes need chi headroom. gram64 itself
fits - VRAM 93% vs golden 89%.)

Speed (total over 10 steps):   FAST 1542 s   vs   SLOW golden 3330 s   = 2.2x.
- Gates (the bond-matrix SVD) 280 -> 140 s/step at saturation (~2x from gram64; less than the
  ~6x seen on 2D at chi=20, degree-6 gates carry more non-SVD cost).
- NV_KEEP removes the bp_norm restart spikes that bloated slow steps 6-7 (566 s, 953 s) to ~230 s.

Accuracy vs the slow golden:
- C(t): matches to ~5e-4 (FP32 rounding, tightening with t to ~1e-4).
- n(v,t): CDF distance fast(gram64) vs keep(gesvd) d_KS 2.9e-3 -> 6e-5 over steps 1-10 (FP32).
- S(t) smooth (9.37 at step 6, no jump) - n(v,t) clean.

Conclusion: the fast mixed-precision path reproduces the slow golden to FP32 at 2.2x the speed.
Use it for scaling; keep the slow set as the anchor. jacobi SVD (--svd=jacobi): NOT VIABLE on cubic chi=17 - it HANGS on step 4, the first
fully-saturated chi=17 step (gesvdj non-convergence on the degree-6 bond matrices; GPU at 100%
with no progress for >10 min). Early steps were no faster than gram64 anyway (step 3 gates 28.8s
vs gram64 24.3s). So gram64 is the fastest RELIABLE path; jacobi is out.
