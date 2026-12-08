# 21×21 on three cards, two sources; the norm BP for n(v,t) has several solutions (2026-12-04/05)

Night of 4–5 December. Follows `NOTES_20261204_kstrip_results.md`. Logs and plots:
`logs/repro_fixed/kstrip/21x21_*`, `logs/repro_fixed/normbp/`. Scripts:
`scripts/plot_21x21_two_centres.py`, `logs/repro_fixed/kstrip/run_21x21.sh`.

## Set-up (Paolo's idea)

21×21 lattice (441 qubits), two mirror-image sources at (5,5) and (15,15) (sites 111 and
331, 1-based; "symmetry is beauty"), `--svd=gram64 --qr=cholesky64 --streams=2`, C(t) and
n(v,t) every step, 40 steps. Three cards: cuts 7,13 (rows 0–7, 7–13, 13–20). Two cards:
cut 11 (rows 0–11, 11–20).

- Initial operator Z_a·Z_b. Each strip puts the Z selector at its own centre, so C(t) is the
  autocorrelation of the pair, C_ab. It is positive (product of two alternating curves).
  Two centres in one strip would use only the first (not supported yet).
- **χ=58 runs on three cards and does not fit on two** ("out of memory" at start-up on two
  cards); memory estimate: 61 on three cards, 55 on two.
- Per-strip warm-up BP, C(t) product and profile now run on all strips at once
  (`strips.hpp`; output unchanged).

## C(t): solid

- Three cards against two: max |ΔC| = 3e-6 at χ=40 and at χ=50, 40 steps.
- Product rule: C_ab = C_a·C_b to 3e-7 through step 6; the difference then grows smoothly to
  0.35% at step 40 (χ=40). No jump anywhere. C_a and C_b (mirror images) agree to 3e-6 at
  step 1 and drift to 0.5% by step 40: the mirror symmetry is approximate (gate order).
- χ=58: plateau at steps 16–21 with a tiny rise at 19–20. One source alone at χ=58 shows the
  same plateau (0.1688 → 0.1690 → 0.1690), so it is single-wave physics (C_ab = C_a²).
- BP for C(t): at most 33–40 rounds at χ=40; one spike of 59 rounds at χ=50 (step 24) and
  one of 98 rounds at χ=58 (step 18) with two sources. One source alone at χ=58: 17 rounds
  at step 18, max 32. Paolo: "C(t) is solid like a German tank".

## Time (three cards, two sources, both observables)

| χ | 40 steps | gates at saturation | note |
|---|---|---|---|
| 40 | 19 min | 17 s/step | norm BP 12–15 s/step while it behaves |
| 50 | 51 min | 27 s/step | |
| 58 | about 100 min | 37 s/step | norm BP 50–340 s/step from step 20 |

Two cards: 30 min (χ=40), 72 min (χ=50). The norm BP costs more than the gates at χ=58 even
when it converges in 13 rounds: it still stores χ×χ messages. Candidate for optimization.

## n(v,t): the norm BP stops being trustworthy

Maps classified per step ('.' two blobs, 'U' band through the upper right, 'L' band through
the lower left, 'B' both):

    χ=40, three cards   ......................................UU
    χ=40, two cards     .......................UUBBU.UU..UBBBBBB
    χ=50, three cards   .......................L.........UUUUUBB
    χ=50, two cards     ..................U..BBBBB..UUUUBBBBBBBB
    χ=58, three cards   ...................U.BLLL.....UUUUUUUUU

- Same state (C(t) equal to 3e-6), different maps: from the first jump the two layouts give
  different n(v,t), by up to 0.98 at single sites. The BP usually converges, to a different
  answer; it returns to "two blobs" and leaves again.
- U and L are mirror images of each other: the BP picks a side.
- First jump: step 39 / 24 / 20 on three cards at χ = 40 / 50 / 58; step 24 / 19 on two cards
  at χ = 40 / 50. (Paolo's bet "earlier at higher χ": true for two sources.)
- Before the first jump the map near each source matches the single-source 11×11 run at the
  same χ to three digits.
- Signs a run can check on itself: round count jumps; map changes discontinuously while C(t)
  and the gate time are smooth; mirror symmetry breaks; two layouts disagree.

## It is NOT the two waves touching (tests of Paolo's and my hypothesis)

| test (three cards) | result |
|---|---|
| one source at (5,5), χ=40, with n(v,t) | same failure at the same step 39; rounds identical to the two-source run through step 38; n = 0.93 at (5,15), ten sites from the source |
| two sources closer, (6,6) and (14,14), χ=40 | no jump in 40 steps, rounds 6–24, midpoint weight 0.10 (five times the bridge of the original run) |
| 11×11, one card, χ=30, sources (3,3),(7,7) and (4,4),(6,6) | no jump, symmetric to 2%, midpoint 0.5–0.7 |
| one source, 21×21, χ=20, 60 steps (fast reproducer, 15 min) | calm to step 27; rounds 35–200 during steps 28–38; then calm again, but the map stays "filled" (n ≈ 0.9 over a disc of radius about 10, larger than at the source) |
| one source, 21×21, χ=30, 60 steps | one jump at step 45 |

So one wave on a large lattice is enough, and strong overlap of two waves is harmless.
With one source the first jump is at step 28 / 45 / 39 for χ = 20 / 30 / 40: not monotone.

## Reading (hypothesis, not established)

The norm BP keeps only the diagonal of its χ×χ messages and uses the element-wise square of
the tensors. From some step on it has at least two self-consistent answers for the same
state: "blob" (continuous in time from the exact initial state, same in every layout) and
"filled". Which one is closer to the true n(v,t) of the state is NOT known: every run uses
the same BP. Open candidates for the mechanism: (a) the diagonal restriction; (b) bonds at
the front of the wave whose small weights make the far field ill-conditioned (the site
tensors are stored divided by the bond weights); (c) loops.

## Plan approved by Paolo (4 Dec, late)

On the fast reproducer (one source, 21×21, χ=20):
1. Does the starting point decide the answer (start the BP from scratch at each step)?
2. Does damping keep it on one branch?
3. How far from diagonal are the true χ×χ messages near the place where the map changes?
4. Where do the first bad messages appear? (At χ=20, step 28: 131 sites change by more than
   0.1 in one step, rows 3–15, columns 0–12.)
Only if 3 says so: a full χ×χ norm BP as a validation mode at selected steps.
Do not touch the C(t) BP.

## First diagnostics on the reproducer (one source, 21×21, χ=20, 60 steps; 5 Dec, 05:30)

Switches added to `measures.hpp`, off by default: `NV_COLD=1` (norm BP of every step starts
from uniform messages), `NV_DAMP=a` (damped message update). Logs `logs/repro_fixed/normbp/`,
plot `21x21_one_source_norm_bp.png` (`scripts/plot_normbp_reproducer.py`).

| variant | first jump | where the map first changes | mean n at step 40 / 60 |
|---|---|---|---|
| three strips (baseline) | step 28 | rows 3–15, cols 0–12 (below the source) | 0.471 / 0.527 |
| three strips on one card | step 28 | same; output equal to baseline (4e-6) | 0.471 / 0.527 |
| two strips, cut 11 | step 29 | rows 1–8, cols 3–15 (right of the source) | 0.471 / 0.527 |
| cold start every step | step 27 | rows 3–15, cols 0–12 | 0.471 / 0.527 |
| damping 0.5 | step 57 | whole opened region at once | 0.020 / 0.527 |

- Every variant ends on the SAME "filled" map (same mean to three digits at step 60).
- Cold start does not return to the blob map: from step 27 the BP started from scratch goes
  to the filled map by itself. Before step 27 it gives the blob map. So the blob map after
  step 27 is held only by the warm start (and by damping, which delays the jump to step 57).
- Where the map changes first depends on the layout (below the source with cuts 7,13; to the
  right with cut 11); when it changes hardly does (28 against 29); where it ends does not.
- Card placement is irrelevant, as it should be.
- Paolo: "the problem is geometrical". Stopped here at his request; next steps together.

Open, in this order: which map is closer to the true n(v,t) of the state (needs something
other than this BP, e.g. the full χ×χ norm BP or an exact contraction on a small case);
why the BP's own answer changes at step 27 while the state changes smoothly.

## One GPU, no cuts: the same jump (5 Dec, evening; Paolo: "eliminate some variables")

One-card program for the 21×21 added (`-DGRAPH_rect_21x21`, `main_pauli_sweep_rect21x21`;
lattice files generated). `NV_DIAG=1` prints per step the number of norm-BP messages that do
not come from the previous step (their bond changed dimension), where those bonds are, and
the rounds. χ=20, one source at (5,5), 40 steps (`normbp/21x21_1gpu_chi20_{warm,cold}.log`):

| run | first jump | where | mean n at step 40 | note |
|---|---|---|---|---|
| one GPU, warm start (the algorithm) | step 27 | rows 3–15, cols 0–12 | 0.471 | equal to the three-strip run to 1e-5 through step 26 |
| one GPU, cold start (probe) | step 25 | rows 6–15, cols 1–8 | 0.471 | |
| three strips, warm (last night) | step 28 | rows 3–15, cols 0–12 | 0.471 | |
| two strips, warm (last night) | step 29 | rows 1–8, cols 3–15 | 0.471 | |

- **The cuts are innocent.** Without any cut, stub or exchange the map jumps at step 27, in
  the same block of sites as with three strips, and ends on the same map.
- Rounds on one GPU: 15–25 up to step 21, then 27, 29, 31, 38, 30, 16, 43 (step 27), 32, 77,
  ..., 100 (limit, step 33, not converged), then down to 11 by step 40.
- Fresh messages per step on one GPU: about 150 of 840 bonds while the bonds grow (steps
  3–15), 30–80 around step 20, and only 8 at the jump (step 27). So the jump is not driven
  by many fresh messages at the frontier.
- Clarified with Paolo: warm start is the algorithm (measurement messages kept from the
  previous step; reset only on bonds whose dimension changed); cold start is a mathematical
  probe. The gates use their own bond weights and are not affected by any of this.

So what remains is the last of Paolo's three possibilities: a genuine change of the BP
solution on this state at about step 27 (χ=20), independent of cuts, cards and layout.

## Source-position survey and FP64 comparison (5–6 Dec; "eliminate variables")

One card, one source, χ=20, warm start. Four positions in mixed precision (40 steps each,
except (10,10) which ran 60 steps), then the same four in double precision (40 steps).
Logs `normbp/21x21_1gpu_chi20_warm_c*.log` and `*_f64_c*.log`. Mean of the n(v,t) map
= (sum of all 441 site values) / 441 measured directly from PAULI_NLOC.

| source | mixed: mean jump step | mixed: mean before → after | FP64: jump step | FP64: mean diff vs mixed |
|---|---|---|---|---|
| (10,10) center | **step 25** (0.028 → 0.089), big at step 28 (0.14 → 0.40) | — | step 25 (same) | identical to 3 digits |
| (5,5) | step 27 (0.026 → 0.205) | — | step 27 (0.026 → 0.205) | identical |
| (5,10) | step 28 (0.025 → 0.225) | — | step 28 (0.025 → 0.225) | identical |
| (2,2) corner | step 30 (0.019 → 0.270) | — | step 30 (0.019 → 0.270) | bit-for-bit |

**FP64 and mixed agree perfectly:** same round counts at every step, same mean n to 3 digits,
same jump steps. Single precision, underflow in the far tail, and the normalization guard are
all ruled out as causes.

**Trend: more central source → earlier jump.** (10,10) is first (step 25); the corner (2,2)
is last (step 30). The C4-symmetric center has the most open space in all four directions, so
the BP finds the filled solution easiest and earliest. The corner source is hemmed in and
transitions latest.

After the jump all runs reach a "filled" map with mean ~0.5–0.8 at step 40 and all use the
same round counts; the BP is settled. The blob solution is held only by the warm start, as
already established with one source at (5,5).

## Mechanism: chi growth as the anchor (6 Dec) — WITHDRAWN, see the correction at the end

The diagonal approximation is NOT the cause. For our diagonal ψ state (chi-vector
representation), the full chi×chi norm BP message M[i,j] factors as ψ[i]×ψ[j]×∏_bonds M[i,j]
at every update step (elementwise in (i,j)). If messages start diagonal (M[i,j]=0 for i≠j),
they stay diagonal: the diagonal approximation is self-consistent and exact for our state.

The cause is the **loopy graph** (every 1×1 square of the 2D lattice is a loop), combined
with the warm start losing its anchor when chi growth stops.

Evidence: chi statistics at the jump step, from two runs with different chi_max.

| run | mean chi peaks | jump step | gap |
|---|---|---|---|
| chi=20 one GPU, source (10,10) | step 25 (12.18) | step 25 | 0 steps |
| chi=20 three strips, source (5,5) | step 26 (9.23) | step 28 | 2 steps |
| chi=30 three strips, source (5,5) | step 34 (14.27) | step 45 | ~11 steps |

Pattern: **larger chi_max → chi grows longer → jump is delayed**. At chi=20, the BP
loses its anchor at almost the exact step the mean chi peaks. At chi=30, the warm start
has some extra inertia (~11 steps) beyond the plateau before it switches.

Mechanism: while fresh bonds are entering the opened region and existing bonds are gaining
dimension, the previous step's messages are informative and the BP stays on the blob
(the physically correct propagating solution). Once the chi distribution stabilises, the
warm start provides no drive, the BP equations on the loopy lattice relax to the filled
fixed point. The filled solution is a stable fixed point of the BP equations on this graph
regardless of the state; the chi growth is what keeps the BP anchored to the blob.

**Practical consequence for the paper:** n(v,t) is trustworthy while the mean chi is
actively growing. The seismic runs used few steps and small chi — they stay in the growing
phase. For longer runs, the jump step is predictable from the CHISTAT output: watch for
the mean chi plateau.

## Summary of findings (6 Dec 2026) — findings 1 and 3 WITHDRAWN, see the correction below

Three results, all from the 21×21 one-card warm-start reproducer (chi=20 and chi=30),
source-position survey (mixed and FP64), and chi-statistics analysis.

**1. Chi_max saturation and wave steady speed govern BP anchor loss.**
Bonds near the source saturate at chi_max first; the saturation front then propagates
outward. The mean chi rises while the saturation front spreads faster than new chi=1
bonds open at the frontier. The plateau occurs when both rates balance — the wave has
reached its steady propagation speed with a fully saturated interior. After the plateau
the frontier opens new chi=1 bonds faster than the saturation front can keep up, so the
mean chi decreases slightly (observed in CHISTAT: 12.18 → 12.17 → 12.12 for chi=20).

The norm BP stays on the physically correct blob solution while the chi distribution is
still changing (before the plateau). Once the chi distribution reaches its steady
travelling-wave shape the warm start no longer provides a drive and the BP finds the
wrong (filled) fixed point.

| chi_max | mean chi plateau | BP jump step | n(v,t) trustworthy through |
|---|---|---|---|
| 20 | step 25 | step 25–28 | ~25 steps |
| 30 | step 34 | step 45 | ~34 steps |
| 58 (21×21, 3 cards) | ~step 65 (estimated) | ~step 80 | ~65 steps |

Practical rule: **n(v,t) is trustworthy while CHISTAT mean chi is rising.**
Larger chi_max = longer time to saturate the interior = later plateau = later jump.

**2. BP convergence is not a function of precision.**
Double precision (FP64) gives bit-identical jump steps, round counts, and map shapes
compared to mixed precision (FP32 state/FP64 SVD). The error is structural — a property
of the BP equations on the loopy 2D lattice graph — not numerical. The diagonal-only
message approximation is also exact for our diagonal ψ state: off-diagonal entries
would be zero at every step, so a full chi×chi BP would give the same result.

**3. Source geometry (self-interference with the boundary) affects the jump step far less
than chi.**
The jump step varies by only 5 steps across source positions at fixed chi=20:
(10,10) center at step 25, (5,5) at step 27, (2,2) corner at step 30. The boundary
reflections from (5,5) reaching the upper-left corner add at most 2 steps.
In contrast, raising chi from 20 to 30 delays the jump by ~20 steps. Chi is the
dominant variable; source geometry is a small perturbation.

## CORRECTION (6 Dec, evening): chi does not set the jump step

Findings 1 and 3 above are withdrawn as written. Finding 2 (precision) stands.
New runs, 21×21 on three cards, one source, mixed-precision SVD/QR, 2 lanes:
`21x21_k3_chi60_c10_10.log` (80 steps), `21x21_k3_chi60_c5_5.log`,
`21x21_k3_chi{20,30}_{c5_5,c10_10}_ct.log` (60 steps, with C(t)).
Figure: `logs/repro_fixed/normbp/21x21_ct_and_norm_bp_vs_chi.png`
(`scripts/plot_normbp_ct_vs_chi.py`).

Step where the mean of the n(v,t) map jumps:

| source | χ=20 | χ=30 | χ=60 |
|---|---|---|---|
| (5,5)   | 28 | 45 | 28 |
| (10,10) | 28 (one card: 25) | 37 | 26 (excursions at 18 and 23–24) |

- The prediction for the largest χ (plateau ~65, jump ~80) failed: χ=60 jumps at the same
  step as χ=20, for both sources.
- χ=30 is later for both sources, and the (5,5) run repeats to the step (45 in the 5 Dec
  run and in the rerun). So the delay at χ=30 is real, and not monotonic in χ.
- "n(v,t) is trustworthy while the mean chi is rising" is wrong: at χ=60 the map jumps
  while the mean chi is still rising (38.3 → 39.8 over steps 26–29). The mean chi flattens
  for a while after the jump (χ=60, (10,10): 40.5 over steps 34–41) and then rises again
  (46.2 at step 80): a shoulder, not a plateau.
- Source position: at χ=20 on three cards both sources jump at 28; at χ=30 they differ by
  8 steps. So "geometry matters less than chi" is not a statement we can make either.

C(t) (Paolo: "C(t) has also a different response as a function of the chi"):
- |C(t)| is the same for the two sources to 3 digits at χ=20 and χ=30, and it separates by
  χ from about step 8: at step 30, 0.262 (χ=20), 0.164 (χ=30), 0.120 (χ=60).
- Shape: χ=20 rises from step 12 to 20 and then decays about 2% per step; χ=30 decays,
  with a flat stretch at steps 26–28; χ=60 is flat at steps 16–20 and then decays about
  4% per step.
- C(t) has no jump at the step where n(v,t) jumps, at any χ.
- So the truncated state is different at each χ well before the n(v,t) jump, and the norm
  BP is solved on that state. This is consistent with Paolo's reading. It is not shown
  that a feature of C(t) predicts the jump step: the flat stretch ends at step 20 (χ=20,
  jump 28), 28 (χ=30, jump 37 or 45) and 20 (χ=60, jump 26–28).

Addendum (night of 6 Dec): χ=40 and χ=50, source (10,10), 60 steps
(`21x21_k3_chi{40,50}_c10_10_ct.log`; figure redrawn with five χ).

| source (10,10) | χ=20 | χ=30 | χ=40 | χ=50 | χ=60 |
|---|---|---|---|---|---|
| jump step | 28 | 37 | 31–32 | 29 | 26 |
| \|C\| at step 30 | 0.264 | 0.166 | 0.080 | 0.100 | 0.120 |
| \|C\| at step 60 | 0.138 | 0.092 | 0.0316 | 0.0318 | 0.0387 |

- From χ=30 up the jump comes earlier as χ grows (37, 31–32, 29, 26); χ=20 does not
  follow (28). At χ=40 the jump is spread over steps 31–37 instead of one step.
- |C(t)| on 21×21 is not converged in χ at late steps and not monotonic: at step 30 the
  order is χ=20 > 30 > 60 > 50 > 40. χ=40 and 50 agree at step 60 (0.0316, 0.0318);
  χ=60 is 20% above them. There is no double-precision reference at these χ.

Memory: χ=60 is the largest that fits 21×21 on three cards with these options (33.5 of
34.3 GB per card); 61 fails at the first gate and 62 at start (`*_OOM.log`).

## Definition of the jump, and a KS version (8 Dec; Paolo: "a poor man KS")

n(v,t) is a probability (a Pauli string drawn with weight c_P² acts on v). Mean over
sites n̄(t). In the 13 runs on 21×21:

| detector | before the jump (largest in any run) | at the jump |
|---|---|---|
| \|n̄(t) − n̄(t−1)\| | 0.0053 | 0.06 – 0.47 |
| KS distance between the maps of steps t and t−1, from step 12 | 0.077 (decreasing 0.07 → 0.02) | 0.13 – 0.57 (0.17 or more within the 4 steps of the jump) |

- Jump = first step with |Δn̄| > 0.05 (ten times the largest normal change).
- The KS distance marks the same steps. It is not usable in the first ~10 steps, where it
  is 0.1–0.3 because the wave is reaching new sites (many sites leave zero). It is at
  least 3.4 times its value one step earlier at every jump.
- χ=40, source (10,10): the jump is spread over steps 31–37; KS 0.13, 0.17, 0.17.

## What the jump is not about; the jump needs loops (8 Dec, Paolo's observations)

Paolo's points: (1) the map is inside the light cone before and after the jump, so no
causality rule can prevent it; (2) the diamond of the wave is lost in one step and the
weight then spreads over the cone; (3) it is a breakdown of the BP assumption, since
precision, χ, cuts, source position, symmetry, initialisation and damping do not prevent
it; (4) first long run with neither self nor boundary interference.

Checked on the logs:

| source (one card, χ=20) | (10,10) | (5,10) | (5,5) | (2,2) |
|---|---|---|---|---|
| edges touched before the jump | none | 1 | 2 | 2 |
| sites with n > 1e-3 one step before | 157 | 147 | 137 | 81 |
| reach of the wave (hops) one step before | 9 | 9 | 9 | 9 |
| jump step | 25 | 28 | 27 | 30 |

- Reach one step before the jump: 9 at χ=20 (all positions), 10 at χ=30, 11–12 at χ=40–60.
  It is already reached around step 20: the front stops, C_χ(t) stalls, the map jumps
  6–10 steps later.
- Across the jump the reach goes from 9 to 13–15 in one step; the weight beyond the light
  cone (distance > t) is below 1e-31 before and after.

Paolo's hypothesis (back-wave): every site returns a little; over a long path the returns
add up; on a chain they come back the way they went (BP exact), with loops they come back
another way. Test: one-strip programs `main_split_rect{1,2,3,5}x41_k1` (generator now
allows any height without cuts), source in the middle, 80 steps
(`ladder_{ny}x41_chi{chi}.log`).

| lattice | χ | largest change of the mean in one step | jump |
|---|---|---|---|
| chain 1×41 | 2, 3, 4, 8, 20 | 0.013–0.015 | none in 80 steps |
| ladder 2×41 | 20 | 0.16 (step 27), 0.20 (step 40) | 27, again 40, 50, 78 |
| 3×41 | 20 | 0.19 | 36 |
| 5×41 | 20 | 0.48 | 53 |

- Chain: n̄ grows 0.0115 per step, smoothly, to both ends (reach 20 at step 40). At χ=2
  every bond is saturated and the wave is slow (reach 5 at step 20): still no jump.
- Ladder: n̄ flat at 0.083 for steps 22–26, then 0.247 at step 27. Three rows: n̄ falls
  from 0.092 (step 20) to 0.049 (step 35), then 0.238, 0.407.
- So truncation alone does not give the jump; loops are necessary; one row of loops is
  enough. Consistent with the hypothesis, not a proof of the mechanism.

## The length of the loop decides (8 Dec, Paolo: "of a hex you have a distance of 6 hops")

`--rungs=K` (new, one strip): only the vertical bonds of the columns that are multiples of
K are kept; the others get dimension 1, are never fired and are skipped by the BPs. On the
ladder the shortest loop then has 2K+2 bonds. 2×41, χ=20, 80 steps, source (1,20)
(`ladder_2x41_chi20_rungs{K}.log`).

| rungs kept | shortest loop | largest change of the mean in one step | jump | mean at 20 / 40 / 80 |
|---|---|---|---|---|
| every one | 4 | 0.16 (27), 0.20 (40) | 27, 40 | 0.082 / 0.486 / 0.597 |
| every 2nd | 6 | 0.006 | none | 0.054 / 0.059 / 0.049 |
| every 3rd | 8 | 0.006 | none | 0.072 / 0.060 / 0.060 |
| every 5th | 12 | 0.005 | none | 0.068 / 0.053 / 0.050 |
| every 10th | 22 | 0.005 | none | 0.073 / 0.067 / 0.063 |
| one rung | no loop | 0.007 | none | 0.117 / 0.232 / 0.393 |

- Only the 4-bond loops (plaquettes) give the jump. With loops of 6 bonds or more the
  mean stays flat near 0.05–0.07 for 80 steps: the wave stalls (truncation at χ=20) but
  the estimate does not jump. So "stall" and "jump" are separable: the stall is the
  truncation, the jump needs plaquettes.
- With one rung (a tree) the mean grows linearly, as on the chain.
- Prediction: hexagonal (loop 6) and heavy-hex (loop 12) lattices should not show the
  jump on these time scales. Not tested on those lattices.
- Caveat: removing rungs also weakens the coupling between the two legs; the comparison
  is not at equal connectivity.
- Width: jump at 27 (2 rows), 36 (3 rows), 53 (5 rows), 25–30 (21 rows): not monotonic.

## For the paper

C(t) carries accuracy and performance. n(v,t) on 21×21 is trustworthy for about 25 steps;
after that the norm BP can leave the right solution, at a step that depends on χ in a
non-monotonic way (26–45 in our runs) and not on precision or on the cuts. There is no
tested stopping rule yet. The seismic runs use 3 steps and are unaffected. The bound
n(centre) ≥ C² reads n(v,t) and is only as good as the map before the jump.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
