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

One card, one source, χ=20, 40 steps. Four warm starts at different source positions
(mixed precision), then the same four in double precision (`main_pauli_sweep_rect21x21_f64`).
Logs `normbp/21x21_1gpu_chi20_warm_c*.log` and `*_f64_c*.log`.

Round count spikes indicate the BP is struggling; "mean n jump" is when the PAULI_NLOC
mean crosses 0.1 (a filled map is settling).

| source | mixed: round-count spike | mixed: mean n jump | FP64: round-count spike | FP64: mean n jump |
|---|---|---|---|---|
| (10,10) center | steps 24–28, hits **100** (steps 27, 28) | **none** in 60 steps (mean ≤ 10⁻¹⁶) | steps 24–28, hits **100** (steps 27, 28) | **none** in 40 steps |
| (5,5) | step 27 (43 rds), 29 (77 rds), 33 (100 rds, limit) | step 36–37 (0.16 → 0.39) | step 27 (43 rds), 29 (78 rds), 33 (100 rds) | step 36–37 (0.16 → 0.39) |
| (5,10) | step 28 (42 rds), 29 (56 rds), 33 (53 rds) | step 30 (5×10⁻⁷ → 2×10⁻³) | step 28 (42 rds), 29 (56 rds), 33 (53 rds) | step 30 (same) |
| (2,2) | gradual rise to step 25–26, then drops | step 30 (0.21 → 0.58) | gradual rise, same pattern | step 30 (0.21 → 0.58) — **bit-for-bit** |

**FP64 and mixed agree perfectly:** same round count at every step, same mean n to 3 digits,
same jump steps. Single precision, underflow in the far tail, and the normalization guard are
all ruled out.

**The C4-symmetric center never transitions.** At (10,10) the BP round count hits 100 at steps
27 and 28 (the maximum), then drops immediately to 12–17 for the remaining steps: the BP
struggles, finds no better answer, and stays on the blob solution for all 60 (mixed) or 40
(FP64) steps. The mean stays at ~10⁻¹⁸. Every off-centre source eventually transitions to
the filled map; the symmetric source does not.

**Trend: closer to the corner → earlier mean-n jump** (2,2) and (5,10) both jump at step 30;
(5,5) spikes round count at 27 but its mean only jumps at 36–37; (10,10) never. The (10,10)
result makes "distance to corner" too simple: C4 symmetry of the state is the protecting factor.

What remains open: why the BP's own answer changes on this lattice size (diagonal-only messages,
loop closure, or the bond-weight conditioning at the frontier — no test yet distinguishes these);
whether the blob or the filled map is physically closer to the true n(v,t).

## For the paper

C(t) carries accuracy and performance. n(v,t) is trustworthy before the first jump
(single-source maps, early two-source maps). The seismic runs used few cycles and small χ.
The bound n(centre) ≥ C² reads n(v,t) and is only as good as the map.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
