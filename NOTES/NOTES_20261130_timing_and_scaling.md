# Timing of a Step, Bond-Dimension Fill, and What a Third GPU Buys (2026-11-30)

*Paolo and Dario's son. Working record of the session of 2026-11-29/30. Experiments are
still running (see the end); numbers marked "so far" will be completed.*

> **How to use this note.** It is a record, kept on purpose, and it is not front-page
> material. The story to show is **scaling on a single node** (1 → 2 → 3 GPUs). The
> comparison with the MI355 logs is recorded here as measured numbers with their caveats
> (different model, cutoff and build date); it is not to be worded as a ranking of cards
> and does not go into a README, an abstract, a headline figure or paper text.

## 1. What a 2GPU step costs, by phase

The 2GPU programs now print two lines per step (generator and generated sources,
2026-11-29): `TIME` (wall time by phase) and `CHISTAT` (bond dimension carried: min,
mean, max, 4th-power mean, over all bonds of both halves, stubs included).

| phase | what it is | used for |
|-------|------------|----------|
| `gates` | Trotter gates, cut-row syncs, kick, ghost update | everything |
| `bp_diag` | BP run separately on each half (`bp0`/`bp1` on the STEP line) | nothing (diagnostic) |
| `bp_il` | norm BP: warm-up per half + interleaved BP across the cut | n(v,t) |
| `ct_bp` | center-aware BP across the cut | C(t) |
| `measure` | C(t) product, Pauli profile, printing | n(v,t), n_loc, C(t) |

The `t` on the STEP line is `gates + bp_diag`. It is "gates + one C(t)-type BP", the
same kind of work as `trotter + bp` in the Ising program's log, but the BP inside it is
the per-half diagnostic one; the BP that gives the reported C(t) is `ct_bp`.

11×11, χ=70, 2GPU, final run (`logs/repro_fixed/2gpu_chi70_s40_final.log`, 40 steps,
finished 2026-11-30 05:54 UTC), mean of steps 26–40, seconds per step:

| gates | ct_bp | bp_diag | bp_il | measure | total |
|-------|-------|---------|-------|---------|-------|
| 377 | 36 | 98 | 274 | 167 | 952 |

Sums over the 40 steps: gates 3.23 h, ct_bp 0.24 h, bp_diag 0.87 h, bp_il 2.48 h,
measure 1.48 h, total 8.29 h.

- C(t) is cheap: 35 s on top of 377 s of gates.
- n(v,t) is not: norm BP + profile ≈ 450 s per step, more than the gates.
- `bp_diag` (100 s per step) is redundant now that `ct_bp` exists. To do: remove it, and
  add an option to skip C(t) in seismic runs (36 centers: `ct_bp` runs its 200
  iterations without converging, and C(t) is not used there).
- The final run reproduces the first χ=70 run (binary from before the cut-row sync fix):
  all 160 output lines (40 steps of PAULI_NL, PAULI_NLOC, FMEAN, C_NL) are identical
  character for character.

## 2. BP convergence: the kick helps convergence, the split helps speed

BP sweeps per step, steps 21–40:

| run | median | largest |
|-----|--------|---------|
| Ising, MI355 log, χ=50 | 22 | 100 (limit) |
| Ising, MI355 log, χ=70 | 20 | 100 (limit) |
| kick, 1GPU, χ=40 / 50 / 60 | 24 / 18 / 19 | 35 / 31 / 27 |
| kick, 2GPU `ct_bp`, χ=40 / 50 / 60 / 70 | 24 / 22 / 22 / 22 | 37 / 143 / 46 / 51 |

- Typical counts are about 20 everywhere. The Ising runs have steps that hit the sweep
  limit; the kick model on one GPU never needs more than 35. The split does not reduce
  the count (it has a few longer steps; the 143 at χ=50 is near the step where 1GPU and
  2GPU C(t) differ most, 0.5%).
- Per sweep the split is faster: about 1.6 s per `ct_bp` iteration at χ=70 (two halves
  at once) against about 3.4 s per sweep in the MI355 χ=70 log.
- Our `ct_bp` and norm BP reached their tolerance (1e-5) at every step of the χ=50, 60,
  70 runs.

## 3. The lattice fills faster in the kick model, and the gate time follows the fill

11×11, χ=70. "Work fraction" = mean of χ⁴ over bonds relative to all bonds at 70
(`CHISTAT rms4`).

| step | ours χ min / mean | work fraction | ours gates | MI355 log χ min | MI355 log gates |
|------|-------------------|---------------|------------|-----------------|-----------------|
| 5 | 1 / 23 | 0.18 | 49 s | 1 | 10 s |
| 10 | 5 / 52 | 0.58 | 217 s | 1 | 96 s |
| 16 | 22 / 67 | 0.90 | 347 s | 1 | 253 s |
| 26–38 | 52 / 69.5 | 0.98 | 377 s | 12 → 70 | 456 → 494 s |

- Our gate time divided by the work fraction is 370–390 s at every step from 9 on: the
  gate cost is the amount of bond dimension carried.
- In the Ising run (cutoff 1e-11) the smallest bond stays at 1 until layer 17 and the
  lattice is full only at layer 36. So the early steps compare different amounts of
  work; the saturated steps are the like-for-like ones.
- Our "min 52" in steady state includes the stub bonds of the split.

## 4. Record: step by step against the MI355 log, 11×11, χ=70

MI355 log: `logs/mi355x_20260519/11x11_chi070_n70.log`, Ising program, J=−1, h=−1,
cutoff 1e-11, Householder QR, build of May 2026; columns `trotter` and `bp + Cfn`.
Ours: kick model, cutoff 1e-3, two MI100 with the 2GPU split, build of 2026-11-29.
Seconds per step. Figure: `logs/repro_fixed/gate_bp_mi355_chi70.png`
(`scripts/plot_gate_bp_mi355.py`).

| step | MI355 χ | MI355 gates | MI355 BP + C(t) | ours χ min / mean | ours gates | ours ct_bp | ours bp_diag | ours bp_il | ours measure |
|------|---------|-------------|-----------------|-------------------|------------|------------|--------------|------------|--------------|
| 1 | 1–70 | 0 | 0 | 1 / 1 | 1 | 0 | 0 | 0 | 0 |
| 2 | 1–70 | 0 | 0 | 1 / 4 | 0 | 0 | 0 | 0 | 0 |
| 3 | 1–70 | 0 | 0 | 1 / 10 | 3 | 0 | 2 | 5 | 3 |
| 4 | 1–70 | 2 | 0 | 1 / 16 | 18 | 1 | 7 | 20 | 14 |
| 5 | 1–70 | 10 | 1 | 1 / 23 | 49 | 2 | 14 | 43 | 29 |
| 6 | 1–70 | 25 | 2 | 1 / 29 | 79 | 3 | 21 | 74 | 45 |
| 7 | 1–70 | 38 | 4 | 1 / 36 | 113 | 5 | 31 | 107 | 62 |
| 8 | 1–70 | 54 | 5 | 2 / 42 | 150 | 5 | 38 | 137 | 82 |
| 9 | 1–70 | 75 | 7 | 5 / 47 | 185 | 8 | 91 | 183 | 96 |
| 10 | 1–70 | 96 | 9 | 5 / 52 | 217 | 10 | 57 | 217 | 113 |
| 11 | 1–70 | 121 | 13 | 9 / 55 | 247 | 10 | 62 | 236 | 127 |
| 12 | 1–70 | 146 | 16 | 10 / 59 | 272 | 16 | 173 | 260 | 140 |
| 13 | 1–70 | 168 | 19 | 13 / 62 | 300 | 13 | 86 | 262 | 147 |
| 14 | 1–70 | 198 | 23 | 15 / 64 | 320 | 16 | 78 | 255 | 154 |
| 15 | 1–70 | 232 | 31 | 18 / 66 | 337 | 31 | 88 | 258 | 158 |
| 16 | 1–70 | 253 | 34 | 22 / 67 | 347 | 16 | 78 | 264 | 161 |
| 17 | 1–70 | 284 | 32 | 26 / 67 | 356 | 20 | 108 | 271 | 163 |
| 18 | 2–70 | 319 | 39 | 30 / 68 | 363 | 17 | 79 | 261 | 164 |
| 19 | 2–70 | 337 | 35 | 34 / 69 | 367 | 17 | 79 | 262 | 167 |
| 20 | 2–70 | 355 | 41 | 36 / 69 | 371 | 17 | 82 | 271 | 166 |
| 21 | 5–70 | 382 | 70 | 37 / 69 | 374 | 19 | 128 | 264 | 169 |
| 22 | 5–70 | 401 | 44 | 40 / 69 | 375 | 19 | 80 | 270 | 165 |
| 23 | 6–70 | 414 | 131 | 43 / 69 | 375 | 21 | 86 | 281 | 167 |
| 24 | 6–70 | 428 | 98 | 45 / 69 | 375 | 23 | 83 | 298 | 167 |
| 25 | 10–70 | 446 | 111 | 46 / 69 | 376 | 32 | 104 | 304 | 165 |
| 26 | 12–70 | 456 | 68 | 48 / 69 | 376 | 27 | 86 | 309 | 166 |
| 27 | 16–70 | 462 | 95 | 50 / 69 | 376 | 23 | 83 | 310 | 166 |
| 28 | 16–70 | 472 | 70 | 51 / 69 | 377 | 68 | 208 | 304 | 166 |
| 29 | 21–70 | 481 | 356 | 52 / 69 | 377 | 29 | 90 | 298 | 168 |
| 30 | 26–70 | 482 | 77 | 52 / 70 | 377 | 32 | 89 | 287 | 167 |
| 31 | 26–70 | 484 | 356 | 52 / 70 | 377 | 21 | 85 | 287 | 168 |
| 32 | 27–70 | 487 | 60 | 52 / 70 | 377 | 68 | 100 | 275 | 166 |
| 33 | 42–70 | 489 | 170 | 52 / 70 | 377 | 24 | 87 | 270 | 166 |
| 34 | 56–70 | 490 | 301 | 52 / 70 | 377 | 29 | 88 | 264 | 166 |
| 35 | 60–70 | 491 | 63 | 52 / 70 | 377 | 28 | 87 | 258 | 168 |
| 36 | 70–70 | 492 | 67 | 52 / 70 | 376 | 37 | 98 | 253 | 168 |
| 37 | 70–70 | 494 | 74 | 52 / 70 | 376 | 36 | 92 | 253 | 168 |

Sums over steps 1–37: MI355 log gates 2.94 h, BP + C(t) 0.70 h; ours gates 2.91 h,
ct_bp 0.21 h. Steady state: 494 s (MI355 log, layer 37) and 377 s (ours) of gates.

Cross-checks on one MI100 (`phase10.sh`), same Ising program built from today's
sources, 11×11, cutoff 1e-11:
- χ=50: 1.39 h for 36 layers (MI355 log 1.02 h); steady-state gates 169 s (154 s).
- χ=60: 2.60 h for 36 layers; at saturation gates 294 s, BP 154 s, C(t) product 26 s
  (no MI355 log at χ=60).
- Kick model 1GPU at χ=50 with cutoff 1e-11 in place of 1e-3 (`1gpu_chi50_s40_cutoff1e-11.log`):
  the cutoff matters only while the lattice fills (step 5: 227 s against 44 s; step 10:
  276 s against 182 s). From step 20 on the step time is the same (steady state 296 s
  against 293 s). Over 40 steps: 2.89 h against 2.53 h (+14%). C(t) changes by at most
  0.6% (step 40: 0.06028 against 0.06067), sign correct at every step, at most 42 BP
  sweeps. So the cutoff does not change the saturated-step comparison; it shifts work
  into the early steps.

Reading, for ourselves: at χ=50 the same program takes about 10% longer per gate step
on one MI100 than in the MI355 log; the split gains 1.65–1.77 on one MI100 at every χ;
the χ=70 numbers above are consistent with those two facts. Caveats: the models differ
(the kick model fills the lattice faster and its BP converges more easily), the cutoffs
differ, the MI355 logs are from the May build, and a 11×11 lattice does not use the
memory of the larger card.

## 5. Scaling on one node (the part to show)

Gates + per-half BP per step, mean of steps 26–40 (`ct_and_time.png`):

| χ | 1GPU | 2GPU | 1GPU / 2GPU |
|---|------|------|-------------|
| 10 | 10.4 s | 6.1 s | 1.71 |
| 20 | 49.5 s | 28.0 s | 1.77 |
| 30 | 110 s | 62.5 s | 1.75 |
| 40 | 180 s | 106 s | 1.69 |
| 50 | 293 s | 176 s | 1.66 |
| 60 | 510 s | 309 s | 1.65 |
| 70 | does not fit | 475 s | |

With identical physics: C(t) of 1GPU and 2GPU differ by at most 0.48% (χ=50) and 0.14%
or less at the other χ, over 40 steps.

## 6. What a third GPU buys (ball park, memory only)

Estimator of `gen_rect_2gpu_split.py --mem-estimate`, scaled by 0.89 to match the
measured use of the χ=70 run (about 20 GB per card, estimate 22.6 GB); 32 GB cards.
A strip's memory is dominated by its 4-leg sites × χ⁴.

Largest χ on 11×11:

| layout | 4-leg sites per GPU | largest χ |
|--------|---------------------|-----------|
| 1GPU | 81 | about 67 |
| 2GPU, cut at row 5 | 45 | about 79 |
| 3 strips, cuts at rows 3 and 7 (odd cut rows, as today) | 27 / 45 / 27 | about 80 |
| 3 strips, cuts at rows 4 and 7 (needs an even cut row) | 36 / 36 / 27 | about 84 |

Largest lattice at χ=70 with three strips: about 11×24 (264 qubits), 13×18 (234),
15×15 (225); the uncalibrated estimate gives 10–15% fewer rows (15×13). Two GPUs at
χ=70: about 11×17 (187) or 15×11 (165). Today: 11×11 (121).

So a third GPU is the way to a larger lattice (roughly in proportion to the number of
cards), not to a larger χ (memory grows as χ⁴). A square 15×15 at χ=70 is the natural
3-GPU target. A true three-strip split does not exist yet: the present "3-GPU" program
is two halves plus a third card for the boundary BP. The middle strip (a cut on both
sides) is new code, and it is the same generalisation as the unequal halves needed for
32×32 (checklist item H1).

### Outlook: a node with more and larger cards (Paolo, 2026-11-30)

The split is not specific to the MI100. On a node with eight large-memory cards the same
k-strip scheme applies, with the code as it is now (QR race fixed, chi-vector BP, C(t)
across cuts, the self-checks). Two scalings, both from the memory rule "4-leg sites × χ⁴":
- more memory per card raises χ only as the fourth root (9× the memory ≈ 1.7× the χ);
- more cards raise the lattice size about in proportion (k strips ≈ k times the rows).
So such a node is mainly a way to much larger lattices at fixed χ, and the per-step time
then becomes the limit, since the gate time grows with the number of sites per card.
Not measured; needs the k-strip generator first.

## 6b. One run does not fill a card: two streams on one MI100 (2026-11-30, evening)

Question (Paolo): is the step bound by memory bandwidth, so that two cards win by having
twice the bandwidth? The specs do not support it (the larger card has several times the
bandwidth of two MI100), and the same Ising program at χ=50 runs a gate step only 1.1
times faster in the MI355 log than on one MI100. So neither bandwidth nor raw compute is
the limit.

Test (`logs/repro_fixed/share_test/`): two identical 1GPU runs (11×11, χ=40, 14 steps)
at the same time on ONE MI100, against the solo run.

| | 14 steps | slowdown per step |
|---|---|---|
| solo | 1080 s | |
| two runs sharing the card | 1273 s and 1328 s | 1.09 (step 5) → 1.22 (steps 9–14) |

The card did two runs' work in 1328 s, where one after the other would take 2160 s:
1.63 times the throughput. The two runs give identical output. While both ran the card
drew about 106 W of a 290 W cap (`rocm-smi`: "GPU% 100" only means it is never idle).

Reading: a single stream of gates leaves the card half empty; the step is a sequential
chain of small factorizations. The 2GPU split gains 1.65–1.77 because two chains run at
once, about what two streams on one card give. Consequences:
- **Seismic, today:** baseline and perturbed scans (or several scans) can share a card
  whenever they fit in memory. No code change.
- **One simulation:** the two halves as two streams on one card, or the bonds of one
  colour processed together (batched QR/SVD), should give a similar gain on a single
  card; a large-memory card has room for many streams.
- Not measured yet: more than two streams, χ ≥ 50, and whether streams within a card
  and strips across cards multiply.

Prepared for a session on another node (Paolo is asking for access to an MI355X again):
`scripts/run_timing_session.sh` (Ising program at χ=50/60/70; kick 1GPU at χ=50/60/70;
1/2/4/8 streams on one card at χ=40 and 60; the 2GPU split on two cards at χ=70, and
χ=100 as an option). `make main_ising` builds the Ising program. The 1GPU program now
prints the same `TIME` and `CHISTAT` lines as the 2GPU programs (40-step output at χ=10
unchanged). Results of such a session are a record, not front-page material.

## 6c. One card, two streams: the split's gain is mostly concurrency (2026-11-30, evening)

First experiment of `NOTES_20261130_next_session_plan.md`, done the same evening.
Test program `examples/_onecard_11x11.cpp` (binary `_onecard_11x11`): the generated
2GPU 11×11 program plus two options; the production binary is unchanged.
- `--one-card`: both halves on one physical card, one `hipStream_t` per half (every
  rocBLAS handle of a half is bound to its stream), cut-row exchange as an in-card copy.
- `--one-card-serial`: both halves on one card, default stream (control).
Implementation: three wrappers (`hipSetDevice`, `hipMemcpyPeer`, `rocblas_create_handle`)
mapping logical device → physical device and stream; no other change to the program.

Correctness: χ=10, 40 steps and χ=50, 14 steps, both modes: every output line
(PAULI_NL, PAULI_NLOC, FMEAN, C_NL) identical to the two-card runs.

11×11, χ=50, seconds per step (gates + per-half BP), one MI100 per card
(`logs/repro_fixed/onecard/`, figure `onecard_streams_chi50.png`,
`scripts/plot_onecard_streams.py`):

| step | 1GPU program | split, one card, serial | split, one card, two streams | split, two cards | 1GPU / two streams | 1GPU / two cards |
|------|------|------|------|------|------|------|
| 4 | 21 | 25 | 22 | 17 | 0.95 | 1.22 |
| 5 | 44 | 50 | 40 | 32 | 1.10 | 1.37 |
| 6 | 72 | 81 | 61 | 49 | 1.18 | 1.45 |
| 7 | 102 | 112 | 81 | 67 | 1.26 | 1.52 |
| 8 | 132 | 142 | 101 | 84 | 1.31 | 1.56 |
| 9 | 157 | 175 | 121 | 104 | 1.30 | 1.52 |
| 10 | 182 | 232 | 171 | 150 | 1.06 | 1.22 |
| 11 | 205 | 220 | 148 | 127 | 1.39 | 1.62 |
| 12 | 224 | 278 | 200 | 177 | 1.12 | 1.27 |
| 13 | 242 | 258 | 170 | 150 | 1.42 | 1.62 |
| 14 | 255 | 270 | 177 | 156 | 1.44 | 1.63 |

Sums over steps 1–14: 1643 s, 1850 s, 1300 s, 1119 s.

Reading (step 14): the split run as one chain costs 6% more than the unsplit program
(270 s against 255 s: duplicated cut row, ghost rows, exchanges). Two streams on the same
card bring it to 177 s (1.53 over the serial split, 1.44 over the 1GPU program). A
second card brings it to 156 s (a further 1.13). So of the two-card gain of 1.63, most
is concurrency, available on one card.

Gates alone, steps 11–14: 903 s serial against 566 s on two streams, a factor 1.60 on
one card. The per-half BP is unchanged (124 s against 129 s): in this program it runs
one half after the other. So the two-stream time **can still go lower**: per step it is
about 141 s of gates + 32 s of that BP; with the BP on the streams as well (or removed,
it is the redundant diagnostic) it would be about 160 s or less, against 177 s now and
156 s on two cards. The two-card run has the same sequential BP, so it would drop too;
what then remains between one card and two is the gates: 1.60 from two streams on one
card. Steps 10 and 12 are slow in all three split runs (a long per-half BP), not an
effect of the streams.

Figure to share: `logs/repro_fixed/onecard/onecard_streams_chi50.png`. It shows only
our own runs on MI100 cards (no other hardware). Suggested caption: "11×11 lattice,
χ=50, kick model. The same lattice split in two halves and run as one chain, as two
streams on one GPU, and on two GPUs, against the unsplit one-GPU program. Time per step
= gates + per-half BP. Results are identical in all split runs." 

So: streams add parallelism even though the split adds operations; two cards are streams
plus separate hardware. Applies when both halves fit on one card (about 13 GB at χ=50;
not at χ=70 on an MI100).

## 6d. Lean step and itemized timing (2026-11-30, late; approved by Paolo)

The BPs of a 2GPU step, for the record:

| # | BP | used for | χ=70, s per step |
|---|----|----------|------------------|
| 1 | norm BP, warm-up on each half (≤ 20 sweeps) | n(v,t) | 274 together |
| 2 | norm BP, cut iteration: exchange the boundary messages, one sweep per half, repeat to tolerance | n(v,t) | with 1 |
| 3 | center-aware BP, cut iteration (starts from the gate messages) | C(t) | 36 |
| 4 | C(t)-type BP on each half separately, no exchange | nothing | 98 |

Number 4 was the only C(t) calculation before number 3 existed; its result was not used.
**It is now off by default** (`--bp-diag` turns it back on). Generator and the three
generated programs; binaries rebuilt.
- STEP line: same format, printed after the BPs. `bp0`/`bp1` now report the C(t) BP
  across the cut (iterations / last residual, same for both) and `t` = gates + that BP.
  With `--bp-diag` the old meaning (per-half BP, `t` = gates + per-half BP) applies.
  Logs from before this change have the old meaning: compare times with the `TIME` line.
- Validation: output (PAULI_NL, PAULI_NLOC, FMEAN, C_NL) identical to the existing logs
  for 11×11 χ=10 40 steps, 7×14 χ=60 5 steps, and 11×11 χ=20 20 steps with center 17
  (`logs/repro_fixed/lean/`). 7×14 step 5: 77.7 s in place of 85.6 s.

Timing is now itemized the same way in both programs, one `TIME` line per step:

| column | 2GPU programs | 1GPU program |
|--------|---------------|--------------|
| `gates` | gates, cut-row syncs, kick, ghost update | gates and kick |
| `bp_il` / `bp_norm` | norm BP: warm-up + cut iteration | norm BP |
| `ct_bp` | C(t) BP across the cut | C(t) BP |
| `ct_prod` | C(t) product (both halves) | C(t) product |
| `profile` | Pauli profile and printing | Pauli profile |
| `bp_diag` | per-half diagnostic BP (0 by default) | — |

In the 1GPU program the norm BP is now called just before the profile routine (which
used to call it itself) so that it can be timed apart; its 40-step output at χ=10 is
unchanged. Still to do from the "lean step" item: a choice of observables. A run computes
C(t), or n(v,t), or both (both = validation), always at every cycle; no sub-sampling.

## 6e. One card, two streams, with the lean step (2026-12-01)

The one-card option is now in the generator and the generated programs (`--one-card`,
`--one-card-serial`); all three modes reproduce `2gpu_chi10_s40.log` exactly. Rerun at
χ=50, 14 steps, with the per-half BP gone, so the time is gates + the BP for C(t)
(`logs/repro_fixed/onecard_lean/`, figure `onecard_streams_chi50_lean.png`). The 1GPU
program's `t` is the same quantity (gates + C(t) BP + product).

| step | 1GPU program | one card, two streams | two cards | 1GPU / one card | 1GPU / two cards |
|------|------|------|------|------|------|
| 6 | 72 | 56 | 44 | 1.28 | 1.64 |
| 8 | 132 | 94 | 76 | 1.40 | 1.74 |
| 10 | 182 | 124 | 100 | 1.47 | 1.82 |
| 12 | 224 | 145 | 122 | 1.55 | 1.84 |
| 14 | 255 | 164 | 137 | 1.56 | 1.86 |

Without the redundant BP both split runs are faster and smoother (the bumps at steps 10
and 12 were that BP). At step 14: two streams on one card give 1.56 over the 1GPU
program, two cards 1.86; the second card adds 1.19 over the two streams. Output of both
runs identical to the reference (56 of 56 lines). The C(t) BP costs 9 s per step on one
card and 5 s on two.

## 6f. Choice of observables, and the largest χ for two streams on one card (2026-12-01)

`--observables=both|ct|nvt` in the generator and the generated 2GPU programs. A run
computes C(t), or n(v,t), or both (default; the validation mode), always at every cycle.
- `ct`: no norm BP, no Pauli profile; no PAULI_*/FMEAN lines.
- `nvt`: no C(t) BP or product; no C_NL line (the seismic case).
Check (11×11, χ=10, 40 steps, two cards; `logs/repro_fixed/night_1201/obs_chi10_s40_*`):
`both` identical to the reference in every output line; `ct` gives the same 40 C_NL
lines; `nvt` gives the same PAULI_NL, PAULI_NLOC and FMEAN lines. Skipping one
observable does not change the other.

Memory probes, both halves of 11×11 on ONE MI100 (`--one-card`, C(t) only, 2 steps;
memory is allocated in full at start; card total 34.34 GB):

| χ | peak memory | of the card |
|---|-------------|-------------|
| 62 | 26.9 GB | 78% |
| 64 | 30.4 GB | 88% |
| 65 | 32.5 GB | 95% |
| 66 | 34.2 GB | 99.5% |

All four start. χ=64 is comfortable, 65 tight, 66 only just fits (not to be relied on;
a run with n(v,t) may need a little more). For comparison: the unsplit 1GPU program
reaches about χ=67, the split on two cards about χ=79.

## 6g. Night of 2026-12-01: one chain, two streams, two cards, over 40 steps

`logs/repro_fixed/night_1201/` (`queue.sh`, `status`). 11×11, C(t) only
(`--observables=ct`), lean step, 40 steps. Time = gates + BP for C(t); the 1GPU program's
`t` is the same quantity. Steady state = mean of steps 26–40. Figure:
`streams_vs_chi.png` (`scripts/plot_streams_vs_chi.py`).

| χ | 1GPU program | one card, two streams | two cards | gain, two streams | gain, two cards | 40 steps: 1GPU | one card | two cards |
|---|---|---|---|---|---|---|---|---|
| 40 | 179 s | 121 s | 99 s | 1.48 | 1.81 | 1.58 h | 1.09 h | 0.88 h |
| 50 | 293 s | 194 s | 162 s | 1.51 | 1.81 | 2.53 h | 1.67 h | 1.39 h |
| 60 | 510 s | 338 s | 276 s | 1.51 | 1.85 | 4.33 h | 2.87 h | 2.34 h |

- The gains hold over the full run and at every χ: two streams on one card 1.48–1.51,
  two cards 1.81–1.85; the second card adds 1.20–1.22 over the streams.
- Serial control at χ=40 (both halves on one card, default stream): 184 s per step,
  against 179 s for the unsplit program: the split costs 3% as one chain.
- C(t): all 40 values of every run identical to the campaign logs
  (`2gpu_chi{40,50,60}_s40.log`), including the serial control.

How many streams fill a card (identical 1GPU runs sharing one MI100, 11×11, χ=30, 14
steps; throughput = n × solo time / slowest run):

| runs sharing the card | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| wall time | 767 s | 826 s | 1231 s | 1634 s | 2447 s |
| throughput | 1.00 | 1.85 | 1.86 | 1.86 | 1.84 |

At χ=30 the second run is almost free (826 s against 767 s) and then the card is full:
three or more runs share a fixed capacity of about 1.86 single chains. So on an MI100,
at this size, two streams per card is the right number; more streams add nothing.
(At χ=40 two runs gave 1.63 on 2026-11-30; the χ=40 part of this test and the 31×31
seismic with n(v,t) only were still running when this was written.)

## 6h. Roofline: our gate work against the FP32 GEMM rate of the card (2026-12-02)

Paolo's test: the roofline is the FP32 matrix-multiplication rate; operations / time of
our computation must be below it, and how far below says how much of the card we use.
Benchmarks in `logs/repro_fixed/roofline/` (`sgemm_bench.cpp`, `gate_kernels_bench.cpp`),
one MI100, random matrices, results checked on the host.

GEMM roofline (rocBLAS `sgemm`):

| shape | rate |
|---|---|
| square 8192 | 34.6 TFLOPS (4096: 34.1; 2048: 31.2) |
| gate shape (χ³ × 4χ)(4χ × 4χ), χ=50 / 60 / 70 | 17.2 / 12.1 / 12.2 TFLOPS |

(Quoted peak for the card: 23.1 TFLOPS vector FP32, 46.1 TFLOPS matrix FP32.)

The kernels of one bond gate at the gate's own shapes:

| χ | QR `sgeqrf` (χ³ × 4χ) | form Q `sorgqr` | back-multiply `sgemm` | SVD `sgesvd` (16χ × 16χ) | one gate (2 QR, 2 Q, 2 GEMM, 1 SVD) |
|---|---|---|---|---|---|
| 40 | 0.031 s, 107 GFLOPS | 0.027 s, 122 | < 1 ms, 9 000 | 1.41 s, 4.1 | 1.52 s, 17 GFLOPS |
| 50 | 0.094 s, 107 GFLOPS | 0.078 s, 129 | 1 ms, 17 500 | 1.95 s, 5.8 | 2.29 s, 31 GFLOPS |
| 60 | 0.190 s, 131 GFLOPS | 0.179 s, 139 | 2 ms, 12 300 | 3.03 s, 6.4 | 3.77 s, 45 GFLOPS |
| 70 | 0.423 s, 127 GFLOPS | 0.361 s, 149 | 4 ms, 12 800 | 3.83 s, 8.1 | 5.40 s, 65 GFLOPS |

(Operation counts: QR and forming Q 2mn² − ⅔n³ each, GEMM 2mn², SVD with both sets of
vectors 22k³, a textbook estimate.)

Our runs: at χ=60 a step is about 2.85·10¹³ operations (324 site-QR events on 4-leg
sites and 220 bond SVDs, by the same counts) in 485 s of gates on one card: about
**59 GFLOPS, 0.17% of the square-GEMM roofline** (0.5% of the gate-shaped one). On two
cards the same operations take 255 s: 112 GFLOPS in total, 56 per card.

Reading:
- We are two to three orders of magnitude under the roofline. The card is not limited
  by bandwidth or by its arithmetic; it is waiting.
- **The SVD of the small bond matrix is what it waits for**: about 3 s for a 960 × 960
  matrix at χ=60, 80% of the benchmarked gate, at 6 GFLOPS. QR and forming Q run at
  about 130 GFLOPS, 1% of the roofline, and the GEMMs at the roofline take milliseconds.
- This is why one chain leaves the card half idle and why streams help: the SVD and QR
  routines are sequential, iteration-bound algorithms on small matrices.
- In the real runs a gate takes about 2.2 s at χ=60 (485 s / 220), less than the 3.8 s
  of the benchmark; the real bond matrices have fast-decaying spectra and boundary
  bonds are smaller. The SVD share in the real code is not measured yet.
- Where the large gain may be: we keep only χ of the 16χ singular values, so a
  truncated factorization built on GEMM (randomized or subspace iteration), a Jacobi
  SVD, an eigen-decomposition of the Gram matrix, or SVDs batched over a colour could
  each remove most of the 3 s. To be measured before anything is claimed.

### 6h, continued: the SVD on the GPU, on the CPU, and three alternatives

The 1.95 s (χ=50) is rocSOLVER `sgesvd` on the MI100, wall time of the call. Same sizes
on the host CPU (numpy, FP32, with vectors; the machine was busy and the library is not
known to be tuned): 0.96 / 2.97 / 5.35 / 7.83 s for χ=40 / 50 / 60 / 70. So for this
kernel the GPU is in the range of the CPU.

Alternatives on the GPU (`svd_alternatives_bench.cpp`), bond-matrix size 16χ × 16χ, on a
test matrix with a decaying spectrum (six decades), seconds:

| χ | `sgesvd` (today) | `sgesvdj` (Jacobi SVD) | Gram + `ssyevd` | Gram + `ssyevj` |
|---|---|---|---|---|
| 40 | 0.64 | 0.13 | 0.044 | 0.11 |
| 50 | 0.78 | 0.15 | 0.065 | 0.12 |
| 60 | 1.32 | 0.26 | 0.088 | 0.22 |
| 70 | 1.57 | 0.32 | 0.111 | 0.28 |

- `sgesvd` itself is 2.3–2.5 times faster on the decaying matrix than on the random one,
  which is closer to the real bond matrices (real gate: about 2.2 s at χ=60).
- The Jacobi SVD is about 5 times faster than `sgesvd` and gives the same leading
  singular values to 5 digits (tolerance 1e-6).
- The Gram route is 12–15 times faster, but it squares the condition number: in FP32 the
  small singular values (below roughly 3·10⁻⁴ of the largest) are lost, which is too
  close to our cutoff of 1e-3 to adopt without a careful test.
- Candidate change: `sgesvdj` behind an option in the gate, validated on C(t) and n(v,t)
  against the present runs (results will agree to rounding, not digit for digit).

## 6i. Choice of SVD algorithm; mixed-precision Gram SVD (2026-12-02)

Paolo: as for the QR (Gram matrix against precision of the operands), expose the
trade-off of precision and speed through a parameter, and use mixed precision, e.g. the
Gram matrix in FP64.

**Flag** `--svd=gesvd|jacobi|gram64` in the 1GPU program and in the 2GPU generator and its
generated programs; default `gesvd` (unchanged behaviour). The choice is a mode of the
gate object (`SvdMode` in `include/gate.hpp`, next to `QrMode`), read from the environment
variable `CPPSIM_SVD`, which the flag sets; every run prints `[gate] SVD of the bond
matrix: <mode>`.

| mode | algorithm for the bond matrix (16χ × 16χ) | precision |
|---|---|---|
| `gesvd` | rocSOLVER `gesvd` (the reference) | Scalar (FP32) |
| `jacobi` | rocSOLVER `gesvdj`, tolerance = machine precision | Scalar (FP32) |
| `gram64` | bond matrix converted to double; Gram matrix on the smaller side (`dgemm`); `dsyevd`; σ = √λ; the other vectors from one more `dgemm` scaled by 1/σ; S, U, Vᵀ returned in Scalar | Gram and eigen-decomposition in FP64 |

In `gram64` the Gram matrix squares the condition number, which is the reason for doing
it in double: singular values are resolved down to about 1e-8 of the largest, well below
the cutoff of 1e-3 (the FP32 input carries about 1e-7). Extra memory: three 16χ × 16χ
double buffers per workspace (30 MB at χ=70).

**Validation, 1GPU 11×11, 40 steps, against the campaign logs (`gesvd`)**
(`logs/repro_fixed/svd_modes/`):

| | χ=20 `jacobi` | χ=20 `gram64` | χ=40 `gram64` (18 steps so far) |
|---|---|---|---|
| 40 steps (gates + C(t) BP) | 820 s against 1632 s: 1.99× | 259 s against 1632 s: **6.31×** | 433 s against 1754 s: 4.05× |
| steady-state step | 24.8 s against 49.5 s | 7.7 s against 49.5 s | 40 s against 171 s (step 18) |
| max \|ΔC(t)\| | 3.7e-4 (0.17%) | 2.9e-4 (0.13%) | 2.0e-5 (0.014%) |
| n_loc, max \|L\|, steps 1–12 | 5.7e-3 | 5.1e-4 | 8.7e-4 (steps 1–18) |
| n_loc, max \|L\|, all steps | 2.7e-2 | 8.3e-3 | |
| sign of C(t); bound | correct; holds | correct; holds | correct so far |

- `gram64` is both the fastest and the closer of the two to the reference; its
  differences are of the size of the 1GPU/2GPU differences we already accept (about 1e-4
  early, below 1e-2 late). Results are not digit-for-digit equal to `gesvd`: singular
  vectors differ in sign and rounding.
- The SVD was a larger share of the step than the kernel benchmark suggested.
- Not done yet: the χ=40 run to 40 steps, larger χ (the gain should shrink as the QR,
  ∝ χ⁵, overtakes the SVD, ∝ χ³), the 2GPU programs, the seismic runs. The production
  binaries are not rebuilt; the default is `gesvd` everywhere.

## 6j. End of the night queue (2026-12-02)

- 31×31 seismic with `--observables=nvt` (bond 194): same detection, score 5.7407 against
  3.3015. Step 3 takes 66 s (gates 46, norm BP 16, profile 3.5) where the both-mode run
  with the old per-half BP took 217 s: 3.3 times faster.
- Runs sharing one MI100 at χ=40 (14 steps): 1 run 1400 s, 2 runs 1670 s (throughput
  1.68), 3 runs 2437 s (1.72). As at χ=30 (1.85 with two, then flat): two streams fill
  the card.

## 6k. Inside a gate, and the QR (2026-12-03, first numbers; benchmarks ran on a shared card)

**`GATE_TIMING=1`** prints at exit the time of each phase of the gate, summed over all
gates. 1GPU 11×11, 12 steps (2640 gates), `logs/repro_fixed/roofline/gate_timing_*.log`:

| run | gates total | QR (2 sites) | SVD + truncation | everything else |
|---|---|---|---|---|
| χ=40, `gesvd`, Householder (the campaign setting) | 771 s | 108 s (14%) | 659 s (85%) | 4 s |
| χ=40, `gram64`, Householder | 171 s | 107 s (63%) | 59 s (35%) | 4 s |
| χ=60, `gram64`, Householder | 622 s | 522 s (84%) | 83 s (13%) | 16 s |
| χ=40, `gram64`, `--qr=cholesky` (FP32 Gram, exists since long) | 68 s | 5.5 s (8%) | 58 s (85%) | 4 s |
| χ=40, `gram64`, `--qr=cholesky64` (new, Gram in FP64) | 91 s | 27 s (30%) | 60 s (66%) | 4 s |

- With `gesvd` the SVD was 85% of the gate. With `gram64` the QR is the gate: 63% at
  χ=40, 84% at χ=60. Permutes, GEMMs and copies are 1–3%.
- Cholesky QR removes most of the QR time: χ=40 gate time 771 s → 68 s (11×) with the
  FP32 Cholesky QR and `gram64` together. The step is then 21 s where the campaign
  setting takes 144 s, and most of what is left is the C(t) BP and product.

**QR benchmark** at the gate shape (`qr_alternatives_bench.cpp`, synthetic matrix, columns
scaled over 3 decades), seconds:

| χ | Householder | Cholesky QR, FP32 Gram | Cholesky QR, FP64 Gram | FP64 Gram, twice |
|---|---|---|---|---|
| 20 | 0.0061 | 0.0006 | 0.0021 | 0.0046 |
| 40 | 0.079 | 0.0027 | 0.015 | 0.030 |
| 60 | 0.40 | 0.021 | 0.053 | 0.105 |
| 70 | 0.85 | 0.034 | 0.085 | 0.172 |

Orthogonality of Q and the residual of Q·R are the same for all variants on this matrix
(orthogonality 1e-5 … 9e-5, set by the FP32 triangular solve). Cholesky QR is faster at
every χ tested, also χ=10; the "only pays for large problems" point did not show here
(the benchmark does not include the fallback cost). One clear effect of the diagonal
value: with columns scaled over 6 decades, adding 1e-8 to the Gram diagonal destroys
orthogonality (0.3–0.9) in both precisions, while 1e-14 or 0 keeps it at 1e-5. An
absolute shift is only safe when the matrix scale is known; `cholesky64` uses a relative
shift (diagonal × (1 + 1e-14)).

**`--qr=cholesky64`** (new, default unchanged): site tensor converted to double, Gram
matrix by `dgemm`, relative diagonal shift, `dpotrf`, R back to Scalar, Q = A R⁻¹ in
Scalar; Householder if the factorization fails. Double copy of the site tensor allocated
on first use (two large buffers, 0.8 GB at χ=70). Also `CPPSIM_QR` / `--qr=` for the 2GPU
programs (they had no QR flag).

**Open question (accuracy).** 1GPU χ=40, 12 steps, all with `gram64`, against the campaign
log (`gesvd`, Householder, FP32):

| QR | max \|ΔC\| | n_loc max \|L\| | 12 steps |
|---|---|---|---|
| Householder | 1.1e-5 | 2.8e-4 | 220 s |
| Cholesky, FP32 Gram | 2.1e-4 | 3.3e-3 | 117 s |
| adaptive | 1.9e-4 | 2.9e-3 | 134 s |
| Cholesky, FP64 Gram | 3.7e-4 | 3.0e-3 | 140 s |

Changing the QR moves the result ten times more than changing the SVD did, and doing the
Gram matrix in double does **not** bring it back toward the Householder run. So the
difference is not the precision of the Gram matrix. Not understood yet. The reference
itself is FP32; which variant is closer to the truth needs the double-precision run
(A2, χ=20 running, χ=40 queued). No default is changed.

## 6l. The double-precision reference at χ=20: which variant is closer to the truth (2026-12-03)

Gold reference: the 1GPU program built with `-DSCALAR_DOUBLE` (`main_pauli_sweep_rect11x11_f64`,
`gesvd`, Householder), 11×11, χ=20, 40 steps (`stage_ab/A2_1gpu_f64_gesvd_chi20.log`).
Distance of each FP32 run from it (`logs/repro_fixed/svd_modes/`):

| SVD | QR | C(t), steps 1–12 | C(t), all 40 | n_loc max \|L\|, steps 1–12 | n_loc, all 40 |
|---|---|---|---|---|---|
| `gesvd` | Householder (campaign) | 1.0e-5 | 1.3e-3 | 5.1e-4 | 1.6e-2 |
| `jacobi` | Householder | 1.7e-4 | 9.8e-4 | 5.8e-3 | 3.0e-2 |
| `gram64` | Householder | 5.0e-6 | 1.6e-3 | 1.3e-5 | 1.5e-2 |
| `gram64` | Cholesky, FP32 Gram | 5.6e-5 | 1.6e-4 | 3.3e-4 | 1.2e-2 |
| `gram64` | adaptive (= Householder at χ=20: below the size threshold) | 5.0e-6 | 1.6e-3 | 1.3e-5 | 1.5e-2 |
| `gram64` | **Cholesky, FP64 Gram (`cholesky64`)** | **4.0e-6** | 4.9e-4 | **9.8e-6** | **7.2e-3** |

All runs: sign of C(t) correct at every step.

- The two mixed-precision routines together (`gram64` + `cholesky64`) are the closest to
  the double-precision answer at every stage: 50 times closer than the campaign setting
  in the first 12 steps, and about twice as close over the whole run.
- The FP32 Cholesky QR is the least accurate of the Cholesky variants early (3.3e-4, like
  the campaign setting); the Gram matrix in double repairs it (9.8e-6). This is Paolo's
  point about Cholesky and double precision, measured.
- Late in the run every FP32 variant is 0.7–1.6% from the double-precision n_loc: that is
  the size of single precision after 40 steps, and it bounds what any comparison between
  FP32 runs (variants, or 1GPU against 2GPU) can mean.
- This resolves the open question of §6k: the Cholesky runs moved away from the FP32
  campaign log, not away from the truth.

To do: the same table at χ=40 (double-precision χ=40 run in progress), with
`gram64` + `cholesky64` over 40 steps.

## 6m. Both mixed-precision routines: time, and agreement with double precision at χ=40 (2026-12-03)

`--svd=gram64 --qr=cholesky64`, 11×11, 40 steps (`logs/repro_fixed/stage_a5/`).

**Time**, steady state (steps 26–40), seconds per step = gates + C(t) BP + C(t) product
(in brackets: the gates alone):

| χ | campaign setting (`gesvd`, Householder) | `gram64`, Householder | `gram64`, `cholesky64` | one card, two streams, `gram64` + `cholesky64` |
|---|---|---|---|---|
| 40 | 179 | 45 (31) | 30 (16) | 28 (13) |
| 50 | 293 | 101 (71) | 56 (25) | 54 (20) |
| 60 | 510 | 201 (142) | 97 (39) | — |

- One card, one stream, χ=60: 510 s → 97 s per step, 5.2×. The gates alone: about 485 s →
  39 s, 12×.
- The gates are no longer the largest part of a step. χ=60, step 40, validation mode:
  gates 39 s, C(t) BP 39 s, C(t) product 26 s, norm BP 66 s, profile 60 s (total 230 s).
- A second stream on the same card now gains 1.07 (χ=40) and 1.04 (χ=50) on the step,
  1.2–1.3 on the gates alone.

**Accuracy against the double-precision reference at χ=40**
(`stage_ab/A2_1gpu_f64_gesvd_chi40.log`: FP64 build, `gesvd`, Householder, 40 steps):

| run (FP32 state) | C(t), steps 1–12 | C(t), all 40 | n_loc max \|L\|, steps 1–12 | steps 1–20 | all 40 |
|---|---|---|---|---|---|
| gesvd, Householder (campaign) | 3.7e-04 | 6.8e-04 | 3.0e-03 | 7.8e-03 | 1.2e-02 |
| gesvd, Householder (campaign repeat) | 3.7e-04 | 6.8e-04 | 3.0e-03 | 7.8e-03 | 1.2e-02 |
| gram64, Householder | 3.8e-04 | 7.2e-04 | 3.3e-03 | 8.3e-03 | 1.3e-02 |
| gram64, cholesky64 | 4.0e-06 | 4.0e-06 | 1.2e-04 | 3.7e-04 | 1.6e-03 |

- **With the QR's Gram matrix in double, the FP32 run reproduces the double-precision
  C(t) to 4e-6 (0.01%) over all 40 steps**, where the campaign setting is off by up to
  6.8e-4 (1.1%); n_loc agrees to 1.6e-3 where the campaign setting is at 1.2e-2.
- Changing only the SVD (`gram64`, Householder) does not improve the agreement at χ=40:
  the single-precision error of the campaign runs comes from the Householder QR in FP32,
  not from the SVD. (At χ=20 the SVD change alone already helped in the first 12 steps;
  see §6l.)
- So the differences of §6k between the Cholesky runs and the campaign log were the
  campaign log's single-precision error. The same holds for the larger differences at
  χ=50 and 60 against the campaign logs (C(t) 2.8e-3 and 6.3e-3; n_loc up to 3.6e-2 and
  9e-2): to be confirmed with a double-precision reference at χ=50 (started on card 2;
  χ=60 does not fit on one card in double).
- Time for the same 40 steps at χ=40, validation mode: FP64 build 3.3 h; campaign FP32
  about 2.2 h; `gram64` + `cholesky64` 0.65 h.

What this changes: the mixed-precision pair is not a trade of precision for speed. It is
faster than the FP32 campaign setting and closer to double precision. Candidate default,
for Paolo to decide. The campaign's FP32 numbers (C(t) curves, the 1GPU/2GPU differences
of 1e-2, the "plateau" discussion) should be re-read with a 1% single-precision error
bar at χ=40, growing with χ.

## 6n. End of the stage A/B queue (2026-12-03, 15:21 UTC; all cards idle afterwards)

**Double-precision reference at χ=50** (`stage_a5/1gpu_f64_gesvd_chi50.log`, 40 steps):

| run (FP32 state) | C(t), steps 1–12 | C(t), all 40 | n_loc max \|L\|, steps 1–12 | steps 1–20 | all 40 |
|---|---|---|---|---|---|
| campaign setting (gesvd, Householder) | 1.0e-03 | 2.2e-03 (2.21%) | 6.9e-03 | 1.9e-02 | 3.4e-02 |
| mixed-precision SVD, Householder | 1.0e-03 | 2.3e-03 (2.20%) | 7.3e-03 | 1.9e-02 | 3.6e-02 |
| mixed-precision SVD and QR | 2.7e-05 | 1.3e-03 (1.66%) | 6.1e-04 | 6.1e-04 | 7.9e-03 |

Same picture as χ=40: the campaign setting is 2.2% off in C(t) and 3.4% in n_loc; the SVD
alone changes nothing; with the QR's Gram matrix in double the run stays within 6e-4 of
the double-precision n_loc for 20 steps and within 8e-3 over 40. Unlike χ=40, C(t) drifts
in the late steps also with both routines (1.3e-3, 1.7% at the worst step): at χ=50 the
late-time C(t) of an FP32 state is good to about 1–2% in any setting.

**χ=70 showcase** (B4: two cards, `gram64`, Householder QR, validation mode, 40 steps;
queued before the QR result): sign of C(t) correct at all 40 steps; bound +0.164, Σn ≥
1.244; against the campaign χ=70 run C(t) within 2.2e-4 (0.23%), n_loc within 3.5e-4
(steps 1–12) and 6.0e-3 (all). Wall time 5.54 h (campaign: 8.29 h). Steady-state step:
gates 160 s, norm BP 274 s, C(t) BP 30 s, C(t) product 47 s, profile 119 s (630 s; before
952 s). The n(v,t) measurement is now two thirds of the step.

**31×31 seismic** (B5: `gram64`, n(v,t) only, bond 194): same detection and score (5.7407
against 3.3015). Step 3: 32 s (gates 12.7, norm BP 16.0, profile 3.7), where the `gesvd`
run took 66 s and the first run of 2026-11-29 took 217 s.

**Runs sharing one card with `gram64`** (B3, χ=40, validation mode, 14 steps): 600 s
alone, 833 s for two (throughput 1.44), 1216 s for three (1.48).

Not run yet with both mixed-precision routines: two cards at χ = 40…70, the χ=70 showcase,
the seismic runs.

## 6o. The single-precision error is systematic and grows with χ (Paolo's reading, 2026-12-03)

Paolo: as χ grows the inner products become prohibitive for single precision, and the
error is systematic. Checked on the campaign runs (FP32, `gesvd`, Householder) against the
double-precision references:

| χ | \|C(t)\| relative error at steps 10 / 20 / 30 / 40 | mean local weight f | median over sites of ln(n/n_double) | same sign at |
|---|---|---|---|---|
| 20 | −1.5e-5 / −8.3e-5 / +1.4e-3 / +6.2e-3 | −1.4e-5 … +8.4e-4 | +6.7e-5 … −1.6e-3 | mixed |
| 40 | +1.0e-3 / +4.7e-3 / +7.9e-3 / +1.1e-2 | +2.6e-4 … +4.0e-3 | −1.2e-3 … −6.1e-3 | 36–37 of 40 steps |
| 50 | +3.0e-3 / +1.4e-2 / +1.5e-2 / +2.2e-2 | +7.0e-4 … +1.2e-2 | −3.1e-3 … −1.5e-2 | 36–38 of 40 steps |

It is a bias, not noise: at χ=40 and 50 the FP32 Householder runs have \|C(t)\| too large,
the local weight too large and n(v,t) too small at nearly every step, growing smoothly
with the step and with χ (1.1% → 2.2% in C(t) at step 40 from χ=40 to 50).

Where it enters, from the QR benchmark (§6k; matrix χ³ × 4χ, FP32):

| χ | 10 | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|---|
| Householder: residual max\|A − QR\| / max\|A\| | 7e-7 | 4e-6 | 7e-6 | 9e-6 | 1.3e-5 | 1.3e-5 | 2.2e-5 |
| Cholesky, Gram in double: residual | 6e-8 | 8e-8 | 1e-7 | 8e-8 | 1e-7 | 8e-8 | 1e-7 |

The FP32 Householder factorization of a matrix with χ³ rows does not reproduce the matrix
to working precision: its residual grows with χ and is about 100 times that of the
Cholesky QR at χ=40–70. Every gate replaces the site tensors by Q times something, so
this error is injected 220 times per step, always the same way. With the Gram matrix in
double the factorization is exact to FP32 rounding, and the run follows the
double-precision one (§6m, §6n). (Orthogonality of Q is the same in all variants, 1e-6 at
χ=10 to 9e-5 at χ=70: it is set by the FP32 arithmetic on columns of length χ³, and it
also grows with χ.)

No double-precision reference exists above χ=50 (χ=60 does not fit on one card in
double), so the size of the bias at χ=60 and 70 is not measured; by the trend it is
larger than 2% in the late C(t) of the campaign runs.

## 6p. Split layouts with both mixed-precision routines; where the design goes next (2026-12-03, evening)

`--svd=gram64 --qr=cholesky64`, 11×11, C(t) only, 40 steps (`logs/repro_fixed/stage_b_mixed/`).
Seconds per step, steady state (gates + C(t) BP + C(t) product):

| χ | campaign setting, one card | one card, one stream | one card, two streams (split on one card) | two cards | two cards / one card |
|---|---|---|---|---|---|
| 40 | 179 | 30.0 | 28.0 | 19.8 | 1.52 |
| 50 | 293 | 56.0 | 53.7 | 38.8 | 1.44 |
| 60 | 510 | 97.3 | 105.7 | 70.9 | 1.37 |
| 70 | — | does not fit | does not fit | running | |

- Two cards with both routines: 7–9 times faster than the campaign setting on one card.
- The second card gains 1.4–1.5 (1.6–1.7 before): the gates are no longer most of the
  step. χ=60, two cards: gates 22 s, C(t) BP 22 s, C(t) product 26 s. The product, which
  the split does not shorten, is the largest piece.
- Two streams as implemented (the two halves of the split on one card) no longer pay,
  and lose at χ=60: the split's extra work (duplicated row, exchanges, BP across the
  cut: 48 s against 33 s) is no longer hidden by an idle card.
- The χ=70 validation-mode run with both routines was dropped at Paolo's request (not
  needed to check n(v,t)); the χ=70 timing run with C(t) only is kept.

Physics check, \|C(t)\| at step 20: campaign 0.1301 / 0.1554 / 0.1757 (χ=40/50/60); both
routines on two cards 0.1295 / 0.1533 / 0.1705; double precision 0.1295 / 0.1533 (χ=40/50).
The mixed-precision runs match double precision to four digits where a reference
exists. C(t) is still not monotone in χ and is still flat at χ=60 around steps 16–20
(tiny rise at steps 17–18): the plateau is not a single-precision artifact; the campaign
values were about 3% too high there (7% at χ=70, step 18, no reference).

Capacity left on a card by one fast chain (independent identical 1GPU runs sharing one
MI100, both routines, χ=40, validation mode, 14 steps): 503 s alone, 728 s for two:
throughput 1.38 (1.68 with the old SVD, 1.44 with `gram64` only). With three runs the card
drew 310 W, above its 290 W cap, and its clock dropped. (χ=40 with three runs and χ=50
were still running when this was written.)

**Where the design goes (agreed with Paolo, 2026-12-03)**
- Two cards × two streams as "split halves" has no advantage any more. Streams are
  redesigned **by colour**: within one grid, the gates of one colour run on S lanes
  (stream + solver handle + GateOps + Workspace each), with one wait at the end of the
  colour. No extra work, results expected identical to S = 1. Applies per grid, so it
  composes with any number of grids.
- Layouts become generator options (lattice, grids, lanes, per-bond PTMs); algorithm
  choices are run-time flags. See "Design direction" in `NOTES_20261202_experiment_list.md`.
- The same lane mechanism is meant for the C(t) product (independent sites) and the BP
  sweep, which are now larger than the gates.

**State of the code at this commit**
- `include/lanes.hpp` (new) and the 1GPU colour loop in `include/trotter.hpp`:
  `--streams=S` / `CPPSIM_STREAMS`. **Prototype, compiled, not yet run** (all cards were
  busy with timed jobs). With S = 1, the default, the old loop is taken unchanged. The
  production binaries are not rebuilt with it. The 2GPU one-colour routine
  (`trotter_2gpu.hpp`) does not use lanes yet.
- Next: `--streams=2` identical to one stream (χ=10, 40 steps); timing at χ=40 and 60;
  report to Paolo before going further. Then the generator interface (`--grids`,
  `--lanes`), one step at a time.

## 6q. Colour streams (lanes): they work and they gain, but they are not yet bit-reproducible (2026-12-03, night)

`--streams=S` in the 1GPU program (`include/lanes.hpp`, `include/trotter.hpp`); default 1.
Logs: `logs/repro_fixed/lanes/`. All runs 11×11, 14 steps unless stated.

**Gain on the gates** (both mixed-precision routines, gate time per step, steps 10–14):

| χ | one lane | two lanes | three lanes |
|---|---|---|---|
| 40 | 13.9 s | 10.5 s (1.33×) | 9.4 s (1.49×) before the fix below, 10.4 s after |
| 60 | 33.5 s | 26.2 s (1.28×) | — |

With the campaign routines at χ=10: 9.7 s → 7.9 s (1.23×). The whole step moves little
(χ=60, validation mode: 206 s → 202 s) because the gates are now a small part of it.
Ceiling from independent runs sharing one card: 1.38 (χ=40), 1.46 (χ=50) with two, 1.44
with three.

**Reproducibility.** The design promises output identical to one lane (gates of one
colour are on disjoint sites). Measured against the one-lane output (PAULI and FMEAN
lines, χ=40, both mixed-precision routines):

| lanes | code | runs identical | the others |
|---|---|---|---|
| 1 (also 2 or 3 separate processes sharing the card) | — | 8 of 8 | |
| 3 | first prototype | 2 of 3 | one differs from step 9, up to 9e-6 |
| 3 | after the stream fix | 8 of 9 | one differs from step 11, 1e-6 |
| 2 | first prototype | 5 of 5 (χ=10 ×1 over 40 steps, χ=40 ×2, χ=60 ×1, +1) | |
| 2 | after the stream fix | 10 of 12 | two differ from step 13, 1e-7 and 2e-6 |

- **A real ordering bug was found and fixed**: the tensor permutation ran on the card's
  default stream and the absorb/deabsorb/copy-back copies did not wait for the gate's
  stream. With one stream the gate's stream *is* the default stream, so nothing changes
  there (the default run still reproduces the campaign log). `gpu_tensor_permute` now
  takes a stream; the gate waits for its stream before each blocking copy.
- **Something remains**: about one run in six with two lanes, one in nine with three,
  departs late (steps 11–13, bonds full) by 1e-7 … 2e-6, the size of FP32 rounding.
  Single-lane runs with the same routines are identical in 8 of 8, also when other
  processes share the card. So it is specific to several streams inside one process.
  Not understood: either a second, subtler ordering problem, or a library routine whose
  rounding depends on what the card is doing (to check: algorithm selection in the
  triangular solve / eigen-solver, which can depend on available device memory).
- Until this is understood the lanes stay a prototype: off by default, not in the
  production binaries. Bit-identical output is our race detector; giving it up needs a
  reason, not a tolerance.

## 6r. Lanes non-reproducibility: the library routines are not the cause (2026-12-03, night)

Paolo's reading: the differences are rounding-size (1e-7 to 2e-6) and appear only at
saturation, so they look like a reduction done in a different order.

- Our gate kernels (`gate.hpp`, `permute_gpu.hpp`, `trotter.hpp`, `workspace.hpp`,
  `scalar_blas.hpp`) contain no atomics and no explicit reductions. A reordered reduction
  could only be inside a library routine.
- Test `logs/repro_fixed/roofline/concurrency_determinism.cpp`: sgemm, dgemm (Gram),
  dpotrf, strsm, dsyevd, dgemm (bond size) at the χ=40 gate shapes, two host threads, each
  with its own stream, handle and buffers, same input, every result compared bit for bit
  with a single-stream reference.
  Result: 0 of 3000 results differ, for each of the six routines (149 s on one MI100;
  `concurrency_determinism_chi40_T2_r1500.txt`).
- The lanes runs differ in about 1 of 6 runs after step 11, i.e. roughly 1 in 2000
  saturated gates; 3000 samples per routine would very likely have shown such a rate.
  Limits of the test: χ=40 shapes only, fixed full-size inputs (a real run has varying
  sizes), gesvd/Householder not included.
- Conclusion: concurrent library calls on separate buffers are deterministic. The cause is
  in how a lane run differs from a one-lane run in our code. Next suspects, not yet tested:
  (a) a path switch, the Cholesky64 fall-back to Householder on a borderline gate (gives a
  rounding-size difference, only at saturation); (b) a remaining ordering hazard between a
  lane stream and a blocking copy. Test for (a): fall-back counter per lane on paired runs.

## 6s. Lanes: what actually differs, and two cards × two lanes (2026-12-03, late night)

**Correction to 6q.** The two-lane runs that differ from the others do NOT differ in C(t).
Line-by-line diff of `fix_chi40_streams2_card0_rep4.log` against `..._rep1.log`:

- C(t): identical in all 14 steps (six digits printed).
- n_loc: identical through step 12; steps 13 and 14 differ in the 7th–8th significant digit
  (3.1209903e-02 against 3.1209894e-02, relative 3e-7).
- FMEAN: 3.0296970e-01 against 3.0296975e-01. BP residual at convergence: 6.68e-06 against
  6.91e-06, same number of iterations.

A few units of single-precision rounding (one unit is 6e-8). Paolo's reading: a rounding
effect (a sum in a different order), not something to worry about if it is not found today;
priority goes to the speed of the colour streams.

**Tests in progress** (χ=40, 14 steps, two lanes, 1GPU program, 4 repetitions per card):

1. Householder QR, no Cholesky, no fall-back (Paolo's test): `lanes/hh_chi40_streams2_*`.
   At the time of writing 6 of 6 finished runs are identical; 6 more running.
2. Mixed precision with `STATE_CKSUM=1`: is the state different after the gates, or only
   the measurement? `lanes/ck_mixed_*`.
3. Double-precision build with `STATE_CKSUM=1` (Paolo's test): `lanes/ck_f64_*`.

`STATE_CKSUM=1` (new, `examples/main_pauli_sweep.cpp`, off by default): after the gates of a
step and before any measurement, prints `STATECK step hash sumsq`, a bit-exact hash of all
site tensors and their sum of squares to 17 digits. Needed because n_loc is printed through
single precision with 8 digits, so a double-precision difference would not show in the log.

**Two cards × two lanes.** `do_trotter_one_color` (`include/trotter_2gpu.hpp`) now uses the
lanes when `CPPSIM_STREAMS` > 1; each card gets its own set of lanes (keyed by physical
device). Not for `--one-card`, where both halves share a device. Still off by default, test
binary `_lanes2gpu` only; the generated programs have no `--streams=` option yet (use the
environment variable). Smoke test, χ=10, 12 steps, two cards: two lanes per card give output
identical to one lane (`lanes/2gpu_chi10_s12_streams{1,2}.log`).

Timing series queued (`lanes/run_night_1203.sh`): two cards × two lanes, both mixed
routines, C(t) only, 40 steps, χ = 40, 60, 70, against the one-lane runs in
`stage_b_mixed/twocards_ct_chi*.log` (19.8, 70.9, 131 s/step). The TIME line gives gates,
C(t) BP and C(t) product separately, so the gain is read per column and for the whole step.

**Result: two cards × two lanes** (seconds per step, steps 26–40, both mixed routines, C(t) only;
one-lane rows from `stage_b_mixed/`, two-lane rows from `lanes/twocards_lanes2_ct_chi*.log`):

| χ | lanes | gates | C(t) BP | C(t) product | sum |
|---|---|---|---|---|---|
| 40 | 1 | 9.4 | 4.8 | 5.6 | 19.8 |
| 40 | 2 | 7.3 | 5.0 | 5.6 | 17.8 |
| 60 | 1 | 22.2 | 22.2 | 26.4 | 70.9 |
| 60 | 2 | 16.6 | 25.2 | 26.4 | 68.3 |
| 70 | 1 | 33.6 | 49.5 | 47.5 | 130.7 |
| 70 | 2 | 25.6 | 36.6 | 48.2 | 110.3 |

- Gates: 1.29×, 1.34×, 1.31× faster with two lanes per card. Whole step: 1.11×, 1.04×, 1.18×.
  40 steps at χ=70: 0.91 h against 1.02 h.
- C(t) agrees with the one-lane run to 1e-6 (χ=40, 60) and 4e-6 (χ=70) over 40 steps.
- The C(t) BP column moves between runs (χ=60: +3 s; χ=70: −13 s) although it does not use
  the lanes: not understood; probably a different number of BP iterations. To check.
- The gates are now the smallest column at χ=60 and 70. Seen with rocm-smi during the χ=70
  run: stretches with both cards at 0% load while the process uses more than two CPU cores,
  so part of the step runs on the host. Which phase: not checked (the C(t) product is the
  suspect). Check before planning the next step.

**Result: Householder, no Cholesky (test 1).** 12 of 12 two-lane runs identical
(`lanes/hh_chi40_streams2_*`). If the rate were still 1 in 6, that happens by chance 11% of
the time.

**Result: accounting of Cholesky fall-backs (tests 2 and Paolo's counting; `CHOLFB` lines,
printed with `STATE_CKSUM=1`, cumulative attempts and fall-backs per lane).**

- Fall-backs are routine, not exceptional: 1406 of 6160 attempts in 14 steps at χ=40, most
  in the first steps (426 of 440 in step 1). `cholesky_qr64` counts as a fall-back both a
  tensor wider than tall and a failed dpotrf; the split is not measured.
- One lane against two lanes (normal runs): attempts and fall-backs identical at every step.
- The state hash is bit-exact and sees differences earlier than the printed digits: of the 12
  checksum runs, 3 are odd, state first different at steps 8, 9 and 14.
- The one odd run with counters (`fb_..._k0_rep2`): state first different at step 13, and at
  the same step one extra fall-back (1399 against 1398).
- The ONE-lane run with counters (`fb_mixed_chi40_streams1.log`) is odd too: state different
  from step 9, output different from the earlier one-lane run, fall-back counts identical.
  That run shared card 2 with two or three other processes; the earlier 8 of 8 reproducible
  one-lane runs each had a card alone.
- Reading (one run, to be confirmed): the bit-level difference comes with other work on the
  same card (a second lane or another process), not from the lanes code and not from the
  fall-back; the fall-back sometimes flips as a consequence. The standalone library test of
  6r (0 of 3000) used fixed inputs and did not cover our own kernels.
- Relative diagonal shift of the Gram matrix, `CHOL64_REL_REG` = 1e-14, is the same size as
  the rounding of the Gram matrix and dpotrf (n·eps ≈ 1.6e-14 at n = 160), so dependent
  columns land on the edge of dpotrf succeeding. Candidate test, NOT run, plan with Paolo
  first: shift 1e-12 (fewer fall-backs? reproducible? agreement with double unchanged?).
- Paolo: a random 1e-6 difference is a partial concern only; plan after the accounting.
- gemini's suggestions checked: rocBLAS atomics are already off by default in this
  installation (rocBLAS 5.0.0, `rocblas_get_atomics_mode` returns not allowed); each lane has
  its own handle, stream, workspace and status word.

**Result: accounting, all 12 two-lane runs.** 11 of 12 have the same state hash and the
same fall-back counts at every step; the odd one is `k0_rep2` above (one extra fall-back,
1407 against 1406 by step 14). Paolo: "this one lonely soul can get away with it".

**Result: double precision, two lanes (test 3).** 12 of 12 runs have bit-identical state
hashes at all 14 steps (`lanes/ck_f64_chi40_streams2_*`), including the four on card 2 that
shared the card with other runs. C(14) = +0.181042 (mixed precision: +0.181044).
Limit of this test: the double-precision build ran with its defaults, gesvd and Householder,
so it confirms that the lanes are bit-reproducible on a path with no fall-back decision; it
does not test Cholesky in double precision.

**Where the question stands (closed unless reopened).** Lanes with Householder: bit-for-bit
reproducible in single (12/12) and double (12/12) precision. Lanes with Cholesky64:
reproducible to single-precision rounding; about 1 run in 6–12 differs in the 7th digit of
n_loc, C(t) unchanged, sometimes with one fall-back more. One one-lane Cholesky64 run on a
shared card was also odd, so the effect is not specific to the lanes. Origin of the first
differing bit: not found. Candidate if it ever matters: the diagonal shift 1e-14 → 1e-12.

**Next (Paolo, 2026-12-04):** "we reached the bottom"; the experiment left is three cards
with a 21 somewhere (three strips of 7 rows; 21×11 fits χ≈68, 21×21 χ≈58 by the memory
formula, estimates). Needs the k-strip generator (middle strip, two cuts, cut rows odd).
First step agreed in principle, not started: a short interface note for Paolo to correct,
then three strips on 11×11 against the known answers, then the 21.

## 6t. One-pass measurements: C(t) and n(v,t) (2026-12-04)

Paolo: "C(t) optimization first", then "can you speed up also n(v,t)".

**What was slow.** All four measurement routines worked on whole copies of the site tensor:

- C(t) product (`vertex_scalar_diag`): tensor to double (4χ⁴), one full pass per bond, DGEMM
  with the selector, then ALL 4χ⁴ doubles copied to the host and summed there (768 MB per
  site at χ=70). This was the host-side part of the step seen with rocm-smi.
- BP for C(t) (`bp_update`): copy of the tensor, one pass per neighbour bond, GEMM with the
  selector, one or two GEMV; single precision.
- Norm BP for n(v,t) (`bp_update_norm`): ψ² of the whole tensor, then a GEMM with a χ×χ
  matrix per neighbour bond, although the norm messages are diagonal.
- Profile (`compute_pauli_profile`): per site and per Pauli, the same χ×χ contractions,
  then 4χ⁴ floats to the host.

**What it does now** (`include/measures.hpp`): two kernels, one pass over the stored tensor,
only the physical slice(s) needed, messages used as diagonals (`DiagEnv`: pointer, size and
stride per bond; stride 1 for a chi-vector, χ+1 for the diagonal of a χ×χ matrix), products
and sums in double, fixed summation order (deterministic):

- `vs_diag_partial_kernel`: scalar of a site (C(t) product; n(v,t) profile with ψ²).
- `bp_msg_partial_kernel` + `bp_msg_reduce_kernel`: outgoing message of a site (BP for
  C(t); norm BP with ψ² and all D slices).

Chunk per GPU thread: 64 elements (`VS_CHUNK`, `BPM_CHUNK`). With 256 the BP kernel was 3×
slower than the old path at χ=20 (too long a sequential run per thread).
The old paths remain: `CT_PROD_REF=1`, `CT_BP_REF=1`, `NV_REF=1` (environment variables).
Fallback to the old path is automatic when a neighbour message is missing.

**One card, χ=40, step 14, both mixed routines, C(t) and n(v,t)** (`logs/repro_fixed/ct_opt/nv_1gpu_chi40_*`):

| phase | before | now |
|---|---|---|
| gates | 15.6 | 15.4 |
| BP for C(t) | 4.65 | 1.52 |
| C(t) product | 5.37 | 0.03 |
| norm BP | 31.2 | 4.96 |
| profile | 11.8 | 0.08 |
| whole step | 68.6 s | 22.0 s |

Agreement with the old code, 14 steps: C(t) identical (6 digits); FMEAN 3e-7; n_loc 3.6e-6
absolute, 6e-5 relative at worst (4.5e-6 at χ=20). The new sums are in double; which side is
closer to the truth at the 1e-5 level is not verified.

**Two cards, two lanes, C(t) only, steps 26–40** (`ct_opt/twocards_lanes2_ctopt_chi*.log`
against `lanes/twocards_lanes2_ct_chi*.log`):

| χ | code | gates | BP for C(t) | C(t) product | sum | 40 steps |
|---|---|---|---|---|---|---|
| 40 | 6s | 7.3 | 4.96 | 5.62 | 17.8 | |
| 40 | one-pass | 7.0 | 1.50 | 0.03 | 8.5 | 4.5 min |
| 60 | 6s | 16.6 | 25.2 | 26.4 | 68.3 | |
| 60 | one-pass | 16.7 | 7.91 | 0.12 | 24.7 | 13.1 min |
| 70 | 6s | 25.6 | 36.6 | 48.2 | 110.3 | 55 min |
| 70 | one-pass | 25.6 | 17.4 | 0.21 | 43.3 | 21.7 min |

C(t) against the 6s runs: 1e-6 (χ=40, 60), 4e-6 (χ=70) over 40 steps. Against the campaign
setting on one card (510 s at χ=60) the step is 20× shorter on the same cards.
Plots updated: `stage_ab/step_time_by_layout_and_svd.png` (black stars),
`lanes/twocards_lanes_by_phase.png` (third bar).

**BP iterations at late steps (answers the loose end of 6s).** At χ=70 most steps need about
21 iterations of the BP for C(t); steps 33, 37, 38 need many more, and how many depends on
the run: step 37: 180 / 63 / 33, step 38: 100 / 69 / 40 (two cards one lane / two lanes /
two lanes one-pass). That is why the BP column moved between runs; not the lanes. BP
convergence at late steps and high χ is the thing to watch (Paolo, 30 Nov).

**Gate efficiency, back of the envelope (Paolo's question).** Work per interior gate with
both mixed routines ≈ 160χ⁵ + 37000χ³ flops (QR Gram 64χ⁵ double, Q = A R⁻¹ 32χ⁵, rebuild
64χ⁵, bond SVD ≈ 9(16χ)³); about 162 full gates per step on 11×11. Rate per card: 0.22
TFLOPS at χ=40, 0.64 at χ=60, 0.89 at χ=70, i.e. 2–7% of the 12 TFLOPS SGEMM reaches at the
gate shape (34.6 TFLOPS peak). Good to a factor 1.5. Paolo: "5–10% efficiency is not bad ...
overall we are reaching the limit". Remaining headroom is in copies/permutations and the
eigen-solver, a guess of 1.5–2×; `GATE_TIMING=1` would measure it.

**State.** New measurement code is the default path in `measures.hpp` (old paths by
environment variable). Production binaries NOT rebuilt; test binaries `_ct1gpu`, `_ct2gpu`,
`_nv1gpu`. Two-card n(v,t) with the new code: not yet timed.

---

## 7. Open at the time of writing

- Final χ=70 run and the three cross-checks: done. Still running: the 16×32 seismic
  without `--v_hop` (`phase11.sh`).
- 31×31 seismic on the generated program: RESOLVED. The thin margin (1.317 against
  1.223) came from the bond I chose (195, midway between two centers). With the true
  counterpart of bond 200 (bond 194) the score is 5.741 against 3.302, as in the legacy
  3-GPU 32×32 run (5.758 against 3.475). Not `--v_hop`: 16×32 without it scores 5.510.
- Code: remove `bp_diag`; option to skip C(t); output names, `--v_hop`, unequal halves /
  three strips in the generator.
- Figures: n_loc maps; speed panel with gates and BP split.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
