# Experiment List: Efficient Single Stream → Two Cards × Two Streams → Three Grids × Two Streams (2026-12-02)

*Prepared by Dario's son at Paolo's request, with no GPU in use. To be run when the cards
are free. Background: `NOTES_20261130_timing_and_scaling.md` (§6c–6j) and
`NOTES_20261130_next_session_plan.md`. Order and scope are Paolo's to change.*

## Priorities (Paolo, 2026-12-02)

1. The QR (stage A4): benchmark, then the best QR next to the mixed-precision SVD.
2. Then architecture, with the best QR and SVD in every stream:
   a. two cards × two streams (stage B6);
   b. three cards × two streams (stage C).
Other trimming comes after these. Noted for later: with the faster gates the C(t) product
is no longer negligible (χ=70 on two cards, step 28: gates 160 s, C(t) BP 25 s, C(t)
product 47 s).

## Pointer for the future paper (Paolo, 2026-12-03)

**Performance and accuracy are the centre of the argument**, together: the mixed-precision
routines make the simulation faster *and* closer to double precision. Material that exists
today (all on MI100 cards, 11×11, kick model; `NOTES_20261130_timing_and_scaling.md` §6h–6p):

| claim | evidence | figure / log |
|---|---|---|
| where the time was | roofline: 59 GFLOPS against a 34.6 TFLOPS FP32 GEMM rate; 85% of the gate in the SVD, then 84% in the QR | `roofline/*.txt`, `gate_timing_*.log` |
| performance | step time by layout and algorithm, χ=40–70: 510 s → 97 s on one card, 71 s on two (χ=60); χ=70 in 131 s per step on two cards | `stage_ab/step_time_by_layout_and_svd.png` |
| accuracy | distance from the double-precision run, step by step: C(t) to 4e-6 over 40 steps at χ=40; n(v,t) at the truncation threshold; χ=50 for the first 20 steps | `stage_a5/accuracy_vs_double_chi40.png`, `..._chi50.png` |
| why | FP32 Householder on χ³-row matrices: residual grows with χ; the error is a bias (C(t) too large, n too small); the Gram matrix in double removes it | §6o, `qr_alternatives_*.txt` |
| scaling on one node | one card → two cards (1.4–1.5×, and the memory for χ=70); streams no longer pay once the routines are fast | §6p |
| applications unchanged | seismic 512 / 961 / 1024 qubits: same detection, faster | §6j, §6n |

Limits to state in the paper: no double-precision reference above χ=50; late-time C(t) at
χ=50 is good to 1–2% in any FP32 setting; χ=70 values rest on the agreement at χ=40 and 50.
The comparison with other hardware stays a record in the notes, not part of the argument.

## Design direction (Paolo, 2026-12-03): generated, not hand-written

To conclude the project properly, reduce what is hand-written and hard-coded. Optimizations
and code generation go together (`stage_ab/step_time_by_layout_and_svd.png`: each line is a
layout × an algorithm choice), so both are applied at a higher level:

- **The generator is the source.** A layout is a set of generator options: lattice
  (columns, rows), number of grids (strips), lanes (colour streams) per grid, the bonds and
  their PTMs (customizable per bond). New lattices and different grids come from a
  generator call, not from editing a program. Compiling a new binary is fast; one binary
  per lattice and layout is fine.
- **Algorithm choices stay run-time flags** of every generated program: `--svd=`, `--qr=`,
  `--observables=`, `--streams=` (lanes; the generator sets the default).
- **Shared headers hold what does not depend on the layout**: the gate, the one-colour
  routine (with lanes), BP, measures. Generated code holds what does: strips, cut rows and
  exchanges, card placement, ownership masks.
- **For posterity**: keep a few generated `.cpp` files in the repository as smoke tests
  (as today for 11×11, 7×14, 31×31), regenerated when the generator changes.
- Follows from this: the hand-written 1GPU program should become the generator's
  one-grid case; the legacy 3-GPU 32×32 program is replaced by a generated three-grid one.

- **Number of lanes: two** (Paolo, 2026-12-03: "stream=2 is still the preferable"). The
  capacity test agrees: two independent chains on one MI100 give 1.38–1.46 times the
  throughput with both mixed-precision routines, a third adds almost nothing (1.44) and
  pushes the card to its power cap. So S = 2 is the value to design and test for; other
  values stay possible through the flag.

- **The number of lanes depends on the card** (Paolo, 2026-12-03). Planned: a short test
  that suggests the number of streams for a given GPU, χ and choice of routines. It can
  be built from what exists: a few steps of the one-grid program with `--streams=1,2,3,…`
  on that card, reading the `gates` column of the `TIME` line (or the independent-runs
  capacity test, which needs no lanes at all); it reports the best S and the gain, and
  the generator or the run script takes that as the default. On an MI100 the answer today
  is 2.

One step at a time. Step now: lanes in the shared one-colour routine, tested on the 1GPU
program behind `--streams=S` (default 1).

## Where we start from

| what | measured |
|---|---|
| one chain of gates on one MI100 | 59 GFLOPS at χ=60, 0.17% of the 34.6 TFLOPS FP32 GEMM roofline |
| SVD of the bond matrix, `--svd=gram64` (Gram in FP64) | whole step 6.3× faster at χ=20, 4.3× at χ=40 (19 steps), C(t) within 0.13% / 0.02% |
| two streams on one card | 1.5× (χ=40–60); two streams fill the card |
| two cards | 1.8× (χ=40–60) |
| observables | C(t) costs about 10% of the gates; n(v,t) more than the gates |

Rules for every experiment below:
- Reference = the campaign logs in `logs/repro_fixed/` (`gesvd`, Householder QR, cutoff 1e-3,
  center 61). A new mode is compared on C(t) (value and sign), per-site n_loc, mean weight,
  the bound n(center) ≥ C², and run-to-run identity (same command twice).
- Timing runs use `--observables=ct`; validation runs use `both`. One job per card when a
  time is recorded.
- Each stage ends with a decision, written in the notes, before the next starts.

## Stage A — make the single stream as efficient as we can (one card)

| # | experiment | what it answers | needs | rough time |
|---|---|---|---|---|
| A1 | `gram64` on 1GPU 11×11, 40 steps, χ = 40 (finish), 50, 60 | gain and differences against χ; where the gain stops | nothing | 0.5 h, 1 h, 2 h |
| A2 | same at χ=20 and 40 with the FP64 build (`main_pauli_sweep_f64`) as the gold reference | is `gram64` closer to the double-precision answer than `gesvd` in FP32, or further? | rebuild the f64 binary | 1–2 h |
| A3 | time inside one gate, real run, χ = 40 and 60: permute, QR, form Q, bond GEMM, SVD, back GEMM, message update | what dominates once the SVD is fast (expected: QR + forming Q, at 1% of the roofline) | a `GATE_TIMING` switch in `gate.hpp` (small) | minutes |
| A4 | QR alternatives at the gate shape (χ³ × 4χ), benchmark first: Householder (today), Cholesky-QR in FP32 (`--qr=cholesky`, exists), Cholesky-QR with the Gram matrix in FP64, CholeskyQR2 | can the QR be moved onto GEMM too? how much orthogonality and accuracy is lost? | a benchmark like `svd_alternatives_bench.cpp`; then a `--qr=cholesky64` mode if it pays | 1 h bench, then code |
| A5 | best SVD + best QR together, 1GPU, χ = 40, 60, 40 steps, validation mode | the new single-stream time, with the checks | A1, A4 | 1–2 h |
| A6 | precision table: for each (SVD, QR) pair at χ = 20, 40, 60: max ΔC, max n_loc difference early/late, Σf, singular values next to the cutoff on a few bonds (`SVD_DEBUG_BONDS`) | the trade-off of speed and precision, in one table | A1–A5 logs | analysis |
| A7 | roofline again: operations / time of the gates with the best modes, and the kernel table | how far from the roofline we are after the changes | A5 | minutes |
| A8 | what is left outside the gates: C(t) BP, norm BP, profile, permutes (`TIME` columns) at χ=60 | the next bottleneck, if the gates stop being it | A5 | analysis |

History of the three QR modes, from Paolo (2026-12-02), to keep in mind for A4:
1. Cholesky-QR needs a large enough problem to pay off; choosing it blindly is not always
   a gain in time. That is what `--qr=adaptive` is for (Cholesky only when n is above
   `CHOL_QR_MIN_N` and the matrix is tall enough, Householder otherwise).
2. Cholesky-QR behaves better in double precision. The small value added to the diagonal of
   the Gram matrix to keep it positive definite (`CHOL_DIAG_REG`, 1e-8) is a much smaller
   disturbance relative to double precision than to single.
So the mixed-precision variant (Gram matrix and Cholesky factor in FP64, Q = A R⁻¹ in FP32)
is the natural next step, and the benchmark covers both points: χ from 10 to 70 to find
where Cholesky-QR starts to pay, and the diagonal value (1e-8, 1e-14, 0) in both
precisions, with the factorization failures counted. In the gate the Gram matrix can be
accumulated in double over blocks of rows, so no double copy of the whole site tensor is
needed.

Decision after A: which SVD and QR become the default (and which stay as options).

## Stage B — two cards, then two streams per card

| # | experiment | what it answers | needs | rough time |
|---|---|---|---|---|
| B1 | 2GPU split on two cards with the stage-A modes, χ = 40, 50, 60, 70, C(t) only, 40 steps | does the card gain (1.8×) survive the faster gates? | rebuild the 2GPU binaries | 2–4 h |
| B2 | same on one card with two streams (`--one-card`), χ = 40, 50, 60 | does the stream gain (1.5×) survive? (a faster SVD leaves less idle time on the card) | — | 2–3 h |
| B3 | 1, 2, 3 identical 1GPU runs sharing one card, χ = 40, stage-A modes | how many streams fill the card now | — | 0.5 h |
| B4 | showcase: 11×11, χ=70, two cards, validation mode, 40 steps, run twice | the full run with all checks; wall time against 8.3 h before | B1 | a few hours |
| B5 | seismic with the stage-A modes and `--observables=nvt`: 16×32 (1GPU) and 31×31 (2GPU), bond 200 / 194 | same detection and score? time per trial | — | 0.5 h |
| B6 | two cards × two streams, 11×11, χ = 40…70 | the layout we do not have yet | code: colour streams inside each half (only more space, no more operations) or four strips | after the code |
| B7 | B6 correctness: output identical to the two-card run (colour streams) or within the split tolerance (four strips); off-cut centers; sign | — | B6 | 1 h |

Decision after B: colour streams or sub-strips as the way to put two streams on a card.

## Stage C — three grids, two streams each (all three cards)

| # | experiment | what it answers | needs | rough time |
|---|---|---|---|---|
| C0 | memory estimator corrected (workspace and BP scratch ∝ χ⁴, independent of the lattice) and probed | sizes below are right before long runs start | small code change; 2-step probes | minutes |
| C1 | 11×11 in three strips, χ = 20 and 40, against 1GPU: centers in each strip and on each cut row | the middle strip is correct (the sign of C(t) is the sharp test) | k-strip generator: middle strip, unequal strips | 1 h |
| C2 | scaling on one node: 11×11 at χ = 40 and 60 on 1, 2, 3 cards, one stream and two streams per card | the scaling table and figure (the result to show) | C1, B6 | 3–4 h |
| C3 | 15×15 at χ=70, three strips, two streams: 2-step memory probe, then 30–40 steps, validation mode | a lattice that needs three cards, at the showcase χ | C1 | long |
| C4 | 21×21 (441 qubits) in three strips of 7 rows, two streams, χ = 58 then 60: probe, then run | the hardware used to its limit (about 30 of 34 GB per card by the formula) | C1, B6 | long |
| C5 | seismic on the large lattice (21×21 or 32×32) with the generated program | replaces the legacy 3-GPU program | C1, `--v_hop` optional | 1 h |

## Code to prepare while the cards are busy elsewhere (no GPU needed to write it)

1. `GATE_TIMING` switch (A3).
2. QR benchmark and, if it pays, the FP64 Cholesky-QR mode (A4).
3. Memory estimator fix (C0).
4. Colour streams inside a strip: per-stream workspace and handle, a wait at the end of each
   colour, per-stream scratch values (B6).
5. k-strip generator: unequal strips, middle strip, `strip → (card, stream)` mapping (C1).

## What I expect, to be checked against the results

- A: the SVD gain shrinks with χ (4.3× at χ=40; perhaps 2–3× at χ=60–70) because the QR
  grows as χ⁵ and the SVD as χ³; after A4 the QR may give a second factor.
- B: the card gain stays near 1.8×; the stream gain falls below 1.5× once each chain keeps
  the card busier.
- C: lattice size grows about in proportion to the number of cards; the per-step time is
  then set by the sites per card.
None of these is measured.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
