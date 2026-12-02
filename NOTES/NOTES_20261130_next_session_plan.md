# Plan for the Next Session: from Two Halves to k Strips (written 2026-11-30)

*Paolo and Dario's son. A proposal to start from, not a decision: order and scope are
Paolo's to change. State of the campaign: summary tables at the top of
`NOTES_20261129_repro_checklist.md`; timing in `NOTES_20261130_timing_and_scaling.md`.*

## Goal

Show how the computation **scales on a single node**: 1 → 2 → 3 GPUs, with the 3-GPU
performance by the end of 2026. The same code then serves 32×32 on the generated
program and any node with more cards.

## Design principle (Paolo, 2026-11-30)

**Design for the split of the grid.** A strip owns its tensors and its workspace and
meets its neighbours only at the cut-row exchanges. A strip can then be placed on its own
card, or on its own stream of a shared card: where a strip runs is a mapping chosen at
run time. A design built on streams over a colour class assumes all tensors live in one
memory and cannot be spread over cards. Colour streams can still be added later inside
a strip (with a barrier per colour and a workspace per stream); the reverse is not
possible. So the k-strip generator is the general piece, and "strip → (card, stream)" is
its interface.

## First experiment (agreed 2026-11-30): one GPU, two streams, χ=50

> **DONE the same evening**, see `NOTES_20261130_timing_and_scaling.md` §6c: χ=50, step 14:
> 1GPU 255 s, split serial 270 s, split on two streams of one card 177 s, two cards 156 s;
> gates alone 1.60 faster on two streams; output identical. Next: put the per-half BP and
> the remaining default-stream work on the streams, move the option into the generator,
> then more than two strips per card.

Run the two halves of the 11×11 split on ONE MI100, each half on its own stream, and
compare with the two-card run and the 1GPU program at χ=50.

| reference (gates + per-half BP, mean of steps 26–40) | seconds per step |
|---|---|
| 1GPU program, χ=50 | 293 |
| 2GPU split on two cards, χ=50 | 176 |

1. Code: device mapping (`dev0`, `dev1`, option to point both at one card); one
   `hipStream_t` per half with `rocblas_set_stream` on every handle of that half;
   in-card copies for the cut-row exchange.
2. Correctness: output identical to `logs/repro_fixed/2gpu_chi10_s40.log`.
3. Timing at χ=50 (both halves need about 13 GB together, fits on 32 GB), with the
   `TIME` lines: (a) two streams on one card; (b) control: both halves on one card on
   the SAME stream, which should fall back to about the 1GPU time.
4. Reading: (a) near 176 s → the gain of the split is concurrency, and a second card
   mainly supplies memory; (a) near 293 s → streams inside one process do not overlap
   like two processes did (1.63 measured), and the reason has to be found.

## New since 2026-12-02: the SVD is the bottleneck, and there is a faster one

Roofline test (Paolo): our gates run at about 59 GFLOPS against a 34.6 TFLOPS FP32 GEMM
roofline on one MI100; the time is in the SVD of the small bond matrix
(`NOTES_20261130_timing_and_scaling.md` §6h). `--svd=gram64` (Gram matrix in FP64, §6i)
makes a whole 1GPU step 6.3 times faster at χ=20 and about 4 times at χ=40, with
differences from the reference of the size we accept between 1GPU and 2GPU. To do next:
1. finish χ=40 and run χ=50, 60 (1GPU) with `gram64`; table of gain and differences vs χ;
2. the 2GPU programs with `gram64` (two cards, and one card with two streams): do the
   gains multiply?
3. seismic 16×32 / 31×31 with `gram64`: same detection?
4. decide the default once 1–3 are in; then redo the roofline numbers.

## Order of work

| # | item | why here | size | needs GPU |
|---|------|----------|------|-----------|
| 1 | Lean 2GPU step | cheap, makes every later run faster and the timing honest | small | short test |
| 2 | Generator: output names | removes the clash with the legacy 32×32 program | small | no |
| 3 | Generator: unequal strips and a middle strip (k strips) | the piece everything else depends on | large | tests |
| 4 | 3-GPU scaling run | the result to show | runs | yes, long |
| 5 | `--v_hop` in the generated program | memory and time for seismic at 32×32 | medium | tests |
| 6 | 32×32 seismic on the generated program | replaces the legacy 3-GPU program | runs | yes |
| 7 | Figures and the campaign summary | closes this round | medium | no |

### 1. Lean 2GPU step

> **Partly done 2026-11-30** (`NOTES_20261130_timing_and_scaling.md` §6d): the per-half
> diagnostic BP is off by default (`--bp-diag` restores it), output identical; `TIME` is
> itemized alike in the 1GPU and 2GPU programs. The choice of observables
> (`--observables=both|ct|nvt`, each computed at every cycle) and the one-card option
> (`--one-card`) are in the generator since 2026-12-01 (§6e, §6f). Item 1 is complete. The one-card test copy
> (`examples/_onecard_11x11.cpp`) predates this change.

- Remove the per-half diagnostic BP (`bp_diag`, about 100 s of a 950 s step at χ=70).
  The STEP line then needs another source for its `bp0`/`bp1` numbers (use `ct_bp`).
- Option to skip C(t) (`ct_bp` and the product): for seismic runs with many centers it
  does not converge and is not used.
- ~~Option to measure n(v,t) every N steps~~ **Dropped (Paolo, 2026-11-30).** A run is
  made to compute C(t), or n(v,t), or both; both together is the validation mode (sign
  of C(t), bound n(center) ≥ C², 1GPU agreement). Whatever is computed is computed at
  **every cycle**. So the option is a choice of observables, not a sampling rate:
  `--observables=both` (default, validation), `ct` (C(t) only: no norm BP, no profile),
  `nvt` (n(v,t) only: no C(t) BP, no product; this is the seismic case). Cost at χ=70
  per step: gates 377 s, C(t) 36 s, n(v,t) about 440 s.
- Check: outputs identical to `2gpu_chi10_s40.log` where the observables are computed;
  `TIME` line shows the saving.

### 2. Generator: output names

- `--out-tag` (or similar) so that `--nx 32 --ny 32` does not write over
  `main_pauli_sweep_2gpu_rect32x32.cpp` (legacy 3-GPU) and `rect_16x32.hpp` (1GPU).
  Alternative: rename the legacy program to `..._3gpu_legacy`. Paolo to choose.

### 3. Generator: k strips

Today: one sub-grid of cut_row+1 rows used for both GPUs, so NY must be 3, 7, 11, …,
31, 35 and there are exactly two strips. Needed:

- a. **Strips of different sizes** (two sub-grid headers; bond offsets, site counts,
  ownership masks per strip). Gives NY=32 with cut 15 (16 + 17 rows).
- b. **A middle strip**: a cut above and below, so two stub rows, two ghost rows, two
  syncs per step, and the interleaved BPs exchange on both sides.
- c. **Even cut rows**: today the cut row must be odd (the cut bond must be colour 3).
  With three strips on 11 rows, odd cuts give 4+5+4 rows and the middle strip is as
  large as a half; cuts at 4 and 7 need the colour rule generalised.
- d. **k as a parameter** (`--cuts r1,r2,...`), one thread per GPU.

Validation ladder, each against the 1GPU run at the same χ, with the existing checks
(per-site n_loc, C(t) and its sign, Σf, the bound, identical repeats, off-cut centers):
1. 11×11 two strips: unchanged output (regression).
2. 12×11 or 11×12-type lattice with unequal halves, χ=20.
3. 11×11 three strips, χ=20, then χ=40.
4. Centers in each strip and on each cut row (the sign bug of 2026-11-29 was found
   only with centers away from the cut).

Keep in mind from this round: copy every cut-row tensor in the syncs, also the ones
with all χ=1; the sign of C(t) is the test that catches a missed copy.

### 4. 3-GPU scaling run

- Same lattice on 1, 2, 3 GPUs where it fits: 11×11 at χ=40 and 60 (table of step time
  by phase, speed-up, identical physics).
- A lattice that needs three cards: target about 15×15 at χ=70 (memory estimate 225
  qubits; the conservative estimate is 15×13). First confirm with `--mem-estimate`
  extended to k strips, then a short run with `CHISTAT`.
- Figure: the two-panel layout of `ct_and_time.png` with a third line.

### 5. `--v_hop` in the generated program

- Lightcone allocation per strip from the centers, with the stub and ghost bonds
  following the bond they copy. Not needed for the signal (16×32 without it scores
  5.510 against 5.845) but it cuts memory and time for seismic runs.

### 6. 32×32 seismic on the generated program

- Bond 200 = (6,14)–(6,15), J=0.8, the two period-6 scans, χ=30; compare PAULI_NL site
  by site and the detection with `logs/repro_fixed/seismic_32x32/` (score 5.758,
  runner-up 3.475) and with a 1GPU 32×32 run where it fits (χ ≤ about 31).
- 31×31 already matches (bond 194: 5.741 against 3.302).

### 7. Figures and summary

- n(v,t) maps at selected cycles (1GPU, 2GPU, and their difference) for χ=60/70.
- Speed panel with gates and BP separated.
- Campaign summary with "then and now" lines for the old results.
- MI355 material stays a record in NOTES/logs, never front page.

## Added 2026-11-30 (evening): streams on one card

`NOTES_20261130_timing_and_scaling.md` §6b: two 1GPU runs sharing one MI100 give 1.63
times the throughput. Follow-ups, cheap and worth doing early:
- 3 and 4 streams at χ=40; 2 streams at χ=50 (where does the gain stop?).
- Seismic: run baseline and perturbed scans together on one card (script change only).
- The two halves of the split as two streams on ONE card (needs a device-mapping
  option in the generated program): if it gives about 1.6 over the 1GPU program, the
  gain of the split is concurrency and the second card supplies memory.
- If access to the MI355X comes through: `scripts/run_timing_session.sh`.

### Two halves on ONE card (Paolo, 2026-11-30: "we will work on this") — do right after item 1

Tried with today's binary: `ROCR_VISIBLE_DEVICES=2,2` is refused ("invalid device
ordinal"), so the mapping has to be done inside the program. Three changes:
1. **Device mapping.** The generated program names devices 0 and 1 in about 54 places
   (`hipSetDevice(0/1)`, peer copies). Make them two variables (`dev0`, `dev1`) with an
   option that points both at the same card.
2. **One stream per half.** This decides whether there is any gain. Today each half's
   kernels go to the card's default stream (the rocBLAS handles use it, and the gate
   kernels take the handle's stream), so on one card the halves would queue behind each
   other. Give each half its own `hipStream_t` and `rocblas_set_stream` on every handle
   of that half (gates, measures, BP).
3. **Copies between halves** become copies within one card (`hipMemcpyPeer` with equal
   devices, or a plain device-to-device copy).

Checks: output identical to the two-card run (χ=10, 40 steps); then time at χ=40 and 60
against the 1GPU program on the same card. Expected about 1.6 if two streams in one
process overlap as two processes did (1.63 measured with two processes); not proven.
Memory: both halves on one card, slightly more than the unsplit lattice; fits to about
χ=60 on an MI100.

### Two streams per colour inside a strip (Paolo, 2026-11-30) — after the one-card experiment

Within a colour the bonds are on disjoint sites, so their gates are independent; state
tensors and messages are shared (each written by one gate, the neighbours' messages only
read), and each stream needs its own gate workspace, solver handle and `hipStream_t`.
- Workspace per stream = four buffers of χ³ × 4χ numbers (the QR space): 846 MB at
  χ=60, 1559 MB at χ=70, ∝ χ⁴, independent of the lattice. On the 2GPU χ=70 run
  (about 20 of 32 GB per card) a second stream fits.
- Implementation sketch: split each colour's bond list in two, one host thread per
  stream (the solver calls block), join at the end of the colour (the barrier). Per-stream
  copies of the single-instance scratch values (norm buffers, gate-error accumulators).
- Check: output identical to the single-stream run (gates on disjoint sites commute).
- Expected: up to about 1.6 on the gate time per card if two streams in one process
  overlap as two processes did; each card has its own headroom, so it should multiply
  with the strips (χ=70: 377 s of gates → perhaps 230–250 s). Not measured.

### Fix the memory estimator (`gen_rect_2gpu_split.py --mem-estimate`)

It scales workspace and BP scratch as χ²·n_bonds from one calibration point (χ=100,
126 bonds). In the code both are ∝ χ⁴ and do not depend on the lattice
(`workspace.hpp`: four `m_max × n_max` buffers; logs: 1559 MB and 1537 MB at χ=70).
The estimate is too high below χ=100 and for larger lattices (it overestimated the
χ=70 run by about 10%), so the 3-GPU ball park in
`NOTES_20261130_timing_and_scaling.md` §6 is somewhat pessimistic. Fix before sizing
the three-strip runs.

### Target layout: two cards, two strips each (Paolo, 2026-11-30)

"2 GPUs, two main grids sharing one row; each GPU has two streams as two grids and one
common row." For 11×11 that is four strips with cuts at rows 3, 5 and 7 (all odd, as the
colour rule requires today):

| strip | rows held | card | stream |
|-------|-----------|------|--------|
| 0 | 0–3 | A | 1 |
| 1 | 3–5 (row 3 is a copy) | A | 2 |
| 2 | 5–7 (row 5 is a copy) | B | 1 |
| 3 | 7–10 (row 7 is a copy) | B | 2 |

The cut at row 5 is between cards (peer copy, as today); the cuts at rows 3 and 7 are
inside a card (in-card copy). Redundant rows: three (one per cut), so each card holds
7 row-slots where it holds 6 today. Memory at χ=70: 27 four-leg sites per strip, 54 per
card ≈ 19.3 GB of state, plus two gate workspaces (3.1 GB) and the BP scratch: about
24–25 GB per card, so it should fit on 32 GB. Needs the k-strip generator with middle
strips (strips 1 and 2 have a cut on both sides) and the strip → (card, stream) mapping.

### The one layout still missing: two cards, two streams each (2026-12-01)

Done: one card / one stream (1GPU program); two cards / one stream each (the split); one
card / two streams (`--one-card`, in the generator since 2026-12-01). Missing: two cards
with two streams each. Two routes, to be decided later (Paolo: "we can figure it out
later"):

| | four strips (cuts at rows 3, 5, 7) | two colour streams inside each half |
|---|---|---|
| extra operations | two more cuts: exchanges, BP across each cut, duplicated rows | none |
| extra memory at χ=70, 11×11 | one duplicated row per card ≈ 3.5 GB | one gate workspace per card ≈ 1.6 GB |
| result against today's 2-card run | a small additional difference per cut | identical (gates of one colour commute) |
| new code | middle strip (cut on both sides): the k-strip generator | per-stream workspace/handle, a wait at the end of each colour, per-stream scratch values |
| also gives | three and more cards, 32×32 | nothing beyond more streams per card |

Paolo's point: the colour-stream route needs only more space, not more operations, so
for this particular layout it may be the nicer one. The k-strip generator is still
needed for more cards and for lattices that do not fit; the two are independent.

### Full-hardware target (Paolo, 2026-12-01): 21×21 on three cards, two streams each

"Stream parallelism is different from card parallelism and we should take advantage of
it." Cards give memory and independent hardware; streams fill what one chain of gates
leaves idle on a card; the two multiply. A layout that uses both to the limit of the
three MI100: a 21×21 lattice (441 qubits) as three strips of 7 rows × 21 columns, one
strip per card, two streams per card.

Memory per card ≈ (16·n4 + 64·streams + 64)·χ⁴ bytes, with n4 the number of 4-leg sites
(state: 16χ⁴ B per 4-leg site; gate workspace and BP scratch: 64χ⁴ B each). Checked
against the runs: 20.4 GB for the 11×11 half at χ=70 (measured about 20.2 GB); it is
about 12% low for both halves on one card at χ=50 (10.6 against 11.9 GB measured).

| lattice, layout | n4 per card | χ=50 | χ=60 | largest χ (formula) |
|---|---|---|---|---|
| 21×21, three strips of 7 rows, two streams | 133 | 14.5 GB | 30.1 GB | 61 |
| 15×15, three strips, two streams | 65 | 7.7 GB | 16.0 GB | 72 |
| 21×21, two strips | 190 | 20.2 GB | 41.9 GB | 56 |
| 11×11, both halves on one card, two streams | 2 × 45 | 10.6 GB | 22.0 GB | 66 |

With the 12% caution, 21×21 on three cards is a χ ≈ 58–60 run at about 30 of 34 GB per
card. The second stream costs only 64χ⁴ B (0.8 GB at χ=60), so it does not change the
largest χ. Needs: three strips with a middle strip (k-strip generator) and two streams
per card (colour streams, or two sub-strips). Cut rows: 7 and 13 are odd, so today's
colour rule is satisfied (strips hold rows 0–7, 7–13, 13–20).

## Decisions waiting for Paolo

- Makefile `HEADERS` does not list `gate.hpp`, `measures.hpp`, `trotter.hpp`: add them
  (then `make` rebuilds after header edits) or keep using `make -B`?
- 2GPU `PAULI_NL` (the share): keep the per-half total (+4–6% against 1GPU, cancels in
  seismic ratios) or switch to the combined total? `PAULI_NLOC` is unaffected.
- Naming for the generated 32×32 program (item 2).
- Whether other binaries built before the QR race fix (7×7 variants, heavy-hex, MPF)
  should be rebuilt and any published number rechecked.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
