# Plan for the next session: k strips (three cards with a 21, possibly six cards)

Written 2026-12-04, early morning, for Paolo to read and correct before any code.
Nothing here is started. The cards are free (Paolo uses them for quantization).

## Where we are

- Fastest configuration: two cards, two colour lanes each, `--svd=gram64 --qr=cholesky64`:
  17.8 / 68.3 / 110.3 s per step at χ = 40 / 60 / 70 on 11×11 (C(t) only).
  Details: `NOTES_20261130_timing_and_scaling.md` §6p–6s; plots
  `logs/repro_fixed/stage_ab/step_time_by_layout_and_svd.png`,
  `logs/repro_fixed/lanes/twocards_lanes_by_phase.png`.
- The gates are now the smallest part of the step at χ ≥ 60; BP for C(t) and the C(t)
  product are two thirds.
- Lanes are a prototype: off by default, in test binaries only (`_lanes1gpu*`,
  `_lanes2gpu`), switched on with `CPPSIM_STREAMS`.
- Defaults (gesvd, Householder, one stream) unchanged, waiting for Paolo.

## Goal

The experiment left (Paolo): three cards with "a 21 somewhere", i.e. three strips of
7 rows, one per card, two lanes per card. If six cards arrive, the same program with six
strips. The story stays single-node scaling 1 → 2 → 3 (→ 6) cards.

## Step 0 — decisions I need from Paolo (5 minutes)

1. Lattice for the first three-card run: 21×11 (231 sites, χ up to about 68, directly
   comparable with tonight's 11×11 numbers) or 21×21 (441 sites, χ about 58–60)?
   My suggestion: 21×11 first, 21×21 as the showpiece.
2. Six cards: same node, same kind of card? Is peer-to-peer copy available between all of
   them? What lattice would you want there (six strips of a 21, or a taller lattice)?
3. Do the mixed-precision routines become the default for the generated programs?
   (They are faster and closer to double precision; today they are flags.)
4. Lanes: become a generator option `--lanes` with run-time `--streams=S`, default 1?

## Step 1 — interface note, no code (agree first)

One generator, `scripts/gen_rect_split.py`, replacing the two-strip one:

    gen_rect_split.py --nx 11 --ny 21 --cuts 7,13 [--epsilon 0.1] [--mem-estimate]

- `--cuts` lists the cut rows; k = number of cuts + 1 strips; strip i holds rows
  cut[i-1] .. cut[i] (a cut row is stored on both sides, as today).
- Rule kept from today: every cut row is odd, so all cut bonds have the same colour and
  fire in the same phase. Strips need not be equal (today's two-strip generator requires
  equal halves; that restriction goes away).
- Output: `examples/main_pauli_sweep_split_rect{NY}x{NX}_k{K}.cpp` plus one grid header
  per distinct strip height. Generated files for 11×11 (k=2, k=3) are kept in the
  repository as smoke tests.
- Run-time flags as today: `--svd=`, `--qr=`, `--streams=`, `--observables=`, `--center=`,
  `--one-card` (all strips on one device, for debugging without three cards).
- What moves from generated text into shared headers: everything that does not depend on
  the layout. The hand-written "GPU0 / GPU1" blocks become loops over a vector of strips.

      struct Strip { device, grid, state, colour context, workspace, measures,
                     row offset, cut row above (or none), cut row below (or none) };

  The step is then: for each colour before the cut colour, all strips in parallel;
  exchange across every cut; cut colour; remaining colours; interleaved norm BP over all
  cuts; C(t) BP over all cuts; sum of the partial log C(t) over the strips.

## Step 2 — what the middle strip needs (the real work)

Today's top strip has a cut below, the bottom strip has a cut above. A middle strip has
both. For each cut the existing code already does five things; they must be applied per
cut instead of once:

1. Lambda_cut injection into the stub bonds before the colour that precedes the cut colour.
2. Forward and reverse copy of the cut-row tensors (always copied, the fix of 29 Nov).
3. Interleaved norm BP: message exchange across the cut, convergence over all bonds.
4. Centre-aware BP for C(t) across the cut (centre in any strip).
5. Ownership: each cut row is counted once in n(v,t) and in the C(t) product.

Risk I see: 3 and 4 with two cuts. With one cut the exchange is a ping-pong between two
strips; with two, messages must travel strip 0 ↔ 1 ↔ 2, and the number of interleaved
iterations may grow. This is what the validation ladder is for.

## Step 3 — validation ladder (each rung must pass before the next)

| rung | run | must hold |
|---|---|---|
| a | k=2, 11×11, regenerated | output identical to today's generated two-card program |
| b | k=3, 11×11, cuts 3,7, `--one-card` | C(t) within 0.5% of the one-card run, sign alternates, n_loc(centre) ≥ C², Σ n_loc ≥ 1 |
| c | k=3, 11×11, three cards | same as b; centres in each of the three strips (sign check away from the cuts) |
| d | k=3, 21×11, χ = 40, 60 | timing by phase against tonight's table; self-checks |
| e | k=3, 21×11 or 21×21, largest χ, two lanes | the scaling point for the figure |
| f | k=6, if the cards exist | same program, `--cuts` with five rows |

Rung b uses 11×11 strips of rows 0–3, 3–7, 7–10 (4, 5 and 4 rows): unequal on purpose.

## Step 4 — short diagnostics worth doing alongside (minutes of card time each)

- Which part of the step runs on the host? During the χ=70 run both cards sat at 0% for
  stretches while the process used more than two CPU cores. If it is the C(t) product
  (48 s of 110 s at χ=70), that is the next thing to move or to parallelize, and it
  decides what a 21×21 step costs.
- Why the BP for C(t) column moves between otherwise equal runs (22 → 25 s at χ=60,
  49 → 37 s at χ=70). Print the iteration count per step next to the time.
- Fix the generator's memory estimate (workspace scales with χ⁴ and does not depend on
  the lattice; today it uses χ²·n_bonds). Formula checked against runs:
  bytes per card ≈ (16·n4 + 64·streams + 64)·χ⁴.

## Memory, ball park (formula above, n4 = 4-leg sites per card; treat as ±12%)

| lattice, strips | n4 per card | largest χ |
|---|---|---|
| 21×11, three strips | about 60 | about 68–72 |
| 21×21, three strips | 133 | about 58–61 |
| 21×21, six strips | about 60 | about 70 |

Six cards on a 21×21 would therefore buy χ (58 → about 70), or at the same χ a 41-row
lattice. Which of the two is the better story is Paolo's call (question 2).

## Order I propose for tomorrow

1. Step 0 answers.
2. Step 4 diagnostics (first hour, while we discuss the interface).
3. Step 1 note corrected by Paolo.
4. Rungs a, b, c on 11×11.
5. Rungs d, e on the 21.

Not in this plan unless Paolo asks: the 1e-12 diagonal shift (reproducibility question is
closed), lanes for the C(t) product (depends on the host-side finding), 32×32 seismic on
the new generator, `--v_hop`.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
