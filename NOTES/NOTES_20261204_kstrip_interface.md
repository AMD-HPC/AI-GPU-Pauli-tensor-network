# Interface note: one generator for k strips (for Paolo to correct before any code)

2026-12-04. Follows `NOTES_20261204_plan_kstrip.md`. Target named by Paolo: one node,
21×11, three cards, smoke test at χ=20, scaffolding as generated code, C(t) compared with
a two-card run. Nothing below is written yet.

## 1. How the code is organised today (the "teach me" part)

Three layers, and the rule that decides where a line of code goes:

| layer | holds | changes when |
|---|---|---|
| shared headers (`include/*.hpp`) | algorithms: gate, QR/SVD choices, lanes, BP, measurements | the method changes |
| generator (`scripts/gen_rect_*.py`) | layout facts: lattice size, cut rows, which bond has which colour, sizes of sub-grids, PTM tables | never by hand: it is a function of its options |
| generated program (`examples/main_..._rectNYxNX.cpp`) | the step: which strip does what, in which order, on which card | the layout changes: regenerate |

Run-time flags (`--svd=`, `--qr=`, `--streams=`, `--observables=`, `--center=`) choose
among algorithms that live in the headers. Generator options choose the layout.

What is wrong with the generated program today: it is 1100 lines in which everything
exists twice, once spelled "0" and once spelled "1" (`grid0/grid1`, `state0/state1`,
`STUB0/STUB1`, `lambda_cut_buf/lambda_boff0_buf`, two setup blocks, two threads in every
phase). A third card cannot be added by writing everything a third time.

## 2. What a cut is, in today's code

Take cut row c (odd). Row c is stored on BOTH sides: it is the last row of the strip above
and row 0 of the strip below. Its ownership alternates inside a step:

1. Colours 0, 1, 2: the UPPER strip evolves row c (it holds the vertical bonds c−1 → c,
   colour 2). The lower strip's copy is stale.
2. Forward copy: row c tensors, upper → lower.
3. Colour 3: the LOWER strip evolves row c (it holds the cut bonds c → c+1, colour 3).
4. Reverse copy: row c tensors, lower → upper.

Each side replaces the bonds it does not hold by "stub" bonds to a row of ghost sites, and
receives the other side's bond weights (Lambda) for them:

- upper strip: stubs below row c stand for the cut bonds; Lambda comes from the lower strip.
- lower strip: stubs above its row 0 stand for the bonds c−1 → c; Lambda comes from the
  upper strip.

After the gates: norm BP interleaved across the cut (for n(v,t)), centre-aware BP across the
cut (for C(t)), and each site and bond counted once (ownership masks).

So there are exactly two roles at a cut: **the side above** and **the side below**.
Both roles are already written and validated.

## 3. The idea for k strips

A middle strip is nothing new: it plays "the side below" at its top cut and "the side
above" at its bottom cut. All cut rows are odd, so every cut goes through the same four
moments of the step at the same time.

So the program needs two kinds of object and loops over them:

    Strip { card, grid, state, colour context, workspace, measures,
            first row, last row,
            cut above (or none), cut below (or none) }

    Cut   { row, strip above, strip below,
            stubs + ghost sites + Lambda buffers on each side,
            copy buffers on each side,
            forward_copy(), reverse_copy(), exchange_lambda(),
            exchange_norm_messages(), exchange_ct_messages() }

and the step becomes (each "for all strips" is one thread per strip, as today):

    for all cuts:   inject Lambda into the stubs
    for all strips: colours 0, 1, 2            (lanes inside, if --streams > 1)
    for all cuts:   forward copy
    for all strips: colour 3
    for all cuts:   reverse copy
    for all strips: site kick
    for all cuts:   refresh ghost sites
    C(t):   repeat { for all strips: one BP sweep;  for all cuts: exchange } until converged
            sum over strips of the partial log C(t)
    n(v,t): the same loop with the norm BP, then profile per strip

`Strip` and `Cut` and the step above go into a shared header (`include/strips.hpp`): they
do not depend on the lattice. With k = 2 this is exactly today's program.

## 4. What the generator does

    scripts/gen_rect_split.py --nx 11 --ny 21 --cuts 7,13 [--epsilon 0.1] [--mem-estimate]

- `--cuts`: the cut rows, all odd, increasing. k = number of cuts + 1. No cut = one strip =
  the one-card program (so the one-card program also comes from the generator).
- Strips need not be equal. 21 rows: `--cuts 7,13` gives rows 0–7, 7–13, 13–20 (8, 7, 8).
  Two cards on 21 rows: `--cuts 11` gives rows 0–11 and 11–20 (12 and 10 rows).
- It writes:
  - one grid header per distinct strip height (`include/rect_8x11.hpp`, ...), as today;
  - the PTM data file for the whole lattice, as today;
  - `examples/main_split_rect21x11_k3.cpp`: about 150 lines. A table of strips (rows, grid
    class), a table of cuts (row), argument parsing, and one call to the shared step. No
    physics and no "0/1" in it.
  - the Makefile target.
- `--mem-estimate` uses the checked formula, per strip:
  bytes ≈ (16·n4 + 64·streams + 64)·χ⁴ (×2 in double precision).
- A generated program compiles in single and in double precision (`-DSCALAR_DOUBLE`).

Run-time flags of the generated program: `--svd=`, `--qr=`, `--streams=`,
`--observables=both|ct|nvt`, `--center=`, `--bp-max=`, `--cards=0,1,2` (which physical card
each strip uses; `--cards=0,0,0` puts all strips on one card, which replaces `--one-card`
and lets us debug three strips without three cards).

Kept in the repository as smoke tests: the generated files for 11×11 with k = 1, 2, 3.

## 5. Order of work, each step checked before the next

| step | what | check |
|---|---|---|
| 1 | `strips.hpp` with k = 2 only; generated 11×11 k=2 | output identical to today's `main_pauli_sweep_2gpu_rect11x11` (χ=10 and χ=20, 40 steps) |
| 2 | unequal strips, k = 2 | 11×11 `--cuts 3` and `--cuts 7` against the one-card run: C(t) within 0.5%, sign alternates, n_loc(centre) ≥ C², Σ n_loc ≥ 1 |
| 3 | middle strip, k = 3 on 11×11 (`--cuts 3,7`), all on one card, then on three | same checks; centre in each of the three strips |
| 4 | 21×11: k = 3 (`--cuts 7,13`) on three cards and k = 2 (`--cuts 11`) on two, χ=20 | Paolo's smoke test: the two C(t) curves against each other |
| 5 | 21×11 at χ = 40, 60 with lanes; timing by phase | the scaling point |

Step 1 is the large one (moving the two-of-everything code into loops without changing a
digit). Steps 2–4 are then mostly generator options.

## 6. Risks I see

- The BP across two cuts. With one cut the exchange is a ping-pong; with two, information
  from strip 0 reaches strip 2 only after two exchanges, so the number of interleaved
  iterations may grow. Late steps at high χ already show slow BP convergence (§6t).
- Step 1 touches code that took a week of fixes (sync, sign, ownership). The identical-output
  check is the protection; I will not go to step 2 until it passes.
- Three threads plus lanes on one host: fine on this machine, but the per-card rate may
  drop if the host cores are busy.

## 7. Questions for Paolo

1. Names: `gen_rect_split.py`, `main_split_rect{NY}x{NX}_k{K}`, `strips.hpp` — acceptable?
2. Should the old generator and the old generated two-card programs stay in the repository
   once step 1 reproduces them (I suggest yes, until the 21×11 has run)?
3. `--cards=` as the only way to place strips (replacing `--one-card`): acceptable?
4. Defaults of the generated program: keep gesvd / Householder / one lane, or switch to
   gram64 / cholesky64 (and say so in the log header)?
5. Two nodes: out of scope here. The `Cut` object is the only place that copies between
   cards, so a network transport would later go there and nowhere else. Agreed?

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
