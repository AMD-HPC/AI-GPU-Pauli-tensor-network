# k strips: generator, shared step, and the first three-card runs (2026-12-04)

Follows `NOTES_20261204_kstrip_interface.md` (the design, with Paolo's answers:
names yes; keep the old generator and programs until the process is validated; `--cards=`
yes, "think of this as a notebook that shows how we do a split"; defaults stay gesvd /
Householder / one lane because they are also our reference; two nodes not our business yet).

## What exists

- `include/strips.hpp` — `Strip`, `Cut`, and the whole step as loops over them
  (`split::run_split`). No "0/1" anywhere. Its header comment explains a split.
- `scripts/gen_rect_split.py --nx NX --ny NY --cuts c1,c2,...` — writes the grid header of
  each distinct strip height, its PTM table, and a ~50-line program
  `examples/main_split_rect{NY}x{NX}_k{K}_c{cuts}.cpp` (a table of strips + one call).
  Checks: cut rows odd and increasing, strips of at least 3 rows. `--mem-estimate` uses
  bytes ≈ (16·n4 + 64·streams + 64)·χ⁴ per strip (FP32 and FP64 columns).
- Makefile: one pattern rule `main_split_%`.
- Run-time: `--cards=0,1,2` (physical card of each strip; `--cards=0,0,0` = all strips on one
  card, for debugging), `--streams=S`, `--svd=`, `--qr=`, `--observables=`, `--center=`,
  `--perturb-bond=`, `--bp-il=`.

Differences from the interface note:

- The cut rows are in the program name (`..._k3_c7_13`): two layouts with the same number of
  strips would otherwise collide.
- Older hand-written grid headers without `v_row_offset` (`rect_4x11.hpp`, `rect_5x11.hpp`)
  are not overwritten; the strip header is then `rect_{H}x{NX}_split.hpp`.
- One PTM entry: with uniform couplings all bonds of a table are identical (checked), and two
  data headers cannot be included together (same helper function name in each). Per-bond
  tables stay a future generator option.
- Dropped in the new program: `--gpu0_only`, `--bp-diag`, `--one-card*` (replaced by `--cards=`).
- One strip (no cut) is not generated yet.
- Lanes are keyed by physical card: with several strips on one card, `--streams` > 1 is not
  supported.

## Validation ladder (all default algorithms; logs in `logs/repro_fixed/kstrip/`)

Rung 1 — two strips through the new code = the old two-card program, byte for byte, all
line types (PAULI_NL, PAULI_NLOC, FMEAN, C_NL, PLOGCT, CHISTAT, BP iterations):

- 11×11 χ=10, 40 steps, centre 61;
- χ=20, 40 steps, centre 17, `--svd=gram64 --qr=cholesky64`, two lanes;
- χ=20, 20 steps, `--perturb-bond=120,0.8 --observables=nvt`.

Rungs 2–3 — 11×11, χ=10, 40 steps, against the one-card program (`compare.py`):

| layout | max \|ΔC\| | rel | max \|Δn_loc\| | sign, n(c) ≥ C², Σn ≥ 1 | C(t) BP rounds, max |
|---|---|---|---|---|---|
| k=2, cut 5 | 3.2e-4 | 0.14% | 1.6e-3 | ok | 29 |
| k=2, cut 3 | 1.9e-4 | 0.08% | 6.9e-4 | ok | 29 |
| k=2, cut 7 | 5.4e-4 | 0.19% | 3.6e-3 | ok | 31 |
| k=3, cuts 3, 7, three cards | 7.0e-4 | 0.30% | 1.8e-3 | ok | 29 |
| k=3 on one card (`--cards=0,0,0`) | same output as on three cards (difference 0) | | | | |

The middle strip works; the second cut costs no extra BP rounds here.

Rung 4 — Paolo's smoke test: 21×11, χ=20, 40 steps, centre 116 (row 10, col 5),
three cards (`--cuts 7,13`: rows 0–7, 7–13, 13–20) against two cards (`--cuts 11`: rows 0–11,
11–20):

- C(t): max difference 1.1e-4 (0.04%) over 40 steps; sign alternates; bounds hold.
- n_loc: grows smoothly from 1e-6 (steps 1–10) to a 99th percentile of 4e-3 (steps 21–40).
  Four site-steps differ by more than 1e-2, all late (steps 38, 40), three of them on
  boundary-column sites, the largest 5.9e-2 at (6,10) step 40. Those boundary sites show
  one-step dips in BOTH runs at late steps (e.g. (14,0) step 40: 0.790 / 0.794), so I read it
  as χ=20 truncation noise on a saturated lattice, not a cut defect. Not proven: a one-card
  21×11 run would settle it (needs the one-strip program).
- BP rounds, mean / max: C(t) 15.3 / 32 (three strips) against 14.9 / 28 (two); norm BP
  17.2 / 44 against 17.1 / 46. The second cut is absorbed, as Paolo expected.
- Time per step at step 40 (default algorithms, small χ, not a scaling number): 36.7 s on
  three cards, 46.1 s on two.

Rung 5 — 21×11, three cards against two, `--svd=gram64 --qr=cholesky64 --streams=2
--observables=ct`, 40 steps, centre 116 (logs `21x11_k{3,2}_chi{40,60}_mixed_lanes2_ct.log`).
Seconds per step, steps 26–40:

| χ | cards (strip rows) | gates | BP for C(t) | C(t) product | sum |
|---|---|---|---|---|---|
| 40 | 2 (12, 10) | 13.0 | 2.95 | 0.06 | 16.0 |
| 40 | 3 (8, 7, 8) | 8.4 | 2.03 | 0.06 | 10.4 |
| 60 | 2 (12, 10) | 30.0 | 15.2 | 0.21 | 45.4 |
| 60 | 3 (8, 7, 8) | 21.1 | 10.7 | 0.19 | 31.9 |

- Three cards against two: 1.54× at χ=40, 1.42× at χ=60. The ideal for these layouts is
  12/8 = 1.5 (the step waits for the tallest strip), so the third card is used fully.
- C(t), three cards against two: 2e-6 (χ=40) and 3e-6 (χ=60) over 40 steps, with a
  different placement of the cuts. Sign alternates. (At χ=20 with the default FP32
  routines the same comparison gave 1.1e-4.)
- C(t) BP rounds, max: 33 and 31 with two cuts.
- For scale: 11×11 (121 sites) on two cards takes 24.7 s per step at χ=60 (§6t of the
  timing notes); 21×11 (231 sites) on three cards takes 31.9 s.
- Bond dimensions at step 40 (CHISTAT): mean 35.5 of 40, 51.6 of 60; min 7 and 9 (edge
  bonds), so the lattice is not fully saturated at χ=60.

## Next

1. One-strip program from the generator (then a one-card 21×11 reference at χ=20).
2. (done, rung 5) Remaining for the scaling figure: one card on 21×11 (needs item 1; fits
   up to χ≈58 in FP32), and χ=70 on three cards.
3. Double-precision build of the split programs (check that they compile and run).
4. Largest χ on three cards (memory estimate: 73 single, 62 double).

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
