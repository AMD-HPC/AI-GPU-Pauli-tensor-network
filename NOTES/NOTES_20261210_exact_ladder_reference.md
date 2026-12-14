# Exact references on the ladder: the jump is the squared network, not the dynamics (10 Dec 2026)

Follows CF's review (`NOTES_20261209_cf_review.md`, §2 and §3.1). It changes the reading of
the jump of the Pauli-weight map (`NOTES_20261208_plaquette_echo.md`, review paper §5).

## The point of the review

The program estimates n(v,t) by a BP on the **entrywise-squared** network (ψ², bond
dimension χ; `if (sq) v *= v` in `vs_diag_partial_kernel`, `square_elements`). The true
Σ_P c_P² is the **double-layer** network (ψ×ψ, bond dimension χ²). The two agree when the
cross terms (bond indices of the two copies different) vanish: on a tree in the canonical
gauge. On a lattice with loops the squared network is an approximation in addition to BP.
My earlier statement "the diagonal messages are exact for our state" checked the messages
of the squared network, not those cross terms. CF is right.

## The test

`NV_DUMP_DIR=dir NV_DUMP_STEPS=a-b` (new, `include/strips.hpp`, one strip) writes the site
tensors. `scripts/exact_ladder_nvt.py` contracts the two-row ladder exactly, column by
column, in two ways, and compares with the BP values of the log:

- **A**: exact contraction of the ψ² network (what the BP approximates);
- **B**: exact contraction of the double-layer network (the true n(v,t) of the stored state).

The script is checked against a brute-force sum on a random 2×3 ladder (1e-16).
Ladder 2×41, source (1,20), nominal gate, mixed precision. Mean of n over the 82 sites:

| χ=10 | step 20 | 30 | 33 | 36 | 40 | 49 | 50 | 60 | 80 |
|---|---|---|---|---|---|---|---|---|---|
| BP (the program) | 0.0593 | 0.0516 | 0.0470 | 0.0445 | 0.0434 | 0.0461 | **0.2648** | 0.2726 | 0.5065 |
| A, exact ψ² | 0.0585 | 0.0556 | 0.0740 | 0.3447 | 0.4434 | 0.4460 | 0.4452 | 0.4900 | 0.5039 |
| B, exact double layer | 0.0592 | 0.0508 | 0.0470 | 0.0452 | 0.0448 | 0.0471 | 0.0475 | 0.0484 | 0.0515 |
| sum of weights, ψ² | 1.09 | 1.17 | 1.42 | 55.5 | 1.7e8 | 4.0e10 | 3.2e9 | 3.8e13 | 2.2e14 |
| sum of weights, double layer | 1.13 | 1.12 | 1.16 | 1.26 | 1.38 | 1.65 | 1.68 | 2.10 | 1.03 |

Full tables: `logs/repro_fixed/normbp/exact_ladder_chi{10,6}_steps1_80.txt`.

At the nominal bond dimension, around the jump (`exact_ladder_chi20_steps24_29.txt`):

| χ=20 | step 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|
| BP (the program) | 0.0834 | 0.0832 | 0.0831 | **0.2468** | 0.2795 | 0.2872 |
| A, exact ψ² | 0.1034 | 0.1341 | 0.1781 | 0.2891 | 0.3913 | 0.3245 |
| B, exact double layer | 0.0825 | 0.0825 | 0.0822 | 0.0815 | 0.0813 | 0.0809 |
| sum of weights, ψ² | 1.52 | 2.02 | 3.06 | 13.4 | 856 | 41.2 |
| sum of weights, double layer | 1.045 | 1.049 | 1.054 | 1.060 | 1.066 | 1.079 |

Same picture: the true mean is flat (0.0825 → 0.0809), the BP is on it until step 26
(largest difference at a site 0.016–0.020), the squared network is already off (0.10–0.18),
and at step 27 the BP goes to the squared network's side.

## What it shows

1. **The true Pauli weight does not jump.** B is smooth for all 80 steps (largest change of
   the mean in one step 0.0056 at χ=10, 0.0054 at χ=6). This is the first exact reference
   for n(v,t) after the jump.
2. **Before the jump the BP is right.** While it is on the old solution, the BP mean differs
   from the true one by 0.0006 on average (χ=10) and the largest difference at a site is
   0.06.
3. **The squared network goes wrong first, by itself.** Its exact contraction leaves the
   true value at step 33 (χ=10), 34 (χ=6), about 23 (χ=20): its sum of weights, which
   should stay near that of the true network (1 to 2.4), grows without bound (1e8 by step
   40, 1e17 later) and its map is filled (mean 0.44).
4. **The BP then holds the old solution for a while and jumps to the exact value of the
   squared network.** χ=10: squared network wrong from step 33, BP jumps at 50, and at step
   80 BP = 0.5065 against A = 0.5039 (largest difference at a site 0.02). χ=20: wrong from
   about 23, BP jumps at 27. χ=6: wrong from 34, BP has not jumped by step 80 and is still
   on the true value (0.0439 against 0.0455).

So the jump is the BP **succeeding** on the wrong network. For the steps in between, the
warm-started BP is closer to the truth than the exact contraction of its own network.
This is the second row of CF's table ("A jumps too, B does not: the ψ² surrogate fails,
not BP: fix the network, not the BP"), with the addition that A fails earlier than the BP.

## The right thing for the squared network: matrix messages (Paolo's question, 10 Dec)

A BP on the double layer keeps a full χ×χ matrix on each directed bond:

    M_out[i,i'] ∝ Σ_p Σ_{j,j',k,k',l,l'} ψ[i,j,k,l;p] ψ[i',j',k',l';p] M_a[j,j'] M_b[k,k'] M_c[l,l']

The program's norm BP is this update with every message forced to be diagonal (it stores
χ×χ messages and reads only the diagonal, stride χ+1). On 6 Dec I wrote that the two are
equivalent because "off-diagonal entries stay zero". That is true of the ψ² update, which
cannot create them, and false of the update above: the cross terms ψ[i,…]ψ[i',…] feed the
off-diagonal entries unless the gauge is exactly canonical. That statement was my error.

Tested offline on the saved tensors (`scripts/exact_ladder_nvt.py --bp2 cold`), starting
from identity messages at every step, so with no help from a warm start. Mean of n:

| χ=10 | step 20 | 36 | 40 | 49 | 50 | 51 | 60 | 80 |
|---|---|---|---|---|---|---|---|---|
| program (diagonal messages) | 0.0593 | 0.0445 | 0.0434 | 0.0461 | **0.2648** | 0.2643 | 0.2726 | 0.5065 |
| matrix messages, cold start | 0.0596 | 0.0467 | 0.0453 | 0.0476 | 0.0479 | 0.0479 | 0.0478 | 0.0504 |
| exact double layer (truth) | 0.0592 | 0.0452 | 0.0448 | 0.0471 | 0.0475 | 0.0475 | 0.0484 | 0.0515 |
| sweeps of the matrix BP | 24 | 34 | 48 | 216 | 328 | 892 | 72 | 28 |

| χ=20 | step 24 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|
| program | 0.0834 | 0.0831 | **0.2468** | 0.2795 | 0.2872 |
| matrix messages, cold start | 0.0870 | 0.0876 | 0.0874 | 0.0871 | 0.0867 |
| exact double layer (truth) | 0.0825 | 0.0822 | 0.0815 | 0.0813 | 0.0809 |

- The matrix-message BP has no jump and stays on the truth: within 0.001 of the true mean
  at χ=10 (largest error at a site 0.07), within 0.006 at χ=20.
- It does this from a cold start, so the correct solution is its own fixed point and not
  an inheritance from earlier steps.
- At χ=10 it needs many more sweeps around steps 49–51 (216, 328, 892 against 20–50
  elsewhere): the fixed point is reached slowly exactly where the diagonal BP gives up.
  Worth understanding.
- Cost in the program: a message becomes χ² numbers (memory negligible next to the site
  tensors), and one update costs about χ times more than the diagonal one (contract one
  copy of the tensor with three matrices, then with the other copy). Not implemented in
  the GPU code yet.

## The night of 9–10 Dec: the matrix-message BP in the program, wider strips, 21×21

Everything below is with `--svd=gram64 --qr=cholesky64`, one source, nominal gate unless said.

### 1. In the GPU code: `NV_FULL=1`

`include/measures.hpp`: `bp_update_norm_full` (matrix messages), the matching read-out in
`compute_pauli_profile`, and a line `NV_LNZ x` per step = Bethe estimate of ln Σ_P c_P²
(sites minus bonds). Default behaviour unchanged. With several strips the `NV_LNZ` line is
printed once per strip and includes the stub bonds: it is **not** meaningful there yet (one
strip only).

### 2. Exact references on wider strips

`scripts/exact_strip_nvt.py` contracts the double layer exactly for any number of rows (the
boundary holds χ^(2·rows) numbers: 3 rows at χ=10, 5 rows at χ=4 or 5). Checked against a
brute-force sum on a random 3×3 lattice (2e-16) and against the ladder script.
`python3 scripts/summarize_strip_references.py`:

| strip | χ | exact: largest change of the mean in one step | squared network BP: jump | matrix BP: jump | matrix BP: largest change | mean of abs(matrix − exact) over 80 steps (largest) | Bethe ln Z |
|---|---|---|---|---|---|---|---|
| 2×41 | 10 | 0.0056 | step 50 | none | 0.0058 | 0.0007 (0.0024) | 0.00–0.27 |
| 3×41 | 8  | 0.0074 | step 34 | none | 0.0055 | 0.0021 (0.011) | 0.00–0.38 |
| 3×41 | 10 | 0.0206 | step 34 | none | 0.0055 | 0.0062 (0.033) | 0.00–0.67 |
| 5×41 | 4  | 0.0035 | step 53 | none | 0.0036 | 0.0007 (0.0023) | 0.00–0.42 |
| 5×41 | 5  | 0.0036 | none in 80 | none | 0.0038 | 0.0014 (0.0041) | 0.00–0.38 |

- The true mean never jumps on any strip. The squared-network BP jumps on four of the five.
- The matrix BP follows the truth, but it is still a BP: on 3×41 at χ=10 the true mean rises
  from 0.043 (step 48) to 0.071 (step 53) and is back at 0.043 by step 64; the matrix BP stays
  at 0.038 through it (largest difference at a site 0.24). The exact ln Z there is 1.3–1.6;
  the Bethe value of the run never exceeds 0.67.
- Ladder at χ=20 (exact only for steps 24–29): matrix BP 0.0870–0.0876 against 0.0825–0.0809,
  no jump in 80 steps (largest change 0.0062).

### 3. The matrix BP has other solutions; how the right one is kept

Three observations, all reproduced offline with `scripts/nvt_matrix_bp.py` (batched engine,
double precision) on saved tensors:

1. **Cold start finds a wrong solution.** From uniform messages at every step the matrix BP
   gives the good map until step 33 (3×41, χ=10) or 36 (21×21, χ=20), and after that mostly a
   different one: mean 0.17 or 0.30 on 3×41 (truth 0.04), 0.10–0.17 on 21×21. Its Bethe ln Z is
   −2 to −9 (good solution: +0.1 to +0.4).
2. **A partial cold start is enough.** The first GPU version restarted the two messages of a
   bond from the identity whenever the bond changed dimension (as the diagonal BP always did).
   With it 21×21 χ=20 jumped at step 48 (mean 0.025 → 0.255 → 0.51; ln Z 8.8 → 41), and 3×41
   χ=8 left the truth for steps 34–36 (0.17) and came back. At step 48, 29 of the 840 bonds
   had changed dimension. Offline, the same reset reproduces the jump at step 48 (0.247);
   keeping the messages does not jump. Loose tolerance, single precision and no
   symmetrization do **not** reproduce it. Fix (commit 1eedd0d): under `NV_FULL` a bond that
   changes dimension keeps the common block of its message, new rows and columns zero.
   `NV_RESET=1` restores the old behaviour.
3. **Critical slowing down.** On 21×21 χ=20 the rounds needed to reach 1e-10 offline grow
   76, 95, 121, 158, 215, 348, 795, 807 over steps 36–43 and then fall back (346, 189, …, 23
   at step 56). In the program (20 warm-up rounds, then to 1e-5, limit 200): 1 round after
   the warm-up at almost every step, then 11, 37, 118, 200, 175, 54, 47, 41 at steps 40–47.
   The same steps for the source at (5,5). On the ladder at χ=10 the slow steps are 49–51,
   on the hexagonal lattice with the strong gate 57–58. The limit of 200 was hit at one or two
   steps with a last change of 7e-5; the run stayed on the good solution.

### 4. 21×21, χ=20, 60 steps, with the corrected program

`python3 scripts/summarize_21x21_two_bps.py`:

| run (one card) | squared network BP | matrix BP | Bethe ln Z | time |
|---|---|---|---|---|
| source (10,10) | jump at step 25 | no jump, largest change 0.0032; mean 0.0267, 0.0359, 0.0295, 0.0266, 0.0244, 0.0234 at steps 10…60 | 0–0.43 | first 40 steps 709 s → 1089 s; 60 steps 3156 s, of which steps 41–47 take 1318 s |
| source (5,5) | jump at step 27 (28 on three strips) | no jump, largest change 0.0032; mean 0.0221 at step 60 | 0–0.43 | 60 steps 2469 s |
| hexagonal (`--brick`), nominal gate, 80 steps | no jump | no jump; the two maps agree to 0.019 at every site | 0–0.10 | 541 s → 478 s |
| hexagonal, hopping angle 0.2 (`gates/xy020.txt`), 80 steps | **jump at step 69** (0.0056 → 0.60) | no jump, largest change 0.0029 | 0–0.38 | 782 s → 904 s |

- Offline double-precision matrix BP (warm, 1e-10) against the program, steps 30–56: means
  within 4.6e-5, sites within 9e-4.
- BP time per step at χ=20 on one card: 2.4 / 5.7 / 3.4 s (squared) against 9.3 / 19.9 /
  17.0 s (matrix) at steps 10 / 20 / 30.
- **The hexagonal lattice does jump** with the squared network when the gate is strong
  enough (CF's 3.4). "Only loops of four bonds" is withdrawn: loops of six delay it (step 9
  on the ladder → step 69 on the hexagonal lattice with the same gate).
- Three strips on three cards (`main_split_rect21x21_k3_c7_13`, `--streams=2`), source (10,10),
  60 steps: no jump; equal to the one-strip run to 3e-6 for 29 steps and 6e-4 at a site over the
  60 steps (largest at the slow step 43), 4e-5 in the mean. 2060 s (squared network: 555 s; one
  card with the matrix BP: 3156 s).
- Three strips at χ=30, source (10,10), 60 steps: no jump with the matrix BP (largest change
  0.0037; the squared BP jumps at step 37); slow steps 34–40 (most 187 rounds); 6586 s against
  961 s. χ=40: no jump in the first 42 steps (squared: step 31), slow steps from 39; the run was
  still going when this was written (12131 s for 42 steps).
- Seismic 32×32, bond 200, three cards, 3 steps (`speed/k3_mixed_full`): scores 5.7669 / 3.4739,
  identical to the squared-network trial to four decimals; maps equal to 5e-5; 47 s per run in
  place of 14 s (the BP of step 3 takes 31 s in place of 2.6 s). The scan keeps the squared
  network.
- There is no exact reference on 21×21. The evidence that the matrix-BP map is the right one
  is indirect: no jump, a total weight of order 1, agreement with an independent
  implementation, and the behaviour on the strips.

### 5. Day of 10 Dec: clean timings, two cards, the switch, 21×21 at χ=20, 60 steps

`python3 scripts/summarize_bp_time.py`, `scripts/plot_gate_and_bp_time_by_step.py`.

| layout | BP | jump | gates | n(v,t) BP | whole run |
|---|---|---|---|---|---|
| one card | χ | step 25 | 665 s | 283 s | 1210 s |
| one card | χ×χ | none | 656 s | 2239 s | 3156 s |
| one card | χ to step 19, χ×χ from 20 (`NV_FULL_FROM=20`) | none | 659 s | 2097 s | 3018 s |
| two cards (cut at row 11) | χ | step 25 | 319 s | 267 s | 745 s |
| two cards | χ×χ | none | 292 s | 2166 s | 2619 s |
| three cards | χ | step 28 | 249 s | 194 s | 555 s |
| three cards (clean rerun) | χ×χ | none | 239 s | 1578 s | 1928 s |

- **The switch works.** `NV_FULL_FROM=N`: χ BP for steps 1..N−1, χ×χ BP from step N, started from
  the χ BP's messages (they are stored as χ×χ matrices with a zero off-diagonal). 21×21, switch
  at 20: equal to the χ×χ run from step 1 to 2.2e-7 at every site, steps 20–60. 3×41 χ=10,
  switch at 20: equal to 9e-8, steps 20–80. Saving small (138 s of 3156 s): the cost is late.
- **Cards:** the gates gain 2.2× and 2.7× on two and three cards, the χ×χ BP 1.03× and 1.42×.
  The number of rounds per ordinary step is about the same for the two BPs (1 on one card,
  11–16 on two and three, because of the exchange across the cuts); what differs is the cost
  of a round (7× at χ=20, 19× at χ=30 on three cards).
- The first three-card χ×χ run shared a card with another job for 27 steps: its gate time was
  inflated (364 s against 239 s), its BP time and its maps were not (maps equal to 4e-6).
- 21×21 χ=40 on three cards with the χ×χ BP: stopped by hand at step 43, no jump up to there
  (χ BP: step 31); 12131 s for 42 steps.
- BP with streams or batched updates: not in the program. The offline batched version does a
  round of 21×21 χ=20 in about 0.28 s in double precision against about 1.4 s in the program.

### 6. 11×11, both BPs, 40 steps, one card (10 Dec)

Purpose (Paolo): 11×11 to show where the χ BP is enough, 21×21 to show where the χ×χ BP is needed.
`logs/repro_fixed/normbp/11x11_k1_chi{20,30,40}_c5_5_{chi,full}.log`, source at the centre.

| χ | jump (either BP) | largest site difference, steps 1–10 / 1–20 / 1–40 | mean at step 40, χ / χ×χ | χ×χ BP slow steps | time, χ → χ×χ |
|---|---|---|---|---|---|
| 20 | none | 0.004 / 0.042 / 0.095 | 0.073 / 0.097 | none | 280 s → 544 s |
| 30 | none | 0.006 / 0.030 / 0.130 | 0.098 / 0.134 | 37–39 (200 rounds) | 434 s → 2575 s |
| 40 | none | 0.006 / 0.022 / 0.154 | 0.154 / 0.218 | none | 785 s → 4071 s |

- Neither BP jumps (largest change of the mean 0.012–0.016 per step in both).
- They agree to 0.006 at every site for 10 steps and separate after about 20: by step 30–40 the χ
  BP's mean is 25–30% below the χ×χ BP's. No exact reference on 11×11.
- So on 11×11 the χ BP is enough for the scan and for short runs; its late maps are not the
  χ×χ BP's. The paper's sentence "on 11×11 the χ BP shows nothing wrong" needs this qualifier
  (waiting for Paolo).

### 7. The two BPs cannot be alternated; the redo at the jump works (10 Dec, Paolo's questions)

- `NV_FULL_FROM=N` at or one step after the χ BP's jump: 3×41 χ=10 (jump at 34), switch at 34 or
  35: good from that step, within 0.002 of the χ×χ run to step 80. Switch at 40: wrong for five
  steps (mean 0.175, ln Z −4.5), then back on the good solution by step 45. 21×21 χ=20 (jump at
  25), switch at 25: on the smooth solution, 8e-7 from the χ×χ run at step 45. Switch at 26
  (one step after the jump) and at 30 (five steps after, the χ BP's mean is 0.61 by then): on
  the smooth solution from the first χ×χ step (0.031, 0.029), ln Z 0.3; 6e-8 at step 43 for 26.
  On 21×21 the late switch did not go through a wrong solution, unlike 3×41 at step 40.
- `NV_FULL_TO=M` (back to the χ BP after step M): 3×41 χ=10, χ×χ at step 34 only: the χ BP is
  wrong again at step 35 (0.252) and on the filled map at 36. χ×χ for steps 34–38: the χ BP holds
  two steps and fails at 41. It converges in 1–5 rounds, to the wrong solution. So the rule is
  one-way: χ BP until its first non-smooth step, redo that step with the χ×χ BP, keep it.
- Off-diagonal share of the converged χ×χ messages (sum of squares off the diagonal over the
  total; `scripts/nvt_matrix_bp.py` prints it): 21×21 χ=20: about 1e-4 through step 42, then
  2e-4 (43), 6e-4 (46), 1.4e-3 (56); slow steps 41–47. Ladder χ=10: zero to four decimals
  through step 48, 0.003 (54), 0.010 (60), 0.012 (66), zero again by 78; slow steps 51–56. The
  slow steps are where the off-diagonal part switches on. Two cases, coarse measure.

### 8. The χ×χ BP on concurrent streams: `NV_STREAMS=S` (10 Dec, Paolo's question)

`include/measures.hpp`: `bp_one_message_full` (one message, with everything it needs passed in),
`bp_update_norm_full_lanes` (the sites in two classes such that every bond joins the two; the
messages sent by one class are independent and run on S streams, then the other class). Uses
the lanes of `lanes.hpp` (stream, rocBLAS handle, workspace). Default S=1: the old bond-by-bond
order, results bit-identical to before (checked on 3×41). With S>1 the order of the updates in
a round changes, the fixed point does not.

| case | BP time, one stream | with streams | maps against one stream |
|---|---|---|---|
| 3×41 χ=10, 80 steps, S=2 | 21.1 s | 12.9 s | no jump; same distance from the exact value (0.0062 in the mean); 7.8e-3 at a site at worst |
| 21×21 χ=20, one card, 30 steps, S=2 | 379 s | 174 s (2.2×) | 7e-7 |
| same, S=3 | 379 s | 127 s (3.0×) | 7e-7 |
| same, S=4 | 379 s | 174 s (2.2×) | 7e-7 |
| 21×21 χ=20, three cards, 22 steps, S=3 | 291 s | 103 s (2.8×) | 6e-6 |

BP time at step 20 on one card against S: 19.9 s (1), 9.4 (2), 6.7 (3), 9.5 (4), 7.8 (5), 6.8 (6),
7.6 (8). Not monotonic, 3 and 6 best, reproduced on other cards and with a shared job counter
in place of a fixed share per stream: **not understood**. The gates are unchanged (261 s).
With S=3 the χ×χ BP at χ=20 costs 6.7 s per step against 12 s for the gates on one card.

### 8b. Streams at larger χ (night of 10–11 Dec)

21×21, three cards, source (10,10), 60 steps, χ×χ BP on three streams (`..._full_s3.log`):

| χ | jump | largest change | slow steps (most rounds) | χ×χ BP, one stream → three | whole run |
|---|---|---|---|---|---|
| 30 | none (χ BP: 37) | 0.0037 | 34–40 (194) | 5881 s → 2284 s (2.6×) | 6586 s → 2964 s |
| 40 | none (χ BP: 31) | 0.0042 | 39–45 (200) | first 43 steps: 12449 s → 5940 s (2.1×) | 60 steps: 9537 s (gates 767 s) |

- χ=40 is now complete to 60 steps: no jump. Mean of the map 0.0315, 0.0632, 0.0704, 0.0639,
  0.0548, 0.0510 at steps 10…60.
- Maps against the one-stream runs: χ=40 equal to 1e-5 over the 43 common steps; χ=30 equal to
  1e-3 except at step 59, where one site differs by 0.022 (not looked into).

11×11, one card, 40 steps, χ×χ BP one stream → three streams:

| χ | BP of the 40 steps | per step, steps 21–40 | maps |
|---|---|---|---|
| 20 | 318 s → 117 s (2.7×) | 7.9 s → 3.2 s | 7e-7 |
| 30 | 2216 s → 911 s (2.4×) | 33.5 s → 13.8 s | 2e-6 |
| 40 | 3467 s → 1668 s (2.1×) | 104 s → 50 s | 3e-6 |

The gain from the streams falls with χ (2.7, 2.4, 2.1), as with the gate streams: a message
becomes a bigger job and fills more of the card by itself.

### 8c. 11×11 up to the largest χ of one card (night of 10–11 Dec)

One card, source at the centre, 40 steps; χ BP run and χ×χ BP run (three streams) on the same
options. Per step = median over steps 21–40. χ=20–40 with three streams from §8b.

| χ | gates per step | χ BP per step | χ×χ BP per step, 3 streams | χ×χ BP / gates | run: χ BP → χ×χ BP |
|---|---|---|---|---|---|
| 20 | 5.8 s | 1.4 s | 3.2 s | 0.6 | 280 s → (117 s of BP) |
| 30 | 9.3 s | 2.0 s | 13.8 s | 1.5 | 434 s → (911 s of BP) |
| 40 | 16.0 s | 5.4 s | 50 s | 3.1 | 785 s → (1668 s of BP) |
| 50 | 25.2 s | 16.7 s | 95 s | 3.8 | 1505 s → 4031 s |
| 60 | 39.2 s | 36.4 s | 181 s | 4.6 | 2910 s → 7331 s |

- No jump in either BP at χ=50 and 60 (largest change of the mean 0.017–0.019 per step), no slow
  steps for the χ×χ BP, ln Z 0–0.43. Three streams fit in memory at χ=60 (66% of the card).
- The two maps separate as at χ=20–40: equal to 0.006 at every site for 10 steps, 0.02 by step
  20, 0.16 at step 40; mean at step 40: 0.164 (χ BP) against 0.232 (χ×χ BP) at χ=50, 0.166
  against 0.239 at χ=60.
- With three streams the χ×χ BP is below the gates at χ=20 and above them from χ=30, by a
  factor that grows to 4.6 at χ=60. The χ BP itself reaches the cost of the gates at χ=60
  (36 s against 39 s per step).
- From χ=40 to 60 the χ×χ BP grows by 3.6 where χ⁵ would give 7.6: at these sizes the card is
  better used.

### 8d. 11×11: rounds to convergence (11 Dec), appendix of the paper

Paolo asked for the cost survey as an appendix: one figure (time of the gates and of the two
BPs at every step, one panel per χ; `scripts/plot_11x11_time_by_step.py`) and one table with
the rounds (`scripts/summarize_11x11_bp_cost.py`). The earlier logs did not record the rounds of
the first pass of a step, so the ten runs were repeated with `NV_DIAG=1`
(`11x11_k1_chi{20..60}_c5_5_{chi,full_s3}_rounds.log`). Medians over steps 21–40:

| χ | gates s/step | χ BP s/step | χ BP rounds (most) | χ×χ BP s/step, 3 streams | χ×χ BP rounds (most) |
|---|---|---|---|---|---|
| 20 | 5.8 | 1.4 | 17 (19) | 3.1 | 12 (29, step 40) |
| 30 | 9.3 | 2.1 | 18 (22) | 14.2 | 15 (288, step 37) |
| 40 | 16.1 | 5.4 | 19 (25) | 50.2 | 16 (22, step 40) |
| 50 | 25.1 | 16.7 | 20 (24) | 95.3 | 17 (19) |
| 60 | 39.2 | 36.4 | 20 (33) | 179.3 | 18 (20) |

- Rounds of a step = first pass (up to 20) + further rounds (limit 200) + the pass before the
  read-out (up to 100), all to 1e-5. So the effective limit is 320, not 200.
- The two BPs need about the same number of rounds, nearly independent of χ; the χ BP slightly
  more. The only slow stretch on 11×11 is χ=30, steps 36–40 (46, 288, 147, 55, 40 rounds);
  χ=20 rises at the end (19, 29 at steps 39, 40). The runs stop at 40.
- Figure 9 of the paper (the two BPs on 11×11) now shows χ=20 to 60.

### 8e. 21×21 on three cards at other bond dimensions (11 Dec; for curiosity, not in the paper)

`logs/repro_fixed/normbp/curiosity_1211.status`. Source (10,10), 60 steps, χ×χ BP on three
streams, `NV_DIAG=1`.

- χ=10 (`21x21_k3_chi10_c10_10_{chi_rounds,full_s3}.log`): the χ BP jumps at step 37 (mean
  0.019 → 0.60); the χ×χ BP does not jump (largest change 0.0025 per step; mean 0.021, 0.022,
  0.022, 0.018, 0.017, 0.017 at steps 10…60).
- χ=50 and χ=60: running when this was written (χ=50 first; χ=60 falls back to two streams,
  then one, if three do not fit in memory). Results to be added.
- Load across the cards: with the source at the centre the large bonds are in the middle strip
  for the first tens of steps (step 13 at χ=50: mean bond dimension 19 of 50), so the middle
  card works at 100% and the outer two wait at the exchange. That is why the χ×χ BP gained
  1.03× and 1.4× from the second and third card at χ=20 (§5): a round is paced by the strip
  that holds the wave.

### 9. State when this was pushed (10 Dec, end of the performance tests)

- Paper `papers/review/review.tex`, 24 pages: Section 5 is "The Pauli weight: the χ BP and the
  χ×χ BP" (the jump of the χ BP; the cause, with the exact strips; the χ×χ BP with the
  convergence table, the step-by-step time figure, the χ BP as an optimization with the switch;
  the 11×11 lattice, where the two separate without a jump). The lattice and gate tests (chain,
  ladders, rungs, hexagonal, angles) are out of the paper and stay in
  `NOTES_20261208_plaquette_echo.md`. The paper reports one-stream times for the χ×χ BP.
- Options of the programs, all off by default: `NV_FULL=1` (χ×χ BP from step 1),
  `NV_FULL_FROM=N` (χ BP to step N−1, χ×χ BP from N), `NV_FULL_TO=M` (test only), `NV_STREAMS=S`
  (χ×χ BP on S streams; 3 is the measured best at χ=20), `NV_RESET=1` (old reset of a message
  when its bond changes dimension), `NV_LNZ` line (Bethe ln Z, one strip only).
- Still running at the time of the push: 21×21 on three cards with the χ×χ BP on three streams,
  χ=30 then χ=40, 60 steps (`21x21_k3_chi{30,40}_c10_10_full_s3.log`,
  `streams_1210.status`). Results to be added here.
- Left for later: the 1, 2, 3 card experiment at the largest χ of each layout (BP latency);
  a run that switches by itself at the first non-smooth step; why 3 and 6 streams beat 4;
  the per-bond map of the off-diagonal share; CF's 3.2 (plaquette correction) and heavy-hex.

### 10. 12 Dec: the jump of the χ BP is triggered by restarting messages (found through CF's trigger test)

CF's note `NOTES_20261211_cf_reply.md` §4 proposes a trigger for an automatic switch: after the
χ BP converges, one matrix update from its diagonal messages, r = |off-diagonal|/|message|. To
compute it the offline tool got the χ BP itself (`scripts/nvt_matrix_bp.py --chi-bp`, double
precision, messages kept from step to step). It reproduces the program's χ BP at early steps
(0.0512 = 0.0512 at step 12 on the ladder) **and does not jump at step 50**.

The program's χ BP has always restarted a message from the identity when its bond changes
dimension (the same reset that made the first χ×χ version jump at step 48, §3). New test option
`NV_KEEP=1`: the χ BP keeps the common block of the message, as the χ×χ BP does.

**Strips with exact references, 80 steps, single precision, the program** (`strip_*_chi_keep.log`):

| strip | χ | χ BP with reset: jump | χ BP, messages kept | mean abs(kept χ BP − exact) | same for the χ×χ BP |
|---|---|---|---|---|---|
| 2×41 | 10 | 50 | no jump, largest change 0.0058 | 0.0010 | 0.0007 |
| 2×41 | 20 | 27 | no jump, 0.0062 | exact for 6 steps only | |
| 3×41 | 8 | 34 | no jump, 0.0055 | 0.0018 | 0.0021 |
| 3×41 | 10 | 34 | no jump, 0.0055 | 0.0063 | 0.0062 |
| 5×41 | 4 | 53 | no jump, 0.0035 | 0.0005 | 0.0007 |

**21×21, χ=20, one card, 60 steps** (`21x21_k1_chi20_c{10_10,5_5}_chi_keep.log`): no jump for
either source (largest change 0.0032; with the reset: steps 25 and 27). But the kept χ BP is not
the χ×χ BP: equal to 0.004 at a site for 10 steps, then the mean falls below (0.0233 against
0.0295 at step 30, 0.0200 / 0.0266 at 40, 0.0174 / 0.0234 at 60; largest site difference 0.095
at step 35).

**11×11, χ=20 and 30, 40 steps**: kept and reset χ BP are the same to 3e-6 (no reset mattered
there), so the 25–30% separation from the χ×χ BP of §6 is not an effect of the reset.

What this changes in the reading:
1. The exact value of the squared network is wrong from step 33 on the ladder: unchanged.
2. The χ BP has (at least) two solutions: one near the truth, followed by continuity, and the
   squared network's own (the filled map). The jump is the move from the first to the second,
   **and what triggers it is the restart of a few messages**, not the dynamics of the BP alone.
   Double precision did not matter because the double-precision run had the same restart.
3. With the messages kept there is no jump on any lattice we ran (strips, 21×21), and on the
   strips the χ BP is as close to the exact value as the χ×χ BP.
4. On the two-dimensional lattices the two BPs still separate quietly (25–30% in the mean by
   step 40 on 11×11 and on 21×21). No exact reference there. This, not the jump, is the reason
   to use the χ×χ BP, and it rests on the argument that the χ×χ BP is the BP of the true network,
   not on a measurement against an exact value.
5. The tests "going back to the χ BP fails again" (§7) were made with the reset and must be
   repeated with `NV_KEEP=1` before anything is concluded from them.

CF's trigger r on the ladder χ=10 (offline): 0.02 at step 8, 0.037 at 20, 0.049 at 33 (where the
squared network leaves the truth), 0.03 at 45–64, a bump to 0.18 at step 71. On 3×41 χ=10: 0.06
at step 20–25, 0.054 at 33. Not a sharp signal.

The 21×21 χ=60 curiosity run was stopped by hand at step 24 to free the cards for these tests
(χ=50 finished: no jump in 60 steps with the χ×χ BP, slow steps 46–53, 15740 s; χ BP: jump at 29).

### 11. Night of 12 Dec: the tests of CF's second note, and the paper corrected

`logs/repro_fixed/normbp/night_1212.sh`, `night_1212.status`, `keep_1212.status`.

1. **Going back to the χ BP with kept messages** (`NV_KEEP=1 NV_FULL_FROM/TO`), 3×41 χ=10: χ×χ at
   step 34 only, and χ×χ for steps 20–30: no jump in either, mean distance from exact 0.0063 and
   0.0067. The earlier "going back fails again" (§7) was the restart. The one-way rule stays as
   Paolo's convention; the evidence I gave for it is withdrawn.
2. **χ BP with kept messages at larger χ, 21×21, one card, 60 steps**: no jump at χ=30 and 40
   (largest change 0.0038, 0.0044). Mean kept χ BP / χ×χ BP at steps 40 and 60: χ=20 0.020/0.027,
   0.017/0.023; χ=30 0.028/0.038, 0.022/0.030; χ=40 0.045/0.064, 0.037/0.051. 11×11 at χ=40, 50,
   60: kept = restarted χ BP to 5e-5.
3. **CF's r on 21×21 χ=20** (`trigger_21x21_chi20.txt`, offline χ BP with kept messages): largest
   over the bonds 0.020, 0.051, 0.091, 0.128, 0.145, 0.172 at steps 5, 10, 15, 20, 25, 30, then
   0.17–0.19 to step 56; 95th percentile 0.0025 → 0.08. Strips: 0.02–0.06. It rises as the two
   BPs separate.
4. **11×11 at small χ, both BPs (χ BP kept), 40 steps, tensors saved** (`dump11x11_chi{6,8,10}`):
   no jump; means χ BP / χ×χ BP at step 20: 0.041/0.050 (χ=6), 0.052/0.062 (8), 0.072/0.081 (10);
   largest site difference 0.045–0.057. A boundary contraction at χ=6–8 could tell them apart
   (CF §4.2). Not built.
5. **Wider strips.** 6×41 χ=4 and 7×41 χ=3, 60 steps: the two BPs agree (site difference 0.030
   and 0.007), no jump. Exact contraction: 6×41 χ=4 does not fit (out of memory twice, 8 GiB
   blocks); 7×41 χ=3 done: both BPs within 0.0002–0.0003 of the exact mean for 50 steps. Then
   **the exact value itself moves**: mean 0.0098, 0.0114, 0.0106, 0.0385, 0.211, 0.174, 0.211,
   0.268, 0.264 at steps 52–60, exact total weight 1.5 → 9 → 13098, while both BPs stay at 0.0095
   with ln Z 0.11. Left-to-right and right-to-left contractions agree to six digits. Reading,
   not tested: at χ=3 the stored state itself degrades at that step and a BP of either kind does
   not see it; the same kind of event as the 3×41 χ=10 bump, much larger. So "the true value
   never jumps" holds for the strips of the paper (2, 3, 5 rows at χ=4–20) and not at χ=3 on 7
   rows.
6. Idea not tested (Paolo: not to be pursued now): bring every bond to the basis where its χ×χ
   message is diagonal (Tindall & Fishman); then the χ BP would equal the χ×χ BP; costs a χ×χ BP
   plus one small factorization per bond per step; possible gain only in the truncation.

**Paper, 12 Dec (26 pages, local):** abstract, Section 5 and the limits rewritten around two
causes of the jump (the squared network; the restart of messages) and the quiet separation of
the two BPs; `tab:conv` has the χ BP twice (restart, kept); `fig:exact` shows the kept χ BP as
a dashed line; the section ends with four statements agreed with Paolo.

### 12. The quiet separation follows the off-diagonal part (12 Dec, Paolo's remark)

Paolo: if the χ×χ messages have off-diagonal entries the steady point must differ, and the
difference between the maps should describe how much the off-diagonal part accounts for.
Checked on 21×21, χ=20, source (10,10), steps 1–56, from files already there: r = off-diagonal
part of one full update from the χ BP's diagonal messages (`trigger_21x21_chi20.txt`), against the
difference between the χ×χ map (`21x21_k1_chi20_c10_10_full.log`) and the χ BP map with kept
messages (`..._chi_keep.log`).

| step | r, largest bond | r, 95th percentile | (χ×χ − χ)/χ×χ in the mean | largest site difference | Σ_v abs(difference) |
|---|---|---|---|---|---|
| 5 | 0.020 | 0.003 | −0.2% | 0.001 | 0.02 |
| 10 | 0.051 | 0.014 | −1.1% | 0.004 | 0.14 |
| 15 | 0.091 | 0.033 | −1.7% | 0.012 | 0.38 |
| 20 | 0.128 | 0.062 | +5.3% | 0.042 | 1.09 |
| 25 | 0.145 | 0.064 | +13% | 0.065 | 1.93 |
| 30 | 0.172 | 0.071 | +21% | 0.089 | 2.78 |
| 40 | 0.172 | 0.075 | +25% | 0.091 | 2.95 |
| 56 | 0.189 | 0.081 | +20% | 0.059 | 2.05 |

- Correlation over the 56 steps between Σ_v abs(difference) and r: 0.93 (largest bond), 0.91 (95th
  percentile). Both rise between steps 10 and 30 and level off together.
- For the first 15 steps the χ BP's mean is slightly above the χ×χ BP's (by 1–2%); from step 18
  it is below, by up to 25%.
- Off-diagonal share of the converged χ×χ messages, largest message
  (`offdiag_21x21_chi20.txt`): 0.0004 (step 5), 0.003 (10), 0.013 (20), 0.006 (40), then 0.11 at
  step 45, in the slow steps. The lattice-wide share stays at 1e-4: it is diluted by the bonds
  the wave has not reached, which is why the earlier number looked smaller than on the strips.
- One lattice, one bond dimension; a correlation in time, not yet site by site.

### 13. 13 Dec: CF's corrections applied to the paper (Paolo: yes to all)

CF's note `NOTES_20261213_cf_reply.md` §1. Applied to `papers/review/review.tex` (27 pages):
- abstract: "on strips of two to five rows … the exact weight of the stored state has no jump";
- 5.2: "true" defined as exact for the stored (truncated) tensors; the seven-row strip at χ=3
  added in four sentences (exact mean 0.010 → above 0.2 from step 55, exact total weight 1e4,
  both BPs unmoved: the stored state breaks down and no estimate on its tensors sees it);
  "lets go" replaced; the restart described with counts;
- 5.3: the basis sentence in CF's wording (the equations do not depend on the bond basis; the
  solution reached depends on the starting messages); the ln Z check worded as continuity, with
  the statement that it detects a wrong BP solution and not a damaged state;
- `tab:conv` caption: the true round limit, 320 (20 + 200 + 100);
- closing reflection: "diagonal in the basis in which the program stores the bonds".

Bonds that changed dimension at the χ BP's jump step (from the saved tensors): ladder χ=10,
step 50: 7 of 121 (4 at step 49, 1 at 48); 3×41 χ=10, step 34: 17 of 202; 21×21 χ=20, step 25:
42 of 840 (118 at step 23 and 75 at step 24, without a jump). So the restart happens at most
steps and moves the BP only at some: the paper says "once the second solution is there to
receive it", which is a reading.

Next tests: CF is writing a proposal (11×11 at χ=2 exact; the gate of the 7×41 breakdown; the
bond of the slow steps). Not started.

### 14. 13 Dec: the seven-row breakdown has no single gate (CF's test §2.2 of `NOTES_20261213_cf_reply.md`)

New in `include/strips.hpp` / `gate.hpp`: `NV_DUMP_CLASSES=1` (tensors after every colour class,
`tensors_<t>_c<k>.txt`), "L" lines in the dump (diagonal of the stored bond message), and
`NV_GATE_LOG=1` (one `GATE` line per gate with the weight its truncation discards). Script:
`scripts/exact_strip_norm_by_class.py` (exact Σc_P² and exact C(t) after every class). Run:
`strip_7x41_chi3_classes.log` (identical to the earlier run, difference 0.0), dumps of steps
50–60; table in `exact_7x41_chi3_norm_by_class.txt`.

| step | after colour 0 | colour 1 | colour 2 | colour 3 (= after the kick) | exact C(t) after the kick | program C(t) |
|---|---|---|---|---|---|---|
| 52 | 1.50 | 1.48 | 1.50 | 1.50 | +0.466 | +0.418 |
| 54 | 1.55 | 1.56 | 1.50 | 1.51 | +0.458 | +0.409 |
| 55 | 1.93 | 1.69 | 1.56 | 1.77 | −0.453 | −0.404 |
| 56 | 2.74 | 5.80 | 1.69 | 9.11 | +0.446 | +0.397 |
| 57 | 5.41 | **407** | 1.74 | 4.86 | −0.440 | −0.392 |
| 58 | 45.7 | **1771** | 2.66 | 8.72 | +0.435 | +0.387 |

(exact Σc_P² of the stored tensors after each class.)

- **There is no gate to name.** The exact norm goes up by factors of 100–1000 after one class
  and comes back down after the next (407 → 1.74, 1771 → 2.66), step after step. The largest
  weight any gate discards in these classes is 0.7–1.1e-2, always on the four bonds of the
  source (bonds 140, 139, 382, 423) or next to it (bond 99); nothing unusual.
- **The contraction is right:** rows contracted in the opposite order, on the CPU
  (`..._reversed_cpu.txt`), give the same numbers to six digits (406.936, 1771.27).
- **The exact C(t) is smooth** through all of it (0.466 → 0.435 in magnitude, alternating
  sign). So the component along the source is untouched; what flickers is the rest of Σc_P².
  As CF said, a smooth C(t) does not tell us the state is fine.
- **The representation is ill-conditioned:** bond vectors have entries down to 1.0e-3 (the
  cutoff), a ratio of about 1000 between the largest and smallest entry of a bond, and site
  tensors have entries of 40–270. Reading (not proven): directions kept at the cutoff carry
  large tensor entries; a BP weights them by the bond vector and they stay negligible, the exact
  contraction joins them around loops and they do not. Then Σc_P² of the stored tensors is
  hypersensitive to changes of 1% in a few bonds, in both directions.
- **By the way:** the program's C(t), which is a BP, is 10% below the exact C(t) on this strip
  (0.418 against 0.466 at step 52). First exact check of C(t) we have; χ=3 only.
- So steps 55–60 on 7×41 at χ=3 are not a breakdown at one gate. They are a state whose exact
  norm has become unstable. The paper's four sentences on it remain true as worded ("the stored
  state itself breaks down, and no estimate made on its tensors sees it"); "breaks down" could
  be sharpened to "its exact norm becomes unstable".

### 15. 14 Dec: the slow steps on 21×21 are a real change of the χ×χ solution on the source bond (CF's tests §3)

Run with the bond vectors saved: `21x21_k1_chi20_c10_10_dump_lam.log`, `dump21_chi20_lam`
(steps 30–56). Script: `scripts/slow_steps_bond.py` (warm χ×χ chain from step 30, tolerance
1e-8). Output: `slow_steps_bond_21x21_chi20.txt`.

1. **Same bond throughout.** From step 43 to 56 the message with the largest off-diagonal share
   is on bond 210, between the source (10,10) and (10,11), bond dimension 20. Share 0.025, 0.071,
   0.113, 0.150, 0.182, 0.210 … 0.288 (step 54), 0.260 (56). At steps 40–42 the largest share
   (0.006) is on bond 208, two sites to the left of the source.
2. **Not a degenerate pair at the top.** The stored bond vector of bond 210 is 0.74, 0.52, 0.22, …
   and hardly changes from step 43 to 56 (0.741 → 0.761, 0.517 → 0.516). The closest pairs of
   entries are in the tail (0.03–0.1, ratios 1.004–1.03), as on any bond with 20 entries.
3. **Not a matter of basis.** The eigenvalues of M_ab·M_ba do not depend on the basis of the
   bond. Normalized to sum 1, the largest goes 0.612, 0.656, 0.692, 0.722, 0.748, 0.771 … 0.878
   from step 43 to 56, the second 0.249 → 0.065. Against the stored bond vector squared
   (normalized the same way) the largest difference is 0.06 at steps 40–43 and grows to 0.30 at
   step 56. So before the slow steps the χ×χ environment of that bond agrees with the stored
   bond vector, and after them it does not: the environment concentrates on its first direction
   while the stored vector stays where it was. CF's harmless reading (the basis rotating) is
   ruled out.
4. **No near-diagonal solution left.** At steps 44, 48 and 52 the converged messages with their
   off-diagonal parts set to zero, iterated again, return to the same solution (largest site
   difference 1e-10, 2e-9, 4e-10; 274, 83, 44 rounds). So the run is not on one of two coexisting
   solutions: from a diagonal start the BP goes to the same place.
- Rounds at 1e-8 on this chain: 79, 104, 141, 232, 533, 603, 275, 148, 113, 79, 70 at steps
  38–48; n̄ 0.0269 → 0.0248 and ln Z 0.243 → 0.250 over the same steps, smooth.
- Reading, consistent with CF's "continuous change of branch": at steps 42–43 the solution in
  which the source bond's environment matches its bond vector stops being the attractor, and the
  BP moves continuously to one where it does not. One lattice, one bond dimension.

### 16. 14 Dec: the symmetry check built into the 21×21 test case (Paolo's remark, for the paper)

The 21×21 case has an odd side and the source at the centre, so the map should have the
four-fold symmetry of the square about the source. Measured on the χ=20 runs (largest difference
between a map and its image): left-right, up-down, rotation by 90°, transpose are all 0.007–0.023
for the χ×χ BP and for the χ BP with kept messages at steps 10–40 (not zero: the colour classes
are applied in a fixed order). With the restart, at the jump (step 25): left-right 0.10, up-down
0.91, rotation 0.91; at step 40: 0.5–0.7. Added to the paper, Section 5.1, as a second internal
check: a map that breaks a symmetry the dynamics keeps is not physical.

### 17. 14 Dec: Paolo's editorial pass on Section 5 of the paper

Sentence by sentence, with Paolo reading the PDF. What changed, so nobody reverts it:
- **Name:** "squared network" → "diagonal approximation" everywhere (text, 5.2 title, abstract,
  legends of Figures 6 and 7); defined in 2.2 as the terms with the same bond index in the two
  copies, which is what squaring the tensors entry by entry computes.
- **Responsibility:** "we restarted", "a choice we made", "as we first ran it"; never "the
  programs restarted". The restart is described as a cold start of the bond where we should have
  extended the messages of the step before to the new dimension.
- **Why the test case is four-fold symmetric (5.1):** in earlier work C(t) collapsed on 2D
  lattices at certain bond dimensions, a failure of its BP; the symmetric case (source at the
  centre of an odd lattice) did not have it, and was kept to take one convergence problem out of
  the way (notes of 26 Nov: "C4-protected, no traps"). It also gives a check: the smooth maps
  are symmetric to 0.02, the jump breaks it (0.9).
- **Numbers removed** where they carry no meaning (0.5065 against 0.5039, the lists of times in
  seconds, the per-strip errors, 2e-7 …); the figure and the table carry them. Kept: steps 33
  and 50, "about a quarter", "about four times and ten times the gates", "about 40%".
- **Fluff and "A and not B"** sentences removed or turned into plain statements.
- **Order of statements:** what is known first (both BPs close to the exact value on the
  strips), what is open after (which is closer on 21×21).
- **End of the section:** 5.4 opens with what Figure 9 shows; Paolo's reading: for each χ and
  each BP the Pauli weight has its own distribution and amplitude, with no difference for the
  first 5–10 steps; the χ dependence is the one of C_χ(t) (Section 4), another view of the same
  feature. The four statements and the reflection are merged into one summary paragraph.
- Figure 6 is kept on the page of the paragraph that reads it.
The paper is at 26 pages; commits 71a6a80 … b85f42d (local when this was written).

### 18. 14 Dec: CF's boundary contraction on 11×11 at χ=6 (my saved tensors)

`scripts/boundary_mps_nvt.py` (CF), rows, boundary dimension D = 32, 64, 128;
`bmps_11x11_chi6_rows.txt`, maps in `bmps_11x11_chi6_maps.txt`. Reference from the dump of the χ
BP run with kept messages (`dump11x11_chi6`); A = χ BP kept, B = χ×χ BP; mean abs difference from
the reference / largest at a site.

| step | D=128 converged? (change from D=64: mean / site) | reference mean | χ BP kept | χ×χ BP |
|---|---|---|---|---|
| 10 | yes (0.00013 / 0.0019) | 0.0539 | 0.0039 / 0.045 | 0.0041 / 0.046 |
| 20 | yes (0.00016 / 0.0015) | 0.0421 | **0.0022** / 0.045 | 0.0074 / 0.038 |
| 30 | no (0.0094 / 0.21; ln Z of the rows 0.19 … 0.57) | 0.035 | 0.0017 / 0.036 | 0.0034 / 0.031 |

- At step 20, where the reference is converged and the two BPs differ most clearly (means 0.041
  and 0.050), **the χ BP with kept messages is 3.4 times closer in the mean** to the exact value
  of the stored state. Same direction as CF's χ=4 result, at a bond dimension where the gap
  between the BPs is about 20%. At the worst site the χ×χ BP is slightly closer (0.038 against
  0.045).
- Step 30 is not converged at D=128, so nothing is concluded there; step 10 is a tie.
- χ=8 and the column-direction check at χ=6: running (`bmps_1214.status`).
- Same caveat as CF's: the stored state is truncated with the χ BP's environment, which may
  favour the χ BP; "closer to the stored state" is all this can say.

### 19. 14 Dec: n̄ is ordered in χ, C(t) is not (Paolo's observation on Figure 9)

11×11, one card, source at the centre, same runs (`11x11_k1_chi{20..60}_c5_5_*.log`):

| step | abs C(t) for χ = 20, 30, 40, 50, 60 | order of abs C, largest first | n̄, χ×χ BP, χ = 20 … 60 |
|---|---|---|---|
| 10 | 0.272 0.247 0.237 0.228 0.227 | 20, 30, 40, 50, 60 | 0.097 0.107 0.114 0.120 0.123 |
| 20 | 0.289 0.179 0.130 0.153 0.171 | 20, 30, 60, 50, 40 | 0.130 0.188 0.224 0.242 0.254 |
| 30 | 0.261 0.162 0.078 0.099 0.119 | 20, 30, 60, 50, 40 | 0.107 0.169 0.244 0.247 0.249 |
| 40 | 0.219 0.138 0.051 0.058 0.077 | 20, 30, 60, 50, 40 | 0.097 0.134 0.218 0.232 0.239 |

- The mean of the map is ordered in χ at every step, for both BPs: a larger bond dimension gives
  a larger n̄, and the gaps close (40, 50, 60 are within 0.02 of each other from step 30).
- abs C(t) is ordered for the first 10 steps only. From step 15 the order is 20, 30, 60, 50, 40:
  χ=40 is the lowest and 50 and 60 come back up. It is the same order as on 21×21 at step 30
  (paper, Table 3 and Figure 4).
- Reading, not shown: n̄ adds weights that are all positive, so keeping more of the operator can
  only add; C(t) is one signed coefficient, where what a larger χ keeps can add or cancel.

### 20. 14 Dec: boundary contraction on 11×11 at χ=8, and the column check at χ=6

`bmps_11x11_chi8_rows.txt`, `bmps_11x11_chi6_cols_s20.txt` (`scripts/boundary_mps_nvt.py`, CF).
A = χ BP with kept messages, B = χ×χ BP; mean abs difference from the reference / largest site.

**χ=6, step 20, by columns (`--transpose`), D=128:** reference mean 0.04215 (rows: 0.04212),
ln Σc_P² +0.5892 (rows: +0.5874), A 0.00217 / 0.045, B 0.00733 / 0.038 (rows: 0.00216 / 0.045
and 0.00736 / 0.038), change from D=64 to 128: 2e-5 / 2e-4. The two directions agree, so the χ=6
reference of §18 stands.

**χ=8, rows, D = 32, 64, 128:**

| step | converged at D=128? (change from D=64: mean / site; ln Z over the rows) | reference mean | χ BP kept | χ×χ BP |
|---|---|---|---|---|
| 10 | no (0.037 / 0.60; −4.7 … +0.03) | — | — | — |
| 20 | yes (0.00034 / 0.0020; +0.454 … +0.479) | 0.0497 | **0.0034 / 0.014** | 0.0121 / 0.047 |
| 30 | no (0.10 / 0.74; −8.9 … +0.13) | — | — | — |

- At step 20, the one converged point, the χ BP with kept messages is 3.6 times closer in the
  mean and 3.5 times closer at the worst site than the χ×χ BP.
- Steps 10 and 30 need a larger boundary dimension than 128 at χ=8 (a D=128 step took 2.6 hours
  on the CPU); not concluded.
- **Summary over χ = 4 (CF), 6 and 8 on 11×11:** wherever the boundary reference is converged
  and the two BPs differ visibly, the χ BP with kept messages is the closer one to the exact
  value of the stored state, by a factor of 1.3–3 at χ=4 and 3.4–3.6 at χ=6 and 8 (step 20).
  Caveat unchanged: the stored state is truncated with the χ BP's environment.

## What it changes

- Review paper §5: the facts of 5.1–5.3 stand (the jump, what it does not depend on,
  the gate), except "only loops of four bonds" (see the hexagonal run with the strong gate
  above). The reading of 5.4 does not: the cause is the squared
  network ceasing to represent Σ c_P² on a lattice with loops, masked for a while by the
  warm start, not a returning wave that defeats the BP. "Plaquette echoes" as a picture of
  weight returning around a loop is not supported by this test; what the plaquettes do is
  make the gauge non-canonical so that the cross terms matter.
- Question 6 of the plaquette note ("why does C(t) not jump?") is answered: C(t) is
  computed on the single-layer network, which is the true one; only n(v,t) uses a
  surrogate.
- The damping and cold-start results fit: cold start goes straight to the solution of the
  squared network; damping keeps the old solution longer.
- §2.2 of the paper must say that the tensors enter squared as an approximation that is
  exact on a tree in the canonical gauge.
- A repair now has a target: a BP on the double layer (χ² messages), or keeping the gauge
  canonical; and on the ladder the exact double layer is itself a usable estimator.

## Not done

- Why the squared network's weight explodes when it does (which loops, which terms).
- A criterion that selects the good solution of the matrix BP without the warm start (the
  Bethe ln Z is the candidate: restart from several initial messages and keep the solution
  with ln Z near 0).
- Bethe ln Z for several strips (stub bonds are counted today).
- The loop-series correction for the plaquettes (CF's 3.2), which is what the 3×41 χ=10 bump
  asks for.
- Heavy-hex. Damped runs. The matrix BP at χ above 20 on one card.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
