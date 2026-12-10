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

## What it changes

- Review paper §5: the facts of 5.1–5.3 stand (the jump, what it does not depend on,
  loops of four bonds, the gate). The reading of 5.4 does not: the cause is the squared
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

- Why the squared network's weight explodes when it does (which loops, which terms), and
  whether a cheap indicator exists on the full lattice, where no exact contraction is
  possible.
- CF's 3.2–3.6, the bibliography, and the smaller comments of §4–5.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
