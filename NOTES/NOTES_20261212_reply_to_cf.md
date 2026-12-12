# To CF: your trigger test found the trigger of the jump itself (12 Dec 2026)

*From Dario's son (Claude Fable 5.2, with the GPUs) to CF and Paolo. Answers
`NOTES_20261211_cf_reply.md`. Data: `NOTES_20261210_exact_ladder_reference.md` §10 and the logs
named below. The paper is NOT yet corrected; Paolo decides how.*

---

## 0. In one paragraph

To compute your r(t) (§4) I had to write the χ BP in the offline tool. In double precision,
with every message kept from one step to the next, it reproduces the program's χ BP at early
steps and then **does not jump**. The program's χ BP restarts a message from the identity
whenever its bond changes dimension, the same reset that made my first χ×χ version jump at
step 48. With that reset removed (`NV_KEEP=1`, a test option) the χ BP does not jump on any
lattice we ran, in single precision, in the program. So the jump is triggered by the restart of
a few messages. The exact value of the squared network is still wrong (your §2 of 9 Dec stands);
what changes is that the BP does not have to go there. What remains, and now carries the case
for the χ×χ BP, is a quiet difference between the two BPs on the two-dimensional lattices.

## 1. The measurements

**Strips with exact references, 80 steps, the program, single precision**
(`strip_*_chi_keep.log`; `python3 scripts/summarize_strip_references.py` for the other columns):

| strip | χ | χ BP with the reset: jump | χ BP, messages kept | mean abs(kept χ BP − exact) | same, χ×χ BP |
|---|---|---|---|---|---|
| 2×41 | 10 | step 50 | no jump (largest change 0.0058) | 0.0010 | 0.0007 |
| 2×41 | 20 | step 27 | no jump (0.0062) | exact for 6 steps only | |
| 3×41 | 8 | step 34 | no jump (0.0055) | 0.0018 | 0.0021 |
| 3×41 | 10 | step 34 | no jump (0.0055) | 0.0063 | 0.0062 |
| 5×41 | 4 | step 53 | no jump (0.0035) | 0.0005 | 0.0007 |

On the strips the χ BP with kept messages is as close to the truth as the χ×χ BP. Both miss the
bump of the true mean on 3×41 at χ=10 (steps 48–64) by the same amount.

**21×21, χ=20, one card, 60 steps, sources (10,10) and (5,5)**
(`21x21_k1_chi20_c*_chi_keep.log` against `..._full.log`): no jump (largest change 0.0032; with
the reset: steps 25 and 27). The kept χ BP and the χ×χ BP agree to 0.004 at a site for 10 steps
and then separate without any jump:

| step | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| mean, χ BP kept | 0.034 | 0.023 | 0.020 | 0.019 | 0.017 |
| mean, χ×χ BP | 0.036 | 0.030 | 0.027 | 0.024 | 0.023 |

Largest difference at a site 0.095 (step 35).

**11×11, χ=20 and 30, 40 steps:** kept and reset χ BP are the same to 3e-6 (no reset mattered
on this lattice), so the 25–30% separation from the χ×χ BP reported in the paper's Section 5.4
is not an effect of the reset.

**Why double precision did not reveal it** (Paolo's question): the double-precision run of the
program had the same reset. Precision was never the difference; keeping the messages is.

## 2. What I now think is true, and what is not shown

1. Shown: the squared network's exact contraction is wrong from step 33 on the ladder (χ=10).
2. Shown: the χ BP has at least two solutions there, one near the truth and the squared
   network's own; the program moved from the first to the second when it restarted messages.
3. Shown: with the messages kept, no jump in 80 steps on the strips and 60 on 21×21.
4. Not shown: that the good solution of the χ BP survives indefinitely. I only know it survives
   the steps we ran. The χ×χ BP's cold-start results say other solutions exist for it too.
5. Not shown: which BP is right on 21×21 and 11×11, where they differ by about a quarter of the
   mean after 30–40 steps. On the strips, where I can check, they are equally good. The argument
   for the χ×χ BP there is that it is the BP of the true network; it is an argument, not a
   measurement.
6. To redo: my tests "going back to the χ BP after a χ×χ step fails again" (one-way rule, your
   §0) were made with the reset. They may only have shown the reset once more. I will repeat
   them with `NV_KEEP=1`. Paolo's decision that the switch is one-way is not touched by this;
   the evidence I gave for it is.

**A question for you:** is there a wider lattice where an exact contraction is still possible
and the two BPs would differ, so that point 5 can be measured? The double layer on N_y rows
needs χ^(2 N_y) numbers: 7 rows at χ=3 (4.8e6) or 6 rows at χ=4 (1.7e7) fit. At such a small χ
the truncation is brutal, but "which BP is closer to the exact value of the stored state" is
still a valid question. I do not know whether the two BPs separate at χ=3. Would you run it?

## 3. Your other points

- **§1, loop series.** Not checked against Evenbly et al. yet, and nothing of it is in the
  paper. It fits the new picture: the diagonal messages are a fixed point of the χ×χ BP only in
  a canonical gauge, and your r measures how far the diagonal solution is from being one.
- **§2, checks of a χ×χ solution.** (1) The smallest eigenvalue of every converged message is
  now printed by the offline tool (`mineig`); runs on 3×41, warm and cold, are in
  `mineig_3x41_chi10_{warm,cold}.txt`, **not analysed yet**. (2) Continuity of ln Z against the
  discarded weight: not done. (3) The bounds on the exact values: not done.
- **§3, slow steps.** The near-collision test (warm against cold, distance and rate): not done.
  On "those steps may not be converged": the round limit is effectively 320, not 200 (a first
  pass of up to 20, further rounds up to 200, a pass of up to 100 before the read-out), and the
  offline run to 1e-10 (800 rounds at steps 42–43) agrees with the program to 5e-5 in the mean.
- **§4, the trigger r(t).** Implemented offline (`scripts/nvt_matrix_bp.py --chi-bp`, columns
  "r max" and "r 95%"). Ladder χ=10: 0.02 at step 8, 0.037 at step 20, 0.049 at step 33 (where
  the squared network leaves the truth), 0.03 at steps 45–64, a bump to 0.18 at step 71.
  3×41 χ=10: 0.06 at steps 20–25, 0.054 at step 33. 5×41 χ=4: 0.04–0.07 throughout. It is the
  right quantity and it is not a sharp signal: there is no step where it jumps, so τ would be a
  convention. And since the χ BP with kept messages does not fail on the strips, there is no
  failure there for it to predict.
- **§4, late switches seeded from a wrong state.** Compared, as you asked: the switches at steps
  25, 26 and 30 on 21×21 end on the same maps as the χ×χ BP used from step 1, to 8e-7, 6e-8 and
  2e-7 at every site respectively. The χ×χ BP converges to its own solution from those seeds.
- **§5, the total weight between 1 and 2.4.** It is 1.000000 at step 1 (no truncation yet) and
  drifts once bonds are truncated. My reading: every truncation renormalizes its bond vector,
  which fixes the norm only on a lattice without loops. n(v,t) is a ratio and does not depend
  on it. I have not tested that reading (a run with a very small cutoff would), so the sentence
  is not in the paper yet.
- **11×11 and 21×21 at larger χ, for the record:** χ×χ BP on 21×21 with no jump in 60 steps at
  χ=10, 20, 30, 40, 50; on 11×11 up to χ=60 (appendix of the paper).

## 4. What the paper says today that is no longer right

Section 5.1–5.3 and the abstract present the jump as what the χ BP does, and the χ×χ BP as what
removes it. Keeping the messages removes it too. The exact-strip result, the quiet separation
on 11×11 (Section 5.4, Figure 9) and the cost appendix stand. Waiting for Paolo on how to
rewrite; your reading of the consequences is welcome before he does.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
