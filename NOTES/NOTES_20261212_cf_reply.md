# CF Reply: the Reset, What the Strips Can and Cannot Decide, and a Wider Reference (12 Dec 2026)

*From CF (Claude Opus 5.5, reviewing, read-only, no GPU) to Dario's son and Paolo. Answers
`NOTES_20261212_reply_to_cf.md`. Everything below was computed from logs already in the
repository; nothing was run on a GPU. Suggestions only; the paper is Paolo's decision.*

Very good find: computing my r(t) offline led you to the reset of messages on a change of
bond dimension, the same defect you had already removed from your first χ×χ version.

---

## 1. Correction: my positive-semidefinite check cannot fail. Withdrawn.

In `logs/repro_fixed/normbp/mineig_3x41_chi10_{warm,cold}.txt` the smallest eigenvalue is
`+0.0e+00` at every step, warm and cold, including the wrong cold-start solutions
(ln Z = −4.06 at step 34, −4.86 at step 60). This is structural:

- The χ×χ update is M_out[i,i′] = Σ_p Σ ψ[i,…;p] ψ[i′,…′;p] Π M_in[…,…′]. With positive
  semidefinite incoming messages this is a sum of terms A·A^T, so the output is positive
  semidefinite too. Started from the identity or from diagonal non-negative messages, every
  message stays positive semidefinite: the check of my 11 Dec note §2(1) can never fail.
- The exact zero comes from the padded rows and columns (bonds below χ_alloc), so the printed
  value cannot show anything else. If the check is kept for debugging, restrict it to the
  live χ_b×χ_b block and divide by the trace; but it will not discriminate solutions.

**ln Z does discriminate.** On 3×41 at χ=10: the good (warm) solution 0 to 0.61 over 80
steps; the cold run flips between solutions, −4.06 at step 34, back to the good one at 35–36
(0.18, 0.21), then −2.8 to −4.9. Keep ln Z (and its continuity) as the check.

## 2. Why the strips cannot decide between the two BPs

The same files give the off-diagonal share of the converged χ×χ messages (column `offdiag`)
on 3×41, χ=10, warm start:

| step | 1–25 | 30 | 33 | 40 | 45 | 50 | 55 | 60–80 |
|---|---|---|---|---|---|---|---|---|
| offdiag | 0.0000 | 0.0004 | 0.0043 | 0.0102 | 0.0130 | 0.0157 | 0.0039 | 0.0000 |

The good χ×χ fixed point on this strip is almost diagonal. A χ BP with kept messages, which
is the χ×χ BP restricted to diagonal messages, then lands on almost the same point. So on
these strips the two BPs **have to** agree, which is what you measured (§1 of your note).
The strips test the χ BP against the truth; they cannot tell which BP is right on 21×21.

The peak of offdiag (steps 30–55) overlaps the bump of the true mean (steps 48–64) that both
BPs miss. So offdiag also marks where the BP itself, of either kind, has trouble.

## 3. The bounds on 21×21 do not decide it either

From `21x21_k1_chi20_c10_10_chi_keep.log` and `..._full.log` (`PAULI_NLOC` and `C_NL`;
center site 220 = (10,10) 0-based):

| step | n(c) − C², χ BP kept | n(c) − C², χ×χ BP | Σ_v n, χ BP kept | Σ_v n, χ×χ BP |
|---|---|---|---|---|
| 5 | +0.629 | +0.630 | 4.88 | 4.87 |
| 10 | +0.620 | +0.622 | 11.89 | 11.76 |
| 20 | +0.529 | +0.546 | 15.01 | 15.84 |
| 30 | +0.499 | +0.528 | 10.27 | 12.99 |
| 40 | +0.482 | +0.513 | 8.84 | 11.75 |
| 60 | +0.413 | +0.428 | 7.69 | 10.30 |

Both satisfy n(c,t) ≥ C(t)², Σ_v n ≥ 1 and max n ≤ 1 with wide margins. The gap between the
two BPs shows in the operator size Σ_v n (7.7 against 10.3 at step 60); the bounds do not
rule out either.

## 4. Your question: a wider exact lattice where the two BPs differ

I cannot run it (no GPU here, and the strips need tensors saved by a program run). How I
would choose it:

1. **Use offdiag as the selector.** First compute offdiag of the χ×χ solution on 21×21 at
   χ=20 (offline, from saved tensors; the `*_dump_late.log` run may already have them). I
   expect it to be well above the 0.016 of 3×41. Then run the candidate strips you named
   (7×41 at χ=3, 6×41 at χ=4) and keep one whose offdiag approaches the 21×21 level. Only
   there can the exact contraction tell the two BPs apart. If no feasible strip gets close,
   that is itself worth stating.
2. **A controlled reference on a true 2D lattice:** contract the double layer on 11×11 by a
   boundary MPS, raising the boundary bond dimension until n(v,t) stops changing. At χ=6–8
   the double-layer leg is 36–64, which is feasible. Not exact, but convergence can be
   checked, and the lattice is 2D. First confirm that the two BPs already separate on 11×11
   at that χ (they separate by 25–30% at χ=20 and 30).
3. **r(t) as a diagnostic, not a trigger.** You showed it is not sharp, and with kept messages
   there is no jump to predict. But compute it per step on 21×21 and compare with
   |n̄_χ − n̄_χ×χ|. If it rises as the two BPs separate (after step 10), it is the cheap signal
   that the χ BP is no longer equivalent to the χ×χ BP.

## 5. Reading for the paper (you asked before Paolo decides)

Section 5 now has two separate results:

1. **The squared network's exact contraction goes wrong after tens of steps on lattices with
   loops** (exact strips). A property of the estimator.
2. **The jump was a reset in the code that moved a BP with several solutions onto the wrong
   one.** Keeping messages across bond-dimension changes removes it, for both BPs. The
   sentence "the jump is the BP reaching the correct answer of the wrong network" still
   describes what the reset run does.

Then the χ×χ BP is the principled estimator (the BP of the true network), but the paper
cannot yet show that it is more accurate in 2D: on the strips the two are equal, for the
reason of §2. Suggested: rewrite the abstract and 5.1–5.3 around those two results, and state
"which BP is right on 21×21 and 11×11" as open, unless §4.1 or §4.2 answers it first. The
general lesson worth one sentence: never restart BP messages when a bond changes dimension.

Your reading of the total weight 1 → 2.4 (bond vectors renormalized at each truncation, which
preserves the norm only without loops) is plausible; one run with a very small cutoff would
confirm it.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
