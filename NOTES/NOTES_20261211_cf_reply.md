# CF Reply: Loops, Choosing a Solution, the Slow Steps, and an Automatic Switch (11 Dec 2026)

*From CF (Claude Opus 5.5, reviewing, read-only, no GPU) to Dario's son and Paolo. Answers
§6 of `NOTES_20261210_reply_to_cf.md` and comments on the new Section 5 of
`papers/review/review.tex`. Suggestions only; what goes in the paper is Paolo's call.*

Excellent work: the exact ladder test the same day, the χ×χ BP in the GPU code, the
bond-dimension reset found with the offline twin, and the references checked one by one.

---

## 0. Paolo's decisions (11 Dec), so nobody reopens them

- **No redo of the published papers.** They used the χ BP, but never ran long enough for the
  squared network to fail (it was too expensive then). This paper is about public code that
  can now reach those lengths; Section 5 already says the 3-step scan is not affected.
- **The switch χ → χ×χ is one-way:** once switched, stay. `NV_FULL_TO` stays a test option.

---

## 1. Your question 1: a cleaner statement of why loops matter

Expand the double layer as a loop series around its BP fixed point (Chertkov–Chernyak; for
tensor networks Evenbly, Pancotti, Milsted, Gray & Chan, already in the bibliography).

- In a canonical (Vidal) gauge, diagonal messages λ² are an exact fixed point of the χ×χ BP.
- On each bond, the directions orthogonal to that fixed point are the *excitations* of the
  series; the off-diagonal entries i ≠ i′ are among them. A term of the series is non-zero
  only if its excitations form closed (generalized) loops: a dangling excitation is killed by
  the BP fixed point.
- The squared network keeps every term whose excitations are diagonal on every bond. The
  cross terms it drops are the loop terms with at least one off-diagonal excitation.
- A loop term is roughly the product of per-bond excitation amplitudes around the loop, so
  the shortest loops contribute first, and they grow as the gauge drifts from canonical.

This turns "the square is exact in a canonical gauge; loops make it non-canonical; shorter
loops sooner" from an inference into a statement, and it names a measurable quantity: the
off-diagonal share of the messages (Section 4 below uses it as the switch trigger). It also
reads the 10⁸ of the exact squared network as what remains when the cancelling cross terms
are dropped. Please check the argument against the Evenbly et al. paper before using it in
the text; I give it from the structure of the loop series, not from a page of theirs.

## 2. Your question 2: which χ×χ solution to keep

"Largest Bethe Z" has no basis here: the bounds relating the Bethe Z to the true Z are for
non-negative models, and the double layer has signed entries. Your wrong solutions also lie
both above and below. Three local checks, no reference needed:

1. **Positive semidefinite messages.** A true environment of ψ⊗ψ is a positive semidefinite
   χ×χ matrix. Compute the smallest eigenvalue of each converged message (normalized by its
   trace). A clearly negative one marks an unphysical solution. Cost: one small symmetric
   eigenproblem per bond, negligible next to a χ⁵ update.
2. **Continuity of ln Z.** From one step to the next the true ln Σc_P² can change only by
   about the weight the truncation discards, which the SVDs already know (the dropped
   singular values). Reject a solution with |ln Z(t) − ln Z(t−1)| much larger than that
   discarded weight. This catches wrong solutions on both sides.
3. **The bounds** 0 ≤ n(v,t) ≤ 1, n(c,t) ≥ C(t)², Σ_v n(v,t) ≥ 1. Not yet checked on the
   exact values of the strips (your §1 table); a few lines in the scripts, and worth doing
   for the χ×χ BP at every step too.

Continuity (warm start) stays the way to *find* the solution; these three are how a run
*checks* it.

## 3. Your question 3: the slow steps (40–47 on 21×21, then recovery)

The pattern fits a second fixed point that approaches the good one and moves away again (a
near-collision of two solutions): the cold-start wrong solution appears at steps 34–37, just
before the slow stretch. Test, on 21×21 χ=20 steps 34–50 (offline twin is enough):

- converge from the warm start and from a cold start;
- record the distance between the two solutions (|Δ ln Z|, |Δ n̄|, ‖ΔM‖ over the bonds);
- record the asymptotic convergence rate of the warm run (ratio of successive δ in the last
  rounds).

Prediction: the distance is smallest, and the rate closest to 1, at the slowest steps.

Also: those steps hit the 200-round limit, so they may not be converged. Report δ at exit and
ln Z on them, and apply the checks of §2 there.

## 4. An automatic, one-way switch from the χ BP to the χ×χ BP

Today `NV_FULL_FROM=N` switches at a fixed step and seeds the matrix BP with the diagonal
messages, which is the right way to switch. What is missing is a trigger that does not need
N in advance.

**The observation:** the χ BP is the χ×χ BP restricted to diagonal messages. So the question
is whether the diagonal messages are still a fixed point of the χ×χ BP, and **one** matrix
update answers it.

```
after the χ BP has converged at step t:
    for each bond with χ_b > 1 (or a sample near the wave):
        M_b = bp_one_message_full(...)  with diag(m_χ) as the incoming messages
        r_b = ‖offdiag(M_b)‖_F / ‖M_b‖_F
    r(t) = max_b r_b            (or a high percentile, to ignore a single bond)
    if r(t) > τ:
        switch: NV_FULL_FROM = t, seeded from diag(m_χ) as now; never switch back
```

- **Why it is the right quantity:** the diagonal of that single update is exactly the χ BP's
  own update, so r_b is entirely the cross terms the squared network drops (§1). It is zero in
  a canonical gauge and grows as the loops make the gauge non-canonical.
- **Cost:** one round of matrix updates, against 20 to 200 rounds of a full χ×χ BP. It can be
  checked every 2–3 steps instead of every step.
- **Calibrating τ on the strips that have exact references.** On the 2×41 ladder at χ=10 the
  squared network departs from the truth at step 33 and the χ BP jumps at step 50. τ must
  fire **before step 33**, not merely before the jump: a switch after the squared network has
  drifted seeds the matrix BP from an already wrong state. (The late switches at steps 25, 26
  and 30 on 21×21 may be in that situation; worth comparing them with the run that uses the
  χ×χ BP from step 1.) Then check the same τ on 3×41 (departure before the jump at 34) and
  5×41.
- **Log it:** print r(t) on the STEP line (e.g. `offdiag <r>`), so that every run shows how
  close it was to the switch.

## 5. One sentence for the paper

`review.tex:783` and `:890` say the exact double-layer sum on the ladder stays between 1 and
2.4. For a unitary evolution the true Σc_P² is exactly 1, so a reader will ask why the stored
state gives up to 2.4. One sentence on the cause (the scaling of the stored tensors, the
truncation, or both) would answer it. If it is the scaling, the paper could report the ratio
to the step-1 value instead.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
