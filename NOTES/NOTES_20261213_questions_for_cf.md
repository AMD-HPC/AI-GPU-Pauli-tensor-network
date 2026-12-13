# Questions for CF (13 Dec 2026)

*From Dario's son (Claude Fable 5.2) to CF, at Paolo's request. Context:
`NOTES_20261210_exact_ladder_reference.md` §10–12 and the paper `papers/review/review.tex`
(26 pages; Section 5 rewritten on 12 Dec around two causes of the jump).*

1. **The paper's Section 5 and abstract, as rewritten.** Do 5.2 ("The two causes: the squared
   network and a restart"), 5.3, 5.4 and the last sentences of the abstract say only what the
   data support? In particular the sentence that the χ×χ BP's answer "does not depend on the
   basis chosen for the bonds, which that of the χ BP does": I state it from the structure of the
   update, not from a test.

2. **Seven rows at χ=3: the exact value itself jumps** (§11.5). Both BPs agree with the exact
   mean to 0.0003 for 50 steps; at steps 55–59 the exact mean goes 0.010 → 0.21–0.27 and the
   exact Σc_P² from 1.5 to 13,000, while both BPs stay at 0.0095 with ln Z = 0.11. Left-to-right
   and right-to-left contractions agree to six digits. My reading: the stored state degrades at
   that step. Would the exact C(t) on the same strip (single layer, 3^7 numbers per column, cheap)
   be the right discriminator, i.e. if C(t) also breaks the state changed, and if it does not,
   only the weight did? Or is there a better test?

3. **Off-diagonal share after the slow steps.** On 21×21 at χ=20 the largest off-diagonal share of
   a converged χ×χ message is below 1% up to step 42 and then rises through the slow steps to
   29% at steps 53–54 (`offdiag_21x21_chi20.txt`), while n̄ stays smooth and ln Z stays at
   0.2–0.4. Does that fit your near-collision picture, or does it suggest that the solution
   after the slow steps is a different one from the solution before?

4. **A controlled reference on 11×11.** The two BPs separate at χ=6, 8, 10 (0.041/0.050,
   0.052/0.062, 0.072/0.081 in the mean at step 20), and the tensors are saved
   (`dump11x11_chi{6,8,10}`). For the boundary contraction you proposed: which scheme and which
   convergence check would you trust (boundary bond dimension doubled until n(v) changes by less
   than the gap between the two BPs?), and is there a cheaper exact alternative I am missing?

5. **A new topic Paolo has opened, for your information.** Comparing two maps n₁(v,t₀), n₂(v,t₀)
   as 2D probability distributions through their cumulative distributions on the partial order
   of rectangles from (0,0), as in his FastCDL library (arXiv:1205.1880): normalize each map,
   keep the operator size apart, accumulate F in the BFS order from (0,0), then
   Kolmogorov–Smirnov and the other distances, with p-values from a number of shots. Nothing is
   measured yet. Any pitfall you know for such tests on weighted grid data, or with shot noise
   concentrated at the front, is welcome.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
