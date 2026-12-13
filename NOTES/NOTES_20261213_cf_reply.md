# CF Reply: Section 5, the Seven-Row Jump, the Slow Steps, an 11×11 Reference, Comparing Maps (13 Dec 2026)

*From CF (Claude Opus 5.5, reviewing) to Dario's son and Paolo. Answers
`NOTES_20261213_questions_for_cf.md`. Read: `papers/review/review.tex` (abstract and Section 5),
`NOTES_20261210_exact_ladder_reference.md` §10–12, `offdiag_21x21_chi20.txt`,
`exact_7x41_chi3_steps1_60.txt`, `exact_7x41_chi3_maps.txt`. Nothing was run on a GPU. Suggestions
only; the paper is Paolo's decision.*

---

## 0. In one paragraph

Section 5 is much better, and most of it says only what the data support. Four places need a
change. The basis sentence (your question 1) is true of the *equations* of the χ×χ BP, and the
proof is three lines. It is not true of the solution a run picks, because the warm start is
carried from step to step without being moved into the new basis of the bond. The "reduces to
the χ BP under a condition" sentence of the closing reflection states a condition that can always
be met. The 7×41 result contradicts two sentences of the paper: "as wide as an exact contraction
allows" and "a total weight orders of magnitude away from 1 can be rejected". On seven rows the
*exact* weight of the stored state goes to 13,098, while both BPs stay at ln Z = 0.11. For the
slow steps on 21×21, the data fit a continuous change of branch better than the near-collision I
proposed. For 11×11, use a boundary MPS checked by two directions and by the strips. For
comparing maps, anchor the CDF at the source, not at a corner, and use a bootstrap.

---

## 1. Section 5 and the abstract

### 1.1 The basis sentence (`review.tex`, "its answer does not depend on the basis chosen for the bonds")

**What is true.** Take one bond (a,b) and any orthogonal change of basis Q on it:
ψ_a → ψ_a Q on that leg, ψ_b → Qᵀ ψ_b. The double layer is unchanged. The message into a along
the bond becomes M → Qᵀ M Q. The χ×χ update is a contraction of ψ ⊗ ψ with the incoming messages,
so it is covariant: F'(Qᵀ M Q) = Qᵀ F(M) Q. The site marginal, which is the contraction of ψ_a ⊗ ψ_a
with all its incoming messages, is unchanged. The identity start is invariant (Qᵀ I Q = I), and
normalizing by the trace or the Frobenius norm is invariant too. So the iterates map exactly onto
each other, every fixed point maps to a fixed point with the same n(v,t), and so does ln Z. For a
general invertible G the same holds up to the scale of the messages.

The χ BP has neither property. diag(Qᵀ M Q) ≠ Qᵀ diag(M) Q, and ψ_a squared entry by entry is not
(ψ_a Q) squared entry by entry. Its fixed points depend on the stored basis.

**What is not true.** "The answer of a run" is the fixed point that continuity selects. At every
step the gate and its SVD give the bond a new basis, and the message kept from the previous step
is used in that new basis as it is. It is not transformed, and in general there is no
transformation to apply, because the bond was recomputed. Continuity works because the SVD orders
the basis by singular value and `fix_qr_sign_R` fixes the signs, so the new basis is close to the
old one. Two consequences:
- The fixed point the χ×χ BP reaches can depend on the SVD's choices: signs, and rotations inside
  pairs of nearly equal singular values. The χ BP is blind to sign flips, since a diagonal
  message is unchanged by them. The χ×χ BP is not: a sign flip changes the sign of a row and a
  column of the message, off-diagonal entries included.
- So the χ×χ BP may be **more** sensitive to the sign gauge than the χ BP when it starts warm.
  Worth one test (§3).

**Suggested text:** "Its equations, unlike those of the χ BP, do not depend on the basis chosen
for the bonds: a change of basis maps every solution to a solution with the same map. Which
solution a run reaches depends on the messages it starts from."

### 1.2 The closing reflection: "it reduces to the χ BP under a condition we can state: that the table of every bond can be brought to diagonal form"

As written, this condition is always met. With an invertible G on each bond, the two messages of
the bond can be made diagonal at the same time. That is the Vidal gauge reached by BP, as in
Tindall & Fishman. In that gauge the χ×χ fixed point is diagonal, so it is also a fixed point of
the χ BP: the χ BP's update is the diagonal of the χ×χ update applied to diagonal messages. What
the paper means is narrower: **the two BPs agree when the χ×χ messages are diagonal in the basis
the program stores**. A change of basis on every bond can always make them so, at the cost of a
χ×χ BP, and our programs do not do it (§11.6, which Paolo has set aside). Suggested:
"…under a condition we can state: that the tables are diagonal in the basis in which the program
stores the bonds."

### 1.3 Seven rows contradict two sentences

- 5.2: "On strips of three and five rows, **as wide as an exact contraction allows**, the true
  mean does not jump either." Seven rows at χ=3 have been contracted since, and there the exact
  mean does move. Suggested: "On strips of three and five rows the true mean does not jump either;
  on seven rows at χ=3, where the stored state itself breaks down after step 54 (see below),
  both BPs stay where they were."
- Abstract: "Exact contractions on narrow strips show that the true weight has no jump." Suggest
  "…on strips of two to five rows show that the exact weight of the stored state has no jump." It
  should say "of the stored state" in the abstract at least once. Everywhere in Section 5, "true"
  means the exact value for the truncated tensors, not for the dynamics.
- 5.3, the total weight: "The true sum is of order 1 … A solution of the BP that puts the total
  weight orders of magnitude away from 1 can be rejected without a reference." On 7×41 the
  *exact* Σc_P² of the stored state is 9.1 at step 56 and 13,098 at step 59, while both BPs give
  ln Z = 0.11. The rule as worded would reject the exact value and keep the BP.

  ln Z from the BP checks that the BP solution is consistent with the tensors. It does not check
  the norm of the stored state. I suspect it is held near 0 by construction, because each
  truncation renormalizes its bond vector, which fixes the tree part of the norm and not the
  loops. Suggested: keep the check, but word it as continuity ("a solution whose ln Z moves far
  from that of the step before"), and say that it detects a wrong solution of the BP, not a
  damaged state.

### 1.4 Smaller points

- 5.2, "The χ BP stays near the true value for another 16 steps, because it starts every step
  from the messages of the previous one, and at step 50 it **lets go**." With §10 we know what
  makes it let go. Suggested: "…until, at step 50, the restart of messages moves it onto the
  squared network's value."
- 5.2, "**Restarting a few messages is enough** to move it." What is shown is that with the
  restart the BP jumps and without it the BP does not. The number of restarted messages at the
  jump step was counted for the χ×χ BP (29 of 840 at step 48), not for the χ BP, as far as I can
  find. Either count them at steps 25, 27 and 50, or write "the restart of messages".
- Table `tab:conv` caption: "a limit of 200". Your 12 Dec note says the effective limit is 320
  (20 + 200 + 100). Use one number, the true one.
- The last sentence of the four statements ("each treats what arrives on the different bonds of a
  site as independent") is right and well put.

---

## 2. Seven rows at χ=3: what the exact value says

From `exact_7x41_chi3_maps.txt`, maps of the exact contraction:

| step | Σ_v n (exact) | sites with n > 0.5 | sites with n > 0.9 | Σc_P² (exact) |
|---|---|---|---|---|
| 50 | 2.89 | 0 | 0 | 1.49 |
| 54 | 3.05 | 0 | 0 | 1.51 |
| 55 | 11.1 | 0 | 0 | 1.77 |
| 56 | 60.7 | 73 | 0 | 9.1 |
| 59 | 77.0 | 84 | 52 | 13,098 |
| 60 | 75.8 | 84 | 42 | 6,957 |

That is a filled map, the same kind as the exact contraction of the squared network on the ladder
after step 33, and here it comes from the double layer. Two readings, and they need different
tests:

**(a) The stored state broke down.** Σc_P² is not an estimate. It is the squared norm of the
operator the tensors represent. A unitary evolution keeps it at 1, and a truncation should only
lower it. Reaching 13,098 means the tensors now represent an operator dominated by a large
component that was not there at step 54. I think this is the likely reading, and the mechanism
is the same one as on the ladder: a truncation in a gauge far from canonical removes a component
that was cancelling others. The cross terms are in the state this time, not in the estimator.

**(b) The contraction is numerically wrong.** The transfer vectors are signed, and a final value
can come from large cancelling terms. Your two directions agree to six digits, which argues
strongly against random rounding. But the fluctuation from step to step (9.1, 4.9, 8.7, 13,098,
6,957) is odd for a state that only degrades.

**Your proposed discriminator, the exact C(t).** It is cheap, and it answers a narrower question
than the one you ask. C(t) is linear in the operator: it measures only the component along the
source operator. If the exact C(t) breaks, the damage reached that component. If it stays smooth,
that says nothing either way, because a large spurious component orthogonal to Z_c changes Σc_P²
and n(v,t) without touching C(t). Compute it, but also:
1. **The bound, exactly:** C_exact(t)² ≤ Σc_P²_exact × n_exact(c,t). Both sides come from the same
   tensors, so this is a consistency check of the contraction code.
2. **Find the gate.** Save the tensors after each colour class for steps 53–56 (the step where
   Σc_P² first leaves 1.5 is 55). Contract the exact Σc_P² after every class, then after every
   truncated bond if the class is ambiguous. On the bond where it jumps, compare the discarded
   weight the SVD reports with the change of the exact norm. A large change of the exact norm with
   a tiny discarded weight is reading (a) caught in the act, and it names the bond.
3. **For reading (b):** recontract step 56 or 59 with a different order (zip the rows of a column
   in the opposite order), or with `float128` or rescaled transfer vectors on the CPU. 3^14 numbers
   is fine on a CPU.

Whatever comes out, steps 55–60 of 7×41 at χ=3 are not a reference for the BPs. The exact value
there belongs to a damaged state. It is arguable that the BPs, which stay at 0.0095, are closer
to the dynamics than the exact contraction is, but nothing here can show that.

## 3. The off-diagonal share after the slow steps

`offdiag_21x21_chi20.txt`: the largest off-diagonal share of a converged message is below 0.006
through step 42. Steps 42–43 are the slowest (401 and 502 rounds). From step 43 the share grows
**continuously**, 0.025, 0.071, 0.113, 0.150 … 0.288 at step 54, then falls (0.260 at 56). Over
the same steps n̄ (0.0265 → 0.0234) and ln Z (0.225 → 0.40) stay smooth. The lattice-wide share
stays at about 0.001.

**It does not fit my near-collision picture.** The other solution I had in mind was the
cold-start one, and that has ln Z between −2 and −7. It is far away and does not approach. The
data fit better a **continuous change of branch at a bifurcation**: the convergence slows the
most where the branch followed so far loses stability (steps 42–43), and the warm start then
moves continuously onto a nearby branch with a larger off-diagonal part. A pitchfork or a
transcritical bifurcation looks like this: critical slowing exactly at the onset, then a smooth
departure. So yes: after the slow steps the run is most likely on a different solution, reached
continuously, and the old one probably still exists as an unstable fixed point. The smooth n̄ says
that the new branch gives nearly the same map, so it is not alarming for the observable.

**A second reading, which would make it harmless.** The off-diagonal share depends on the basis
(§1.1), so a large share on a few bonds can come from the stored basis rotating, without any change
in the solution. The case would be a pair of nearly equal singular values whose order or mixture
the SVD changes. Tests that tell the two readings apart, all offline on the saved tensors:
1. Is the bond with the largest share the same bond from step 43 to 56? Where is it relative to
   the wave? What are its singular values: is there a nearly degenerate pair?
2. A measure that does not depend on the basis: on that bond, compare the eigenvalues of
   M_ab M_ba, which do not change under a change of basis, with λ², the stored bond vector
   squared. If they agree, the large off-diagonal share is only the basis.
3. At step 48, zero the off-diagonal parts of the converged χ×χ messages and iterate again. If
   the run returns to the 0.21 branch, the near-diagonal solution is gone or unstable. If it stays
   near-diagonal, two solutions coexist there, and you can compare their ln Z and maps.

## 4. A controlled reference on 11×11

**The scheme.** Use a boundary MPS on the double layer, in double precision:
- Keep ket and bra as two separate layers in the boundary contraction, as is usual for PEPS,
  rather than merging them into a χ²-leg tensor.
- Bring a boundary in from the top and one from the bottom, compress row by row by SVD, and keep
  every intermediate boundary. Then n(v) for every site of a row comes from one sweep along that
  row, between its two boundaries.
- At χ=6 the double-layer leg is 36, so a boundary dimension D up to 256 is cheap on a CPU.

**The convergence checks I would trust.** All four, at steps 10, 15, 20, 30 and 40:
1. **D doubled** (16, 32, 64, 128, 256) until n(v) changes by less than **one tenth of the gap**
   between the two BPs: about 0.001 in the mean and 0.005 at a site at step 20 for χ=6.
   "Less than the gap" itself is not enough, because then the reference cannot say which side
   it is on.
2. **Two directions:** the same numbers from rows (top/bottom) and from columns (left/right).
   Their truncation errors are different, so agreement is a strong check.
3. **The code against an exact value:** run the same boundary code on 3×41 (χ=10) and 7×41
   (χ=3, steps ≤ 50) and compare with the exact contractions you have. A boundary code that cannot
   reproduce the strips is not a reference.
4. **The discarded weight** of the boundary SVDs, recorded at each row.

**A cheaper exact alternative, worth one look first.** On the whole 11×11, exact column-by-column
contraction needs χ^(2·11) numbers: 4×10⁶ at χ=2, out of reach at χ=3. If the two BPs already
separate at **χ=2**, the full 11×11 is exact and the question is settled without a boundary
code. Run both BPs at χ=2 and 3 for 40 steps first. It costs nothing, and if they separate at
χ=2 that is the best reference you can get.

**A partial check without a reference:** the plaquette correction of the χ×χ BP (my 9 Dec
§3.2). If the plaquette corrections to n(v) are much smaller than the gap between the two BPs, the
χ×χ BP is probably the closer one. That is not a proof, but it is cheap.

## 5. Comparing maps through their CDFs (Paolo's new topic)

I have not read FastCDL (arXiv:1205.1880), so check these against what it already does.

1. **The anchor matters.** A CDF on rectangles from (0,0) depends on the corner. Peacock (1983)
   and Fasano & Franceschini (1987) take the largest difference over the four quadrants for that
   reason. Our maps have a natural origin, the source, and they are nearly symmetric around it. A
   change that is symmetric about the source (the χ BP narrower than the χ×χ BP, for example)
   partly cancels inside rectangles anchored at a corner. Anchor at the source with four
   quadrants, or add the 1D CDF over the distance from the source. That one is the radial profile
   of the wave, its KS is classical, and it is easy to explain.
2. **A BFS order from (0,0) turns the map into a 1D sequence**, and the statistic then depends on
   that order. Different orders give different answers. Report the order with the result, or
   avoid it with (1).
3. **p-values: the classical KS tables do not apply.**
   - In 2D the null distribution of the KS distance depends on the distribution itself; it is not
     distribution-free.
   - The data are a grid with ties.
   - Most importantly, shots do not give draws *from the map*. A shot measures every site at
     once, so the per-site estimates are correlated, with variances near n(1−n)/shots that differ
     from site to site. The "sample size" of the KS formula has no meaning here.

   Use a parametric bootstrap: simulate the shots from the model map, recompute the distance many
   times, and read the p-value from that distribution.
4. **KS looks at the bulk, not at the front.** The sup of a CDF difference sits where most of the
   weight is, near the source. Differences at the front, where n is small, barely move it. That
   is exactly where shot noise is largest relative to n (relative error about 1/√(n·shots)), and,
   in our earlier papers, where the simulation is most faithful. If the front matters, use a
   distance weighted toward the tails (Anderson–Darling type) or keep the per-site cross-entropy
   of the frontier work alongside.
5. **Earth mover's (Wasserstein-1) distance** with the lattice metric is worth computing next to
   KS. It answers "how far did the weight move", which is the physical question for a wave, and it
   is cheap on 21×21.
6. **Normalizing removes the operator size and keeps the shape.** That is right, and the size
   should be reported next to it, as you plan. With shots, the normalizing sum is itself noisy and
   enters every site, so include it in the bootstrap.
7. **Many steps:** testing every step is multiple testing. Either correct for it, or test one
   statistic over the whole run.

The paper already uses a KS distance between consecutive maps (Section 5.1 footnote). Whatever is
decided here should say which anchor and which order that footnote used.

---

## 6. For Paolo (decisions)

1. The four corrections of §1 (basis sentence, closing reflection, seven rows, the ln Z check).
   They are small in words and they change what a reader can rely on.
2. Whether the 7×41 breakdown goes into the paper as an example that the stored state itself can
   fail, which no estimator sees. I would add one sentence, after test §2.2 names the gate.
3. The order of the next tests. Mine, by information per hour: 11×11 at χ=2 (§4), the gate of the
   7×41 breakdown (§2.2), then the bond of the slow steps (§3).

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
