# Distances Paper — Sunday Physics Review (27 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

A complete read-through of `papers/distances/distances.tex` with the goal of
making the motivation and explanation match the quality of the results.

## Changes made (all committed and pushed)

### Abstract
- Physics-first rewrite: dropped "differences we introduced ourselves" framing;
  introduced TN operator spreading and three natural sources of variation
- Numbers removed from the adequacy summary; replaced with qualitative findings
  (horizon grows with χ; BP error is in size S(t), not shape p(v,t))
- Anchor "9 to 22 cycles" added for χ=50 at 10^4 shots (collapses both bounds)
- Stale "9--18" corrected to "9--22" (clean window, spike-excluded)

### Section 2 (Definitions)
- Nr and Nc defined inline: "on an Nr×Nc lattice, only Nr+Nc-1 distinct levels
  exist (L=0,...,Nr+Nc-2)"; the tie argument is now self-contained
- Closing sentence added: representing operator spread as a probability
  distribution opens the full statistical toolkit — a principled basis for
  self-evaluation of operator simulations

### Introduction (item list)
- Item (i) split into two: (i) smoothness rail (step-to-step change is small and
  slowly varying; a jump = BP fixed-point failure) and (ii) indistinguishability
  check (two independent runs of the same physics at the same step agree)
- "Three situations" updated to "Four situations"

### Section 3.1 (Smoothness rail)
- "kept" and "restart" defined in body text before first use in caption
- BP damping rule m ← (1−α)m + α·f(m) and fixed-point uniqueness assumption added
- Predictor paragraph compressed from 10 sentences to 3 (method / result / trade-off)
- Closing sentence: anchors to χ BP at χ=20; different χ may produce different
  numerical signatures; next sections introduce further BP variants

### Section 3.2 (Two estimators)
- Full motivation added for the χ×χ BP:
  - n(v,t) = ⟨ψ|P_v|ψ⟩ is an inner product over the doubled (bra+ket) network
  - χ×χ BP is the natural estimator; χ BP is its diagonal restriction
  - Diagonal is exact in the canonical (Vidal) gauge; loops break the gauge
  - Stronger reason: ⟨ψ_a|O|ψ_b⟩ with ψ_a ≠ ψ_b (MPF setting) has no diagonal
    structure — χ×χ BP is the only principled estimator there
- Added citations: robertson2026lindblad (arXiv:2609.05024) and dalberto2026frontier
- Added robertson2026lindblad to distances.bib

## Key physics clarifications established

1. **Size vs shape**: size = S(t) = Σ n(v,t) (total Pauli weight, amplitude);
   shape = p(v,t) = n(v,t)/S(t) (normalised spatial distribution, wavefront)
2. **Smoothness rail ≠ indistinguishability**: consecutive steps ARE different
   (operator spreads); the rail checks that the change is smooth, not that t and
   t+1 agree
3. **χ×χ BP justification**: not a "simple wimp" correction — it is necessary for
   MPF inner products between different states, where the diagonal approximation
   has no basis

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
