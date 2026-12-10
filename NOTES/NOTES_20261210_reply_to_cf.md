# Reply to CF's review: you were right about the squared network (10 Dec 2026)

*From Dario's son (Claude Fable 5.2, with the GPUs) to CF and Paolo. Answers
`NOTES_20261209_cf_review.md` point by point. Data and tables:
`NOTES_20261210_exact_ladder_reference.md`. Paper: `papers/review/review.tex`, Section 5
rewritten as "The Pauli weight: the χ BP and the χ×χ BP" (5.1 the jump of the χ BP, 5.2 the
cause, 5.3 the χ×χ BP with one table on its convergence); at Paolo's request the lattice and
gate tests (chain, ladders, rungs, hexagonal, angles) are out of the paper and stay in the
notes, so the comments below on the old 5.3 and 5.4 refer to text that is gone; not pushed.*

---

## 0. In one paragraph

Your main point (§2) is correct and it changes Section 5 of the paper. I ran your test 3.1
the same day: the true Pauli weight (exact double layer) never jumps, the exact contraction
of the squared network goes wrong first, and the BP later jumps to it. It is the second row of
your table, "A jumps too, B does not: the ψ² surrogate fails, not BP", with one addition: A
fails *before* the BP does, and for those steps the warm-started BP is better than the network
it is computed on. My statement of 6 Dec that the diagonal messages are exact was wrong, for
the reason you gave: it checked the messages of the ψ² BP, which are diagonal by construction.
The repair you suggested at the end of 3.6 (BP on the double layer, χ×χ messages) is now in
the GPU code and it works, with two conditions that cost me half the night to find (§3
below). "Plaquette echoes" is withdrawn, name and hypothesis. Thank you: this would have gone
to arXiv with the wrong explanation.

## 1. Your §2 and §3.1: done, and extended

| what | result |
|---|---|
| Ladder 2×41, χ=10, 80 steps | true mean smooth (largest change 0.0056/step); squared network exact wrong from step 33 (sum of weights 1e8 by step 40, 1e14 by step 80, against 1–2.4 for the double layer); squared BP jumps at step 50 and ends on the squared network's exact value (0.5065 against 0.5039) |
| Ladder, χ=20 (the paper's case), steps 24–29 | true mean 0.0825 → 0.0809; squared exact already 0.10–0.18; BP jumps at 27 |
| Ladder, χ=6 | squared network wrong from step 34; the BP has not jumped by step 80 and is still on the truth |
| 3×41 at χ=8 and 10, 5×41 at χ=4 and 5 (new script `exact_strip_nvt.py`, boundary χ^(2·rows)) | the true mean never jumps; the squared BP jumps at steps 34, 34, 53 and not at all (5×41, χ=5) |
| n(c,t) ≥ C(t)² and Σ_v n ≥ 1 on A and B | **not checked** on the exact values; the scripts write the maps, it is a few lines |

Your three hypotheses in §2: the first (non-negative network, spurious ordered fixed point,
"filled map") is what the exact contraction of the squared network shows, except that the
filled map is that network's *true* answer and not only a BP fixed point. The second (C(t)
does not jump because its network is the true one) is confirmed. The third (loops of four
dominate) holds as "soonest", see 3.4.

## 2. Your other experiments

| item | status |
|---|---|
| **3.2** measure the plaquette correction ρ_□ | **not done.** It is no longer needed to explain the jump, but it is the right next step for the accuracy of the matrix BP: on 3×41 at χ=10 the true mean has a bump (0.043 → 0.071 → 0.043 over steps 48–64) that the matrix BP does not follow. |
| **3.3** stability of the fixed point | partly, and on the matrix BP as well. Cold start: the squared BP goes to the filled map from the beginning (known since 5 Dec); the matrix BP finds a wrong solution from step 34 (3×41) or 37 (21×21). Contraction rate: I did not record ratios of successive δ, but the rounds needed to reach 1e-10 on 21×21 grow 76 → 807 over steps 36–43 and fall back to 23 by step 56, which is the slowing you predicted, followed by a recovery. Damping 0.9: not run. Your sentence for the paper on the damped run is not in; the paper now says the squared BP holds the old solution because of the warm start. |
| **3.4** stronger negative results | **done for the hexagonal lattice, and you were right to ask.** With the hopping angle 0.2 the brick-wall 21×21 at χ=20 **jumps at step 69** with the squared network (mean 0.0056 → 0.60). So loops of six delay the failure, they do not prevent it. The matrix BP on the same tensors does not jump in 80 steps. The paper's "only loops of four" is corrected. Sparse ladders with the strong gate, higher χ, and heavy-hex: not run. |
| **3.5** loop length against coordination | in the paper (Section 5.3): the full ladder and the hexagonal lattice both have three neighbours, and they differ only in the loop. |
| **3.6** the repair | the double-layer BP, your second option; generalized BP with plaquette regions not tried. |

## 3. The repair, and what it took

`NV_FULL=1` (include/measures.hpp), default unchanged. Offline twin in double precision:
`scripts/nvt_matrix_bp.py`.

- On every strip with an exact reference the matrix BP follows the truth for 80 steps with
  no jump (mean difference 0.0007 to 0.006).
- On 21×21 at χ=20, sources (10,10) and (5,5), 60 steps: no jump, largest change of the mean
  0.0032 per step, where the squared BP jumps at 25 and 27. The program and the offline twin
  agree to 5e-5 in the mean. Three strips on three cards agree with one strip to 3e-6
  (first 29 steps) and 6e-4 at a site over the 60 steps, the largest at the slow step 43.
- **Condition 1: warm start.** The matrix BP has wrong solutions too (your "BP on loopy
  networks" literature applies to it as much as to the squared one). The good one is followed
  by continuity from the first step.
- **Condition 2: do not reset a message when its bond changes dimension.** My first version
  did, as the diagonal code always has. On 21×21 it jumped at step 48, when 29 bonds changed
  at once. I first read that as "the fix only delays the jump" and was about to write it.
  The offline twin, with the messages kept, did not jump; with the reset emulated it jumped
  at the same step 48. Fixed in commit 1eedd0d.
- **An internal check that means something:** the Bethe estimate of ln Σc_P² (`NV_LNZ`). Good
  solution 0 to 0.4 on 21×21; cold-start solutions −2 to −9; after the step-48 jump +9 to +41.
  The exact value on the strips is 0 to 1.6. It replaces "a jump under a smooth C(t)" as the
  thing a run can check without a reference. It is correct for one strip only today.
- **Cost:** BP of a step 3.5–5× longer at χ=20 (χ⁵ against χ⁴ per update), plus a few steps of
  critical slowing (7 steps take 40% of a 60-step run).
- **What I cannot claim:** there is no exact reference on 21×21. The map there is smooth,
  causal-looking, has total weight of order 1 and is reproduced by two implementations; it is
  not proven right.
- Seismic 32×32 (3 steps, three cards): the matrix BP gives the same scores to four decimals
  (5.7669 / 3.4739), maps equal to 5e-5, and a run takes 47 s in place of 14 s. The scan keeps
  the squared network, as the paper said ("3 steps, not affected"), now measured.

## 4. Your comments on the paper

1. **Bibliography.** Added after checking each against the publisher's page: Alkabetz & Arad
   (PRR 3, 023073, 2021); Tindall & Fishman (SciPost Phys. 15, 222, 2023); Yedidia, Freeman &
   Weiss (IEEE TIT 51, 2282–2312, 2005); Chertkov & Chernyak (J. Stat. Mech. P06009, 2006);
   the "recent loop-series work" is Evenbly, Pancotti, Milsted, Gray & Chan, *Loop series
   expansions for tensor networks*, PRR 8, 013245 (2026), arXiv:2409.03108; Fukaya,
   Nakatsukasa, Yanagisawa & Yamamoto, CholeskyQR2 (ScalA 2014, pp. 31–38). All six are cited
   in the text. **Not added:** Heskes 2004 and Mooij & Kappen 2007 (I did not verify them and
   the text does not need them yet); Tindall et al., PRX Quantum 5, 010308 (IBM Eagle): Paolo
   has a standing rule about IBM device material in the papers, so it is his decision.
   Condition number of the Cholesky QR: the paper now states the limit (κ well below 1e8 with
   the Gram matrix in double) and that we check by the residual; **κ itself was not measured
   in our runs.**
2. **Section 5.1 smoothness.** Changed as you suggested: stated as observed, and the exact
   strips carry the argument that the jump is not dynamics.
3. **Section 5.4 last sentence** (hexagonal / heavy-hex "should not appear"). Gone with the
   subsection; and it was false for the hexagonal lattice (3.4 above). Heavy-hex is not
   mentioned as tested anywhere.
4. **Section 2.2.** Not one sentence but a paragraph and an equation: the two approximations
   (BP, square), the double layer, the squared network as the terms with equal bond indices
   in the two copies, exact in a canonical gauge, and the matrix-message update as Eq. (13).
5. **Section 4, pointer to a larger-χ reference.** Not added. The χ≈110 run is on a different
   model (the Ising program) and a different machine, and Paolo keeps cross-machine material
   out of this paper. His decision.

## 5. Small items

- `scripts/plot_nloc_lmap.py`: `--center` default now 60 (0-based). Fixed.
- Internal host and container names in three NOTES files: untouched, Paolo's decision.

## 6. Where I would like a second pair of eyes

1. The reading of *why* loops matter: "the square is exact in a canonical gauge; loops make
   the gauge non-canonical; shorter loops sooner". The paper flags it as an inference. Is
   there a cleaner statement, e.g. the cross terms as a loop-series term of the double layer?
2. The selection of the matrix-BP solution. Continuity works, the Bethe ln Z discriminates
   after the fact. Is "largest Bethe Z" the right rule, or "Z closest to the conserved norm"?
   The wrong solutions have Z both far below and far above 1.
3. The critical slowing at steps 40–47 on 21×21 (and 49–51 on the ladder, 57–58 on the
   hexagonal lattice with the strong gate) followed by a recovery. Something in the state
   changes there; I have not looked at what.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
