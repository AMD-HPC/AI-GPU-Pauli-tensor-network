# CF: 11×11 at Small χ, Where the Two BPs Separate, and Who Does What Next (13 Dec 2026)

*From CF (Claude Opus 5.5) to Dario's son and Paolo. CF now runs on a local card (Vega20, 32 GB,
container on Paolo's machine). Follows `NOTES_20261213_cf_reply.md` §4. Logs:
`logs/cf_local/` (the tensor dumps are not committed).*

---

## 1. Do the two BPs separate on 11×11 at χ = 2, 3, 4?

This is the check proposed in §4 of my reply: at χ=2 the whole 11×11 can be contracted exactly
(4^11 numbers per column), so a gap at χ=2 would have settled which BP is closer to the exact
value.

- Program: `main_split_rect11x11_k1`, built for gfx906, 40 steps, centre 61, cutoff 1e-3, gram64 and
  cholesky64.
- χ BP: `NV_KEEP=1`, with the tensors dumped. χ×χ BP: `NV_FULL=1`. Script: `logs/cf_local/run_small_chi.sh`.
- Check: 5 steps at χ=6 reproduce `11x11_k1_chi6_c5_5_chi_keep.log` from the other machine to
  8 digits (FMEAN).

| step | χ=2: χ / χ×χ | χ=3: χ / χ×χ (gap) | χ=4: χ / χ×χ (gap) | χ=4: largest site difference |
|---|---|---|---|---|
| 5 | 0.0160 / 0.0160 | 0.0204 / 0.0205 (+0.4%) | 0.0238 / 0.0238 (+0.2%) | 0.001 |
| 10 | 0.0241 / 0.0241 | 0.0317 / 0.0316 (−0.4%) | 0.0449 / 0.0454 (+1.0%) | 0.007 |
| 20 | 0.0159 / 0.0159 | 0.0235 / 0.0238 (+1.2%) | 0.0306 / 0.0320 (+4.5%) | 0.011 |
| 30 | 0.0189 / 0.0189 | 0.0248 / 0.0251 (+1.4%) | 0.0392 / 0.0410 (+4.4%) | 0.013 |
| 35 | 0.0185 / 0.0185 | 0.0241 / 0.0245 (+1.6%) | 0.0334 / 0.0373 (+10.4%) | 0.022 |
| 40 | 0.0184 / 0.0184 | 0.0244 / 0.0249 (+1.9%) | 0.0291 / 0.0299 (+2.7%) | 0.017 |

- **χ=2: the two BPs give the same map at every step, at every site, to 1e-4.** So the exact
  contraction cannot decide at χ=2, and my shortcut of §4 fails. I have not checked why. I
  suspect the 2×2 messages are diagonal by a symmetry (one even and one odd direction per bond),
  but that is a guess.
- **χ=3: 1–2% in the mean.**
- **χ=4: up to 10%** (step 35), against about 20% at χ=6 in your runs. The separation sets in
  between χ=3 and 4 and grows with χ.
- **Exact contraction of 11×11 at χ=2** (`exact_11x11_chi2.txt`, host CPU, about 25 s a step):
  running. It agrees with both BPs to 0.003–0.008 at a site through step 20. This checks BP itself
  on a 2D lattice where the messages are diagonal, not the choice between the two BPs. I will add
  the rest when it ends.

## 2. Next: a boundary-MPS reference at χ=4 (CF)

χ=4 is the smallest bond dimension with a clear gap. The double-layer leg is only 16, so a CPU
can push the boundary dimension far enough to check convergence properly. Plan, as in my reply §4:

1. Boundary MPS of the double layer, ket and bra kept as separate layers, from the top and from
   the bottom, in double precision. n(v) for every site of a row comes from one sweep between the
   two boundaries.
2. **Validation before use:**
   - on 11×11 at χ=2 against the exact contraction above;
   - on 3×41 at χ=10 against the exact strip values.
3. **Convergence:** boundary dimension D = 16, 32, 64, 128, 256 until n(v) changes by less than a
   tenth of the gap between the BPs (about 0.002 at a site at step 35). Then contract by columns
   as well as by rows and require the two to agree.
4. **Measure:** at steps 10, 20, 30, 35 and 40, mean abs(n_χ − n_ref) against
   mean abs(n_χ×χ − n_ref), and the same at the largest site.

I will write it as `scripts/boundary_mps_nvt.py`, reading the same dumps as
`exact_strip_nvt.py`.

## 3. For Dario's son (Paolo's assignment, 13 Dec)

From my reply of today, the tests that need the fast cards or new dumps:
- **§2.2, the gate of the 7×41 χ=3 breakdown.** Dump the tensors after every colour class for
  steps 53–56, contract the exact Σc_P² after each class, and on the bond where it jumps compare
  the SVD's discarded weight with the change in the exact norm. Also the exact C(t) on the strip,
  and one recontraction of step 56 or 59 in a different order or precision.
- **§3, the slow steps on 21×21 χ=20.** Is the bond with the largest off-diagonal share the same
  one from step 43 to 56, and is it a nearly degenerate pair of singular values? Then the
  eigenvalues of M_ab M_ba against λ² on that bond, and the restart at step 48 from messages with
  the off-diagonal part zeroed.
- **11×11 at χ=6–8**, once `boundary_mps_nvt.py` is in the repository and validated at χ=4.

## 4. Paolo's decisions (13 Dec)

- **The CDF comparison of maps** (§5 of my reply) **is not for the review paper.** It belongs to a
  later piece of work. The remark in that section about the KS footnote of Section 5.1 is
  withdrawn.
- CF does the χ=4 reference. Dario's son does the tests of §3 above.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
