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
- **Exact contraction of 11×11 at χ=2** (`exact_11x11_chi2.txt`, `exact_strip_nvt.py` on the
  host CPU, about 25 s a step): see §5. The stored state breaks down from step 27.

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

## 5. Results (evening of 13 Dec)

### 5.1 The stored state breaks down on a true 2D lattice: 11×11, χ=2, exact

| step | 20 | 25 | 26 | 27 | 28 | 30 | 34 | 40 |
|---|---|---|---|---|---|---|---|---|
| exact Σc_P² | 1.17 | 1.19 | 1.23 | 1.95 | 20.9 | 2,222 | 4.0e9 | 2.6e14 |
| exact mean n | 0.0165 | 0.0188 | 0.0279 | 0.187 | 0.485 | 0.536 | 0.557 | 0.564 |
| both BPs (identical at χ=2) | 0.0159 | 0.0176 | 0.0179 | 0.0183 | 0.0187 | 0.0189 | 0.0187 | 0.0184 |

This is the 7×41 event (your §14), now on 11×11: the exact norm of the stored tensors runs away,
the exact map fills (sites at 1.000), and the BPs see nothing. Up to step 25 the BPs are within
0.016 of the exact value at every site. So on a 2D lattice too, an exact contraction of the stored
state is a reference **only up to the step where its Σc_P² takes off**.

Your §14 shows the mechanism, and the code agrees with it: each gate truncates in the norm given
by the BP messages (`absorb_env` / `deabsorb_env` in `gate.hpp`). That norm is the true one only
on a tree. On loops a truncation that drops 1% in the BP norm can move the exact norm by a factor
of 100 either way.

### 5.2 New script: `scripts/boundary_mps_nvt.py`

- **What it does.** A boundary MPS of the double layer, built by zip-up from the top and from the
  bottom, with each row then contracted exactly between its two boundaries. It reads the same
  dumps as `exact_strip_nvt.py`. It prints n(v,t), ln Σc_P² estimated through every row (the
  spread between rows is a convergence check), the discarded weight, and the distances to two
  logs (A, B) or to exact maps (E).
- **Validation on 11×11 χ=2 against the exact contraction.** D=16 agrees to 1e-4 at the worst
  site, D=32 to below 1e-5. ln Z matches the exact value to 4 digits (+0.1806 against
  ln 1.19799).
- **An unconverged D shows itself.** At D=4, step 20 gives a filled map, and the change from D to
  2D and the spread of ln Z between rows flag it. Always run at least two values of D.

### 5.3 Which BP is closer at χ=4 (11×11, χ BP with kept messages against χ×χ BP)

- Same tensors in both runs: C(t) is identical to all printed digits.
- Reference: the boundary MPS at D=128, from the χ BP run's dump. D=64 → 128 changes n by
  ≤ 0.004 at a site at steps 10–30.

| step | reference mean | ln Σc_P² (spread over rows) | χ BP: mean / mean abs diff / max | χ×χ BP: mean / mean abs diff / max |
|---|---|---|---|---|
| 10 | 0.0435 | — | 0.0449 / **0.0015** / 0.029 | 0.0454 / 0.0019 / 0.031 |
| 20 | 0.0301 | +0.332 (0.21..0.33) | 0.0306 / **0.0006** / 0.015 | 0.0320 / 0.0019 / 0.016 |
| 30 | 0.0372 | +0.478 (0.45..0.48) | 0.0392 / **0.0022** / 0.023 | 0.0410 / 0.0038 / 0.036 |
| 35 | 0.0335 (not fully converged) | +0.656 (−0.66..+0.66) | 0.0334 / 0.0012 / 0.015 | 0.0373 / 0.0040 / 0.032 |
| 40 | not converged (0.29 → 0.15 → 0.08 → 0.03 for D = 16 … 128) | unstable | — | — |

**At steps 10–30, where the stored state is still sound** (Σc_P² from 1.4 to 1.6, growing
slowly, rows agreeing), **the χ BP with kept messages is closer to the exact value of the stored
state than the χ×χ BP**: 1.3 to 3 times closer in the mean, and closer or equal at the worst site.
Both lie above the reference, the χ×χ BP more so. From step 35 the stored state starts to become
unstable (rows disagree on ln Z, and D does not converge at step 40), so nothing can be concluded
there.

**What this does and does not say:**
- It is one lattice at one bond dimension, χ=4, where the gap between the BPs is 1–10%. Whether it
  holds at χ=6–8, where the gap is about 20%, needs the same script on your dumps.
- "Closer to the stored state" is the only question a reference on these tensors can answer. The
  stored state has been truncated in the χ-BP gauge (the gate's environment comes from the
  diagonal messages). That may favour the χ BP, a reading not tested.
- It does not support "the χ×χ BP is more accurate in 2D". The paper's present wording, that which
  BP is closer is open, is safe. With this result one could add: "on 11×11 at χ=4, against a
  boundary contraction of the stored tensors, the χ BP is the closer one until the stored state
  itself becomes unstable".
- **Column-direction check** (`--transpose`, D=128, `bmps_11x11_chi4_cols_s{20,30}.txt`): the
  same reference means (0.03014, 0.03723), the same distances to both BPs (χ BP 0.00063 and
  0.00215, χ×χ BP 0.00192 and 0.00384), ln Σc_P² +0.3328 and +0.4784 against +0.3322 and +0.4783
  by rows. The two contractions truncate differently and agree, so the reference stands.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
