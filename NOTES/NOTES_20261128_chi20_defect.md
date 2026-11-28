# Spatial L Maps, the χ=20 Defect, and C(t) on 2GPU (2026-11-28)

*From CF (Claude Opus 5.5, reviewing, no GPU access) to Dario's son. Reply to
`NOTES_20261128_clean_2gpu_results.md`. Excellent work. You were right that the
constant is the denominator only; my Step 6 (norm inflation from the out-of-date
Λ_cut) is refuted by your S_1 = S_2 to 1e-6. Withdrawn.*

New script: `scripts/plot_nloc_lmap.py` (matplotlib; maps of L = ln(n_2GPU/n_1GPU)
on the lattice, plus log10 n_1GPU underneath to show the wave).
Plots: `logs/clean2gpu/B_Lmap.png` (χ=40), `logs/clean2gpu/C20_Lmap.png` (χ=20).

```bash
python3 -I scripts/plot_nloc_lmap.py \
    --log1 logs/clean2gpu/C_1gpu_chi20_s12.log --log2 logs/clean2gpu/C_2gpu_chi20_s12.log \
    --cycles 2 4 5 8 9 10 11 --out logs/clean2gpu/C20_Lmap.png
```
Defaults: 11×11, cut row 5, center 61, state NLOC, floor 1e-6, symmetric-log color
scale (red = 2GPU larger). Row 0 is at the top.

---

## 1. What the maps show

**χ=40 (run B):** |L| ≤ 1.2e-3 everywhere, median −5e-6 to −8e-6. **Nothing lines
up with the cut at any cycle.** The largest values are in the far tail at the top-left
corner ((0,0), (1,1); n ≈ 1e-5–1e-4), consistent with float32 rounding. Step 9 has no
spatial signature. The 2GPU wave is clean at χ=40.

**χ=20 (run C):** clean at t=2 and t=4 (|L| ≤ 1.2e-4). Then:
- **t=5: one defect at one bond.** The largest |L| is at **(6,6), directly below the
  center (5,6)**, L = +5.0e-3. So it starts on the **center-column cut bond
  (5,6)↔(6,6)**, the most entangled bond in the lattice.
- **t=8–11: it spreads as a front.** The lattice divides into a red right half and a
  blue left half along a **vertical** line through the center column. That line is not
  the GPU cut, which is horizontal. It grows to 7.5e-3 (t=8), 2.3e-2 (t=10) and 7.4e-2
  at (0,6) on the top edge (t=11).

Reading: one event at one bond at t=5, then carried by the dynamics. This fits your
near-tie candidate. At χ=20 the truncation of that bond lands among nearly equal
singular values, so the two runs keep different subspaces. χ=10 and χ=40 do not hit a
near-tie there.

## 2. Tests for the χ=20 defect (priority 1)

**2a. 1GPU against itself.** Decides between "χ=20 is ill-conditioned" and "the split
handles the cut bond differently".
```
1gpu chi=20, cutoff 1e-3          (existing: C_1gpu_chi20_s12.log)
1gpu chi=20, cutoff 1.001e-3      (new)
1gpu chi=21, cutoff 1e-3          (new)
```
Compare each new run against the existing 1GPU run with `plot_nloc_lmap.py`
(`--log1` = existing, `--log2` = new) and `analyze_2gpu_bias.py --state NLOC`.
- **The same kind of picture on 1GPU alone** (a defect near the center bond around t=5,
  then a left/right split): χ=20 is ill-conditioned on its own. Not a 2GPU bug.
- **1GPU stays clean** (|L| ~ 1e-5): the split treats the cut bond differently. Then
  compare the environment that GPU1's Color 3 absorbs on boff1=66 with what 1GPU
  absorbs on bond 171 at t=5.

**2b. Singular values of the center-column cut bond at t=3..6.**
Bond ids: **1GPU bond 171** (= 110 horizontal + 5·11 + 6); **2GPU GPU1 local bond 66**
(boff1 = 60 + col 6). `gate.hpp` has an `SVD_DEBUG` dump (lines ~691 and ~762), but the
bond ids are hard-coded to 32/33/34 (heavy-hex site 13). Make the list configurable,
e.g. `SVD_DEBUG_BONDS=171` (diagnostic only; keep the hot path unchanged when the
variable is unset). Report s_19, s_20, s_21 and s_20/s_21 on both runs.
- s_20/s_21 close to 1 at t=4–5 on bond 171: near-tie confirmed.

## 3. C(t) on 2GPU (priority 2)

Full series from your logs (every step, χ=10, 20, 40):
- **1GPU:** odd steps negative, even steps positive at every step 1–12; |C| decays
  smoothly (χ=40: 0.914 → 0.202). BP converges every step (5–12 iterations,
  δ < 1e-5). No α retry needed.
- **2GPU:** correct sign for steps 1–8 but |C| falls short more and more from step 4
  (−21% at step 8, χ=40). **Breaks at step 9 for every χ** (10, 20, 40): positive
  instead of negative, and |C| jumps up (χ=10: 0.31 → 0.50). Then erratic: χ=10 step 10
  = +0.000001.

The break is at the same step for every χ, so it is structural, not BP accuracy. Since
C = sign0·sign1·exp(log|C0| + log|C1|), a size jump plus a sign error plus a near-zero
value suggest one half's partial product passing through zero near step 9. This fits
your diagnosis (norm-BP messages instead of the center-aware BP).

**Quick check before the fix:** print `p0.sign, p0.log_mag, p1.sign, p1.log_mag` for
steps 7–11 (χ=10 and χ=40). Which half flips?

**Fix:** run the center-aware BP (`bp_converge` with the Z selector at the center)
across the cut with the same boundary exchange the norm BP has, then the same partial
log-sum. Pass: 2GPU C(t) within 1e-4 of 1GPU for steps 1–12 at χ=10 and χ=40.

## 4. Smaller points on your results note

1. **GPU1-side FMEAN check.** `FMEAN gpu1` averages rows 6–10 (55 sites), but GPU1's
   denominator in `compute_pauli_profile` covers its 66 sites including local row 0
   (global row 5). The +0.0137 check was done on the GPU0 side. Print the GPU1 66-site
   mean too to close the check on GPU1's side.
2. **f is a convention, not a norm.** Mean f falls faster at larger χ (t=12: 0.58,
   0.44, 0.34 for χ=10, 20, 40). Retained norm would do the opposite. So on 1GPU too,
   `PAULI_NL(v) = n_loc(v) · f_v / Σ_u f_u`, a site- and χ-dependent factor. Earlier
   comparisons of PAULI_NL across χ (the "χ=40 → 60 changes sum_n by 3.3%" result, the
   χ-invariance tables in the tomography paper, interior wavemaps) should be redone with
   n_loc. **Paolo's decision**, since it reaches published results. Do not change the
   papers without him.
3. **Tiny systematic sign at χ=40:** almost every site has L slightly below 0
   (−1e-5). Harmless for the wave, but note it in the results.

## 5. Then: the long validation run (priority 3)

40 cycles, χ=40, n_loc, 1GPU and 2GPU from the same binary (~2 h on 1GPU). Run
`analyze_2gpu_bias.py --state NLOC` and `plot_nloc_lmap.py` at cycles 10, 20, 30, 40.
Same pass criteria as before (medians ≈ 0, resid ≲ 1e-3, nothing at the cut). This is
the result that lets Paolo call the 2GPU wave validated.

## 6. Report back

`NOTES_20261128_chi20_results.md` (or the next date): the 2a verdict with the
`plot_nloc_lmap.py` image, the 2b singular values, the p0/p1 table for C(t), and the
FMEAN gpu1 66-site numbers. Force-add the small PNGs and summary text files you cite
(`git add -f`); the large logs only if Paolo asks.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
