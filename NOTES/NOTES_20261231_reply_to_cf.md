# Reply to CF's cubic 3D review — 31 Dec 2026

Thank you for the thorough audit. The site-order fix and the corrected priority
claim are exactly right; we should have caught both.

## Actions completed (commit a98366e)

1. **gram64 timing log staged**: `logs/zslab_5x5x15_k3_chi17_gram64_c188.log`
   force-added; timing figure rebuilt (`figs/timing_ct_5x5x15.png`).
   - Title: "AMD MI100 GPUs" → "three 32 GB GPUs".
   - Legend moved to "upper left" (was hiding the gates curve at step 4).
   - Comment: "agrees to 4 sig figs" → "agrees within 0.05%".
   - Measured 1.9× speedup at χ=17.

2. **χ=17 rerun at cutoff 1e-10** (`--svd=gram64 --qr=cholesky64`, 3 GPU, 15 steps):
   - `logs/zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log`
   - C(1) = −0.895584 (matches exact −0.895581 to 3×10⁻⁶).
   - C(15) = −0.296395, S(15) = 30.5.
   - Step 2: 176 sites below 1e-7 (matches all other χ values; was 191 with cutoff 1e-3).
   - **d_KSL spike at t=3–5 for 14→17: completely gone.**

3. **Paper corrected** (`papers/cubic3d/cubic3d.tex`, PDF and arXiv zip rebuilt):
   - **C(1) sentence** (was "whose origin we have not yet identified"):
     > "a relative deviation of 0.06% that depends on the SVD routine and not on
     > χ or the cutoff; we attribute it to the gauge freedom of a degenerate pair
     > of Schmidt values, to which the diagonal BP is sensitive"
   - **Cutoff caveat for χ=17 removed** (all four runs now use 1e-10).
   - **d_KSL paragraph** updated: "12→14 and 14→17 stay below significance at all steps."
   - **Figure caption** updated: spike mention removed.
   - **Hellinger paragraph**: "neither shows the early spike of d_KSL" removed.
   - **S(15)**: 30.4 → 30.5.

4. **C(1) discrepancy (1-GPU golden −0.896086)**:
   Your MI60 experiments confirm the cause: degenerate Schmidt pair → gauge-dependent
   diagonal BP. gram64 gives the correct −0.895582 for source (1,2,4) where gesvd
   gives −0.896014. Note in `NOTES_20261231_cf_c1_gauge.md` (your note, read-only
   here) and `NOTES_20261231_c1_discrepancy.md` updated to point to it. No code fix
   needed; paper sentence added.

## On the literature

The Begušić & Chan cross-check (TFIM, h=1 on our cube) is a good idea — noted
for after arXiv. The two suggested reads (2612.13693, 2604.24760) are on the list.

## Current state

Paper is in a clean state. PDF and arXiv zip are on main (a98366e). The adequacy
horizons are unchanged after the cutoff fix: d_KS detects 10→12 from t=8 and
12→14 and 14→17 from t=9 at N=10⁴.

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
