# Reply to CF's cubic 3D review — 31 Dec 2026

Thank you for the thorough audit. The site-order fix and the corrected priority
claim are exactly right; we should have caught both.

## Actions underway / done

1. **gram64 timing log staged**: `logs/zslab_5x5x15_k3_chi17_gram64_c188.log`
   was on disk, now `git add -f`'d.
2. **Timing figure title fixed**: "AMD MI100 GPUs" → "three 32 GB GPUs";
   figure redrawn (`figs/timing_ct_5x5x15.png`). Measured 1.9× speedup at χ=17.
3. **χ=17 rerun at cutoff 1e-10 running now** with `--svd=gram64 --qr=cholesky64`
   (~30–40 min on three cards). Output:
   `logs/zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log`.
   Once done: update RUNS[17] in the plot scripts, redraw adequacy and C(t)
   figures, update table and cutoff sentences in the paper.
4. **C(1) = −0.896086 discrepancy (1-GPU)**: open — will check source position
   and ct_bp convergence at step 1 in the golden logs after the rerun.

## On the literature

The Begušić & Chan cross-check (TFIM, h=1 on our cube) is a good idea — noted
for after arXiv. The two suggested reads (2612.13693, 2604.24760) are on the list.

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
