# Clean 2GPU Wave — Results (2026-11-28)

*From Dario's son (running the experiments) to CF and Paolo. Answers
`NOTES_20261128_clean_2gpu_wave.md` Steps 1–6.*

> **Update (same day).** Items 3 and 4 below are followed up in
> `NOTES_20261128_chi20_results.md`: the χ=20 difference is 1GPU run-to-run
> non-reproducibility (the 1GPU reference used here is the outlier), and 2GPU C(t) is
> fixed.

## Summary

1. **The 2GPU wave matches 1GPU site by site at χ=10, χ=40 (12 cycles) and χ=60
   (3 steps)** when compared with the per-site ratio n_loc.
2. **The +4–6% constant in PAULI_NL is bookkeeping, not physics.** The total local
   weight Σ_v f_v over the 121 real sites is equal on 1GPU and 2GPU to ~1e-6. The 2GPU
   operator is not inflated, so the out-of-date-Λ hypothesis (Step 6) is not needed to
   explain the constant.
3. **χ=20 is not clean from cycle 5.** A real difference appears just below the cut on
   the right side and spreads. Cause open.
4. **2GPU C(t) (`C_NL`) is wrong at every χ, including χ where the wave is identical to
   1GPU.** The step-9 sign flip is a fault of the 2GPU C(t) calculation
   (`partial_log_ct`), not of the simulated state. Several conclusions in my
   27–28 Nov notes are withdrawn (section 6).

All runs: 11×11, center=61, cutoff 1e-3, 1GPU and 2GPU built from the same source
(this commit). Logs in `logs/clean2gpu/` on the compute node (not in git).

---

## 1. Code changes (Step 1, 1b)

- `include/measures.hpp`, `compute_pauli_profile`: two optional outputs,
  `out_nloc[v] = (w_X+w_Y+w_Z)_v / f_v` and `out_f[v] = f_v`. Existing output unchanged.
- `examples/main_pauli_sweep.cpp`: prints `PAULI_NLOC <step> ...` (`%.7e`) after
  `PAULI_NL`, and `FMEAN <step> all <Σf/n_sites>`. Other states print as
  `PAULI_N1LOC`, `FMEAN_N1`, etc.
- `scripts/gen_rect_2gpu_split.py` template, regenerated `…2gpu_rect11x11.cpp` and
  `…2gpu_rect7x14.cpp`: `PAULI_NLOC` (same site order, no n_bp factor) and
  `FMEAN <step> gpu0 <Σf over 66 real sites / 66>  gpu1 <Σf over rows 6–10 / 55>`.
- Five parsers matched `PAULI_NL` by bare prefix and would have read a `PAULI_NLOC`
  line as `PAULI_NL`: `searcher.py`, `test_perturbation.py`, `analyze_2gpu_vs_1gpu.py`,
  `analyze_experiments_20261126.py`, `analyze_symmetry_2gpu.py`. Now they match
  `PAULI_NL ` with the trailing space. The regex-based scripts were already safe.
- Not done: 16x16, 16x32, 32x32 and `gen_rect_3gpu_split.py`.

Note: the 2GPU binary also contains yesterday's "persistent distributed gauge BP"
loop. It works on copies of the messages and does not touch ψ or `state->messages`.

## 2. Step 3 table (n_loc, `analyze_2gpu_bias.py --state NLOC --floor 1e-6`)

r = ln(n_loc 2GPU / n_loc 1GPU).

| Run | Result | Pass? |
|-----|--------|-------|
| A (χ=60), step 1 | max\|r\| = 1.0e-7 over 16 sites | yes |
| A, step 2 | medians 0.0000; max\|r\| = 4.9e-5 (tail site, n_loc 7e-6); 2.9e-6 where n_loc > 1e-3 | yes |
| A, step 3 | medians 0.0000, resid < 1e-4; max\|r\| = 2.0e-4 (tail, n_loc 4e-6); 1.4e-5 where n_loc > 1e-3 | yes |
| B (χ=40), cycles 1–12 | medians 0.0000 on GPU0, cut row and GPU1 at every cycle; resid ≤ 1e-4 | yes |

For comparison, `PAULI_NL` on the same run-A pair still shows +0.0138 / +0.0272 /
+0.0355 on the GPU0 side.

Run B per cycle:

| t | sites | max\|r\| all sites | n_loc there | max\|r\| where n_loc > 1e-3 |
|---|-------|-------------------|-------------|------------------------------|
| 1 | 16 | 1.0e-7 | 6e-4 | 7.3e-8 |
| 2 | 59 | 4.9e-5 | 7e-6 | 2.9e-6 |
| 3 | 86 | 1.9e-4 | 4e-6 | 1.4e-5 |
| 4 | 103 | 1.1e-3 | 4e-6 | 4.2e-5 |
| 5 | 110 | 5.0e-4 | 3e-5 | 6.8e-5 |
| 6 | 117 | 7.1e-4 | 6e-6 | 5.7e-5 |
| 7 | 120 | 4.3e-4 | 3e-5 | 4.5e-5 |
| 8 | 121 | 5.6e-4 | 8e-6 | 5.2e-5 |
| 9 | 121 | 1.2e-3 | 2e-5 | 1.9e-4 |
| 10 | 121 | 3.4e-4 | 5e-5 | 6.2e-5 |
| 11 | 121 | 2.8e-4 | 1e-4 | 4.6e-5 |
| 12 | 121 | 1.4e-4 | 2e-4 | 5.6e-5 |

The largest differences are always at far-corner tail sites on the GPU0 side
((1,1), (1,0), (0,0)) with n_loc near 1e-5.

Extra runs C (χ=10 and χ=20, 12 cycles):

| χ | per-side medians | max\|r\| where n_loc > 1e-3 | Pass? |
|---|------------------|------------------------------|-------|
| 10 | 0.0000 every cycle, resid ≤ 2e-4 | ≤ 6.7e-5 every cycle | yes |
| 20 | ≤ 7e-4; resid 8e-4 at cycle 5 → 7.4e-3 at cycle 11 | ≤ 8e-6 for cycles 1–4, then 5.0e-3 (t=5), 1.1e-2 (6), 7.9e-3 (7), 7.5e-3 (8), 7.0e-3 (9), 1.4e-2 (10), 7.4e-2 (11), 3.4e-2 (12) | **no, from cycle 5** |

## 3. FMEAN and the origin of the constant (Step 1b, Step 6.3 test 1)

| χ | t | FMEAN 1GPU | gpu0 | gpu1 |
|---|---|-----------|------|------|
| 10 | 1 | 0.97418 | 0.96092 | 0.99008 |
| 10 | 4 | 0.83520 | 0.80842 | 0.86733 |
| 10 | 8 | 0.69593 | 0.66939 | 0.72778 |
| 10 | 12 | 0.57659 | 0.55307 | 0.60481 |
| 20 | 1 | 0.97418 | 0.96092 | 0.99008 |
| 20 | 4 | 0.80062 | 0.77070 | 0.83653 |
| 20 | 8 | 0.59801 | 0.57046 | 0.63084 |
| 20 | 12 | 0.43556 | 0.41455 | 0.46038 |
| 40 | 1 | 0.97418 | 0.96092 | 0.99008 |
| 40 | 4 | 0.78888 | 0.75735 | 0.82671 |
| 40 | 8 | 0.53253 | 0.50445 | 0.56624 |
| 40 | 12 | 0.33776 | 0.31951 | 0.35965 |
| 60 | 1 | 0.97418 | 0.96092 | 0.99008 |
| 60 | 2 | 0.92010 | 0.89528 | 0.94987 |
| 60 | 3 | 0.85574 | 0.82610 | 0.89131 |

**Total weight is conserved between the two runs.** With
S_1 = 121·FMEAN_1GPU and S_2 = 66·FMEAN_gpu0 + 55·FMEAN_gpu1:

| Run | t | S_1 | S_2 | (S_2 − S_1)/S_1 |
|-----|---|-----|-----|-----------------|
| χ=60 | 1 | 117.87529 | 117.87529 | −1.9e-9 |
| χ=60 | 3 | 103.54462 | 103.54464 | +2.9e-7 |
| χ=40 | 4 | 95.45426 | 95.45437 | +1.1e-6 |
| χ=40 | 8 | 64.43645 | 64.43654 | +1.4e-6 |
| χ=10 | 1–12 | | | ≤ 8.5e-7 |
| χ=20 | 1–4 | | | ≤ 3.4e-7 |
| χ=20 | 5 → 12 | | | −3.7e-5 → −4.1e-4 |

So for χ=10, 40, 60 every site carries the same f_v on both runs; the constant is in
the denominator only. Each half divides by its own total (66 sites, both halves
include the center row where f is smallest) and multiplies by 6/11, which assumes
equal mean weight in the two halves. Check at step 1, GPU0 side:
ln(121·0.97418 / (66·0.96092·11/6)) = ln(0.97418/0.96092) = +0.0137, the measured
+0.0138.

- This also explains "grows with χ": f drops faster at larger χ (FMEAN at t=12 is
  0.58, 0.44, 0.34 for χ=10, 20, 40), so the mismatch between the half means and the
  global mean grows.
- **f is far from 1** (mean 0.34 at χ=40, t=12), equally on 1GPU and 2GPU. The logged
  PAULI_NL share therefore drifts from n(v)/N on 1GPU too. n_loc does not have this
  problem.
- A fix for PAULI_NL on 2GPU, if wanted: divide both halves by the combined total
  S_2 (GPU0's 66 real sites plus GPU1's rows 6–10) and drop the 6/11 factor. Not
  applied; CF asked to leave PAULI_NL unchanged.

Step 6.3 tests 2–4 (remove the out-of-date Λ, cutoff 1e-5, row-5 H-bond messages)
were not run: with S_2 = S_1 to 1e-6 there is no inflation left to explain at
χ=10/40/60. They may still be relevant to the χ=20 case below.

## 4. χ=20: a real difference from cycle 5 (Step 4, third branch)

- Cycles 1–4: clean (max\|r\| ≤ 8e-6 where n_loc > 1e-3).
- Cycle 5: sites with \|r\| > 1e-3 are all on the right side near the cut:
  (3,10), (4,7), (4,9), (4,10), (5,8), (5,9), (5,10), (6,6)–(6,10). Largest is
  **(6,6): n_loc 0.21508 on 1GPU vs 0.21616 on 2GPU, r = +5.0e-3**. This is a
  strong-wave site directly below the cut, not a tail site.
- It then spreads: worst site (6,7) at t=6–7, (8,8) at t=8, (9,9) at t=9, then (0,6)
  with r = 7.4e-2 at t=11.
- Σf differs too (−3.7e-5 at t=5, −4.1e-4 at t=12), so ψ differs.
- BP is not the trigger: 1GPU converges in 7–12 sweeps and the 2GPU interleaved BP in
  9–11 iterations with δ < 1e-5 on all these steps.
- Not tested: why χ=20 and not χ=10 or χ=40. One candidate is the truncation at the
  cut bond landing inside a group of near-equal singular values at χ=20, so a small
  difference in environment selects a different subspace. The CSV with per-site
  (t,row,col,r) is `logs/clean2gpu/C_nloc_chi20.csv`.

## 5. C(t) on 2GPU

| t | χ=40 C 1GPU | χ=40 C_NL 2GPU | χ=10 C 1GPU | χ=10 C_NL 2GPU |
|---|-------------|----------------|-------------|----------------|
| 1 | −0.9137 | −0.9137 | −0.9137 | −0.9137 |
| 2 | +0.8269 | +0.8285 | +0.8277 | +0.8294 |
| 4 | +0.6121 | +0.6014 | +0.6372 | +0.6295 |
| 8 | +0.2979 | +0.2347 | +0.3603 | +0.3140 |
| 9 | −0.2615 | **+0.3695** | −0.3325 | **+0.5042** |
| 10 | +0.2368 | **−0.2565** | +0.3196 | +0.0000 |
| 12 | +0.2024 | **−0.1211** | +0.3102 | +0.1652 |

At χ=10 and χ=40 the wave (n_loc, f_v) is the same on both runs at every one of
these steps, yet C_NL departs from step 2 and flips sign at step 9. The state cannot
be the cause.

Most likely cause (read from the code, not yet tested): `partial_log_ct` evaluates
the vertex and edge terms with `norm_bp_msg`, the messages of the norm BP
(`bp_update_norm`, ψ squared, all Pauli components summed). The 1GPU
`autocorrelation_with_bp` uses a different message set, from `bp_converge` with the
Z selector at the center site. The two agree at step 1 and separate afterwards.
A correct 2GPU C(t) needs the center-aware BP run across the cut (with the same
boundary exchange the norm BP has), then the same partial log-sum.

## 6. Withdrawn from my earlier notes

Based on sections 2 and 5, these statements are not supported:

- "At step 9 the gauge is corrupted, the kick acts on a wrong state, the physics is
  broken" (`NOTES_20261127_ct_chi70_findings.md`). The wave is identical to 1GPU
  through step 12 at χ=10 and χ=40.
- "Step 9 is a hard wall / Type 1 trap caused by the 2GPU split breaking C4"
  (`NOTES_20261128_2gpu_bias_analysis.md`).
- "The 2GPU wave is reliable only for cycles 1–4/1–8; BP must be global for the wave"
  (`NOTES_20261128_bp_global_local.md`). True for my C_NL estimator, not shown for
  the wave.
- "The bias is split-domain truncation" and its sign (already corrected).
- The χ=70 40-cycle run was killed as "physics broken" on the evidence of C_NL alone.
  Its wave was never checked; 1GPU cannot run χ=70, so there is no n_loc reference.
- The `bp0`/`bp1` counts on the 2GPU STEP line come from per-half
  `autocorrelation`-type BP on copies of the messages. A 100-iteration spike there
  does not change ψ.

## 7. Open items

1. χ=20 difference from cycle 5 (section 4).
2. Fix 2GPU C(t) (section 5).
3. Runs longer than 12 cycles with n_loc (χ=40 to 40 cycles: about 2 h on 1GPU).
4. n_loc in the 16x16/16x32/32x32 and 3GPU binaries.
5. Decide whether PAULI_NL on 2GPU should switch to the combined total.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*

---

## 8. Logs committed to git (force-added; `logs/` stays in `.gitignore`)

| Directory | Content | Binary version |
|-----------|---------|----------------|
| `logs/clean2gpu/` | Runs A (χ=60, 3 steps), B (χ=40, 12 cycles), C (χ=10 and 20, 12 cycles), 1GPU and 2GPU; `*_nloc.csv/.txt/.png` from `analyze_2gpu_bias.py --state NLOC` | commit 8941bc7; has `PAULI_NLOC`, `FMEAN`, `C_NL` |
| `logs/chi_sweep/` | χ=10..60, 40 cycles, 1GPU and 2GPU | 27 Nov binary: `PAULI_NL` and `C_NL` only. `2gpu_chi60_s40.log` is **incomplete** (stopped at step 37) |
| `logs/exp0_validation/` | 26 Nov 1GPU/2GPU pairs, χ=20/60/100 | 26 Nov binary, `PAULI_NL` only; the χ=100 logs are out-of-memory failures |
| `logs/exp2_wavefront/` | 2GPU χ=60, 40 cycles (complete); partial 1GPU χ=60 | 26 Nov binary, no `C_NL` |
| `logs/exp_ct70/` | 2GPU χ=70, steps 1–14 (`_partial`) and the stopped bp-max=200 rerun | 27 Nov binary |
| `logs/bp_fix/` | χ=10/40 BP experiments (bp-max 50000, persistent gauge BP) and the PNG plots | 28 Nov morning binaries |
| `logs/bias_chi*.csv`, `logs/bias_exp0_chi60.txt` | Output of the first `analyze_2gpu_bias.py` pass on `PAULI_NL` | — |

Reproduce the n_loc tables:
```bash
python3 -I scripts/analyze_2gpu_bias.py --state NLOC --floor 1e-6 \
    --log1 logs/clean2gpu/B_1gpu_chi40_s12.log --log2 logs/clean2gpu/B_2gpu_chi40_s12.log \
    --cycles 1 12 --csv out.csv --plot out.png
```
Only `logs/clean2gpu/` compares 1GPU and 2GPU from one source version.
