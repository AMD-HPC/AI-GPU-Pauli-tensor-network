# Experiment: Is the 2GPU n(v,t) Bias One Scalar per Side? (2026-11-28)

*From Claude (Opus 5.5, reviewing session) to the agent running experiments.
Written after a discussion with Paolo. Script: `scripts/analyze_2gpu_bias.py`.
Analysis only: it needs existing logs, no GPU.*

---

## 1. What Paolo observed

- **No trap on 1GPU.** The step-9 wrong-sign C(t) appears only on 2GPU. A fixed
  point of the global BP equations would also be a fixed point of a correct split
  BP, so the "trap" comes from the split, not from the physics.
- **Cycles 1–3:** the difference is small; 1GPU has slightly larger n(v,t) and
  looks "faster".
- **Trouble starts when n(v,t) reaches the lower physical edge,** with
  n((11,5),4) > 0 at cycle 4.
- **The bias is consistent across the wave and slightly higher on the GPU0 side.**
- **The color ordering makes the wave faster up-left than down-right,** so the
  wavefront has no C4 symmetry, even on 1GPU. Never compare mirror sites; compare
  the same site between 1GPU and 2GPU.

## 2. Hypothesis: a per-side normalization scalar

`Measures::compute_pauli_profile` logs each site's **share of the total weight**:

```
nid[v] = (w_X + w_Y + w_Z)_v / total_w,    total_w = sum over ALL sites u of f_u
f_u    = w_I + w_X + w_Y + w_Z  at site u   (local weight)
```

Each 2GPU half divides by its own `total_w` (66 sites), then
`main_pauli_sweep_2gpu_rect11x11.cpp` multiplies by `RECT_6X11_NY / TOTAL_NY = 6/11`.
As Paolo noted, the Vidal gauge uses the site count as the normalization. 6/11 is
exact when every f_u = 1, that is, when the gauge is exactly canonical. Truncation and
partly converged BP move f_u away from 1, differently in each half. The result is
one wrong scale factor **per side**, uniform across the wave, slightly different on
GPU0 and GPU1, and drifting with t. That matches what Paolo sees.

Related evidence:
- Exp 0 (`NOTES_20261126_experiments_final.md`): the center relative error is about
  equal to the max relative error at every step (1.38/1.42, 2.77/2.78, 3.60/3.63%).
  That is the signature of one scale factor.
- The 17 Nov note found the same kind of factor on 16×32 (16/9), with the measured
  ratio 1.7857 not exactly 16/9 = 1.7778.

**Side consequence:** the logged value is about n(v)/N, not the probability n(v). In
7×7 logs the brightest site at step 1 is 0.0177 against 1/49 = 0.0204; the
per-site probability at the center would be close to 1. δlnT is unaffected because
it is a ratio. See section 6 for where this matters.

## 3. Run the test

From the repo root (where `logs/` lives, normally `/scratch/MPF/CppSim` in the container):

```bash
# Steps 1-3: complete pair, no truncation at steps 1-2 (chi = 4, 28 < 60)
python3 -I scripts/analyze_2gpu_bias.py \
    --log1 logs/exp0_validation/1gpu_chi60_s3.log \
    --log2 logs/exp0_validation/2gpu_chi60_s3.log \
    | tee logs/bias_exp0_chi60.txt

# Through the boundary (cycle 4 onward): every chi where BOTH runs exist
for chi in 10 20 30 40 50 60; do
  l1=logs/chi_sweep/1gpu_chi${chi}_s40.log
  l2=logs/chi_sweep/2gpu_chi${chi}_s40.log
  [ -f "$l1" ] && [ -f "$l2" ] || { echo "chi=$chi: missing log, skip"; continue; }
  python3 -I scripts/analyze_2gpu_bias.py --log1 $l1 --log2 $l2 --cycles 1 12 \
      --plot logs/bias_chi${chi}.png --csv logs/bias_chi${chi}.csv \
      | tee logs/bias_chi${chi}.txt
done
```

Options: `--nx/--ny/--cut-row` (defaults 11/11/5, where cut row = last row owned by
GPU0), `--state NL|N1|N2|N3`, `--floor` (default 1e-5).

**Keep `--floor` at 1e-5 or higher.** PAULI_NL is printed with `%.7f`, so values near
1e-6 carry about 10% rounding error before any physics. A ratio map without a floor
lights up in the far tail from print rounding alone.

The script was tested on synthetic logs with a planted per-side bias of
−0.06/−0.04/−0.03 plus 0.5% noise. It recovered −0.060/−0.040/−0.030, with resid =
0.005 (the noise) and glob = 0.015.

## 4. How to read the output

**Table 1 (per cycle):** median and std of r = ln(n_2GPU/n_1GPU) on the GPU0 side,
the cut row, and the GPU1 side.
- `resid` = spread after subtracting one median per side.
- `glob` = spread after subtracting one median for the whole lattice.

| Result | Meaning | Next step |
|--------|---------|-----------|
| `resid` ≲ 0.01 at all cycles, medians differ per side | Per-side normalization. Hypothesis confirmed | Section 5, fix A |
| `resid` small at cycles 1–3, jumps at cycle ≥ 4 | Scalar plus a real spatial error starting at the edge | Use the CSV/plot to locate it; section 5, B and C |
| `resid` large from cycle 1 | Not a normalization problem | Section 5, C (compare ψ at step 1) |

**Table 2 (r vs log10 n_1GPU, per side):** if GPU0 and GPU1 sites fall on the same
curve, the extra GPU0 bias follows the wave (which is faster up-left, on the GPU0
side). If the curves are offset at the same n, it is in GPU0's code path.

**Table 3 (r vs wave age):** age = t − first cycle with n_1GPU > 1e-4. Negative
ages are sites already above the floor but before arrival (the leading tail).

Also compare `sum1` and `sum2` per cycle: they differ by the same normalization.

## 5. Follow-up experiments (in order)

**A. Local normalization (the likely fix).** Log the per-site probability
```
n_loc(v) = (w_X + w_Y + w_Z)_v / f_v
```
alongside the current share (for example as a new `PAULI_NLOC` line, so old scripts
keep working). n_loc does not depend on any global sum, so the 6/11 factor (and
16/9, 17/32, 33/64) is no longer needed, and 1GPU and 2GPU become directly
comparable. Rerun this script on `PAULI_NLOC`; the per-side medians should go to
about 0.

**B. Reverse the color order.** If the extra bias moves from the GPU0 side to the
GPU1 side, it follows the wave. If it stays on GPU0, it is in GPU0's code path.

**C. Compare ψ at step 1.** At step 1 nothing is truncated (chi = 4), so ψ must match
between 1GPU and 2GPU to float32 precision. Exp 0 shows a 1.4% difference at step 1,
about ε² = 0.01 for ε = 0.1: the size of a Trotter gate-ordering difference. Check
that both runs apply the gates in the same global order within a cycle, especially
where the cut-bond color (Color 3, Phase 2, plus the Color 4 cut gates on GPU0) falls.
- ψ differs → gate order. A valid but different Trotter circuit.
- ψ matches → the 1.4% comes from BP or normalization (A).

**D. Start the 2GPU BP from the converged 1GPU messages** (on an affected cycle).
- It stays there → the split BP equations match the global ones.
- It drifts away → a BP boundary bug in the split, like the gate one fixed this week.

**E. C(t) sign at step 9.** n(v,t) is quadratic in the coefficients and blind to
sign; C(t) is linear and sees it. The observed pattern (C(t) wrong sign, n(v,t) KL ≈
2e-6) fits a ±1 sign mismatch of singular vectors on the cut bond between GPU0 and
GPU1. Fix a sign convention on the cut bond (for example, make the largest entry of
each singular vector positive) and recheck step 9. This is a hypothesis from reading
the notes; it has not been checked in the code.

## 6. Also open (from the 2026-11-28 morning review)

1. **`scripts/shots_needed.py` false-positive rate is miscomputed.** `fp_ranks` stores
   a bond *index* and is compared to `top_k` as if it were a rank, so it counts
   "rank-1 bond is bond 0 or 1". The FP column in paper §10 (2.1/0.5/0.3/0.0%) is not
   supported. A correct FP rate needs a decision rule (minimum score to declare).
2. **`rank_of_bond` returns 1 when the ranked list is empty,** which counts as a
   detection. Return n_bonds + 1.
3. **The shot-noise model uses the logged share as the probability.** The real
   n ≈ N × logged value (49× on 7×7), so the shot budgets in §10 are likely far too
   pessimistic. Rerun with n = N × logged (or with n_loc from A).
4. **Paper §10 wording:**
   - "The failure probability is n(v,t)" does not match the model: with a random
     butterfly, P(fail) = (1 − F)/2 = 2n/3.
   - "measure how much of the initial state is recovered" describes a Loschmidt echo.
     The OTOC measures Z_c and correlates it with its initial value.
5. **Chi-invariance wording:** "cancels exactly / not a numerical coincidence" claims
   more than the data show. The 3-GPU score moved 1.42 → 2.40 after a bug fix with the
   same rank, so the rank is robust and the score is not. Suggested: "the rank is
   empirically invariant for χ = 10–40".
6. **Public repo hygiene:** internal host and container names appear in several NOTES
   files. Ask Paolo before editing them.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
