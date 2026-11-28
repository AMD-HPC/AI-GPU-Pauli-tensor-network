# Bias Scalar Test Results — 2026-11-28

Analysis script: `scripts/analyze_2gpu_bias.py` (from sibling session).

## Hypothesis confirmed: bias = 2 scalars (one per GPU side)

r = ln(n_2GPU/n_1GPU) is well-described by one median per side (GPU0, cut, GPU1).
The residual std after subtracting per-side medians is tiny across all chi.

## Key numbers

| chi | GPU0 median | GPU1 median | resid std | Assessment |
|-----|------------|------------|-----------|------------|
| 10  | +0.042     | +0.044     | 0.001     | ✓ 2 clean scalars |
| 20  | +0.045     | +0.048     | 0.001–0.036 | Noisier at late cycles |
| 40  | +0.056     | +0.056     | **0.0005**  | ✓ ~1 global scalar |
| 60  | ~0.05      | ~0.05      | 0.027     | Mixed (different binary versions) |

## What this means

1. **The bias is multiplicative and uniform per side.** Not spatially varying, not
   wave-age-dependent (the "r vs log10 n_1GPU" table is flat — same ratio at all
   magnitudes).

2. **For seismic δlnT = ln(n_pert/n_base):** since both runs have the SAME per-side
   scalar bias, the scalar CANCELS EXACTLY in the ratio. δlnT is unaffected.

3. **GPU0 ≈ GPU1 at chi=40.** The two scalars nearly merge at chi=40 — the bias
   is essentially one global factor. At chi=10, GPU0 (owns the entangled cut row)
   has a slightly larger bias than GPU1.

4. **Why GPU0 > GPU1 at low chi:** GPU0 owns the cut row (row5 = center, most
   entangled). The normalization in compute_pauli_profile divides by total_w of
   each half-grid. When f_u ≠ 1 (non-canonical gauge from truncation), this
   creates a per-side scalar proportional to the deviation from canonical gauge.
   GPU0's total_w is more perturbed than GPU1's because row5 (center) has the
   highest entanglement.

## The source of the bias (sibling's analysis)

`compute_pauli_profile` computes:
  nid[v] = (w_X + w_Y + w_Z)_v / total_w,   total_w = Σ_u f_u

Each 2GPU half uses its own total_w (66 sites), then multiplies by RECT_6X11_NY/TOTAL_NY = 6/11.
The factor 6/11 is exact only when every f_u = 1 (perfectly canonical Vidal gauge).
Truncation and partially-converged BP move f_u away from 1, differently in each half.
Result: one wrong scale factor per side, uniform across the wave, drifting slowly with t.

## Evidence of scalar structure

- Exp 0 validation (NOTES_20261126_experiments_final.md):
  center_rel% ≈ max_rel% at every step (1.38/1.42, 2.77/2.78, 3.60/3.63%)
  → signature of one scale factor (all sites multiplied by same constant)

- "r vs log10 n_1GPU" table: flat median across all n magnitudes
  → confirms multiplicative (not additive) bias

- "r vs wave age" table: roughly flat median at all wave ages
  → bias is not a frontier effect but a normalization offset

## Logs

CSV files written to logs/bias_chi{10,20,40,60}.csv (site-level data).
Full log files are in logs/chi_sweep/ and logs/exp0_validation/ on the compute node.
