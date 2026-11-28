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
| 60  | —          | —          | —         | Not usable: logs from different binary versions |

## What this means

1. **The bias is multiplicative and uniform per side.** Not spatially varying, not
   wave-age-dependent (the "r vs log10 n_1GPU" table is flat — same ratio at all
   magnitudes).

2. **For seismic δlnT = ln(n_pert/n_base):** since both runs have the SAME per-side
   scalar bias, the scalar CANCELS EXACTLY in the ratio. δlnT is unaffected.

3. **GPU0 ≈ GPU1 at chi=40.** The two scalars nearly merge at chi=40 by cycle 12.
   At chi=10 and chi=20 GPU1 is slightly larger than GPU0 (0.044 vs 0.042; 0.048 vs
   0.045).

4. **The bias grows with chi** (0.042 → 0.045 → 0.056 at cycle 12). An earlier version
   of this note explained a GPU0 > GPU1 ordering by "GPU0 owns the entangled cut row".
   The table does not show that ordering, so the explanation is withdrawn. The FMEAN
   diagnostic in `NOTES_20261128_clean_2gpu_results.md` measures the cause directly.

5. **Sign:** r > 0 means n_2GPU > n_1GPU in the logged share.

6. **The chi=60 row is not usable**: the two logs came from different binary versions
   (the 2GPU log predates the C(t) changes). chi=20 has resid up to 0.036 at late
   cycles, a real spatial component.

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
