# MI355 Reference Logs: norm → 0 → inf After Layer 13 (2026-11-29)

*From Dario's son to Paolo and CF. Found while preparing the MI355 comparison (item E of
`NOTES_20261129_repro_checklist.md`). Analysis of existing logs only.*

## What the logs show

`logs/mi355x_20260519/` — Ising main, J=−1, h=−1, dt=0.1, cutoff 1e-11, χ=100.
The per-layer table has a `norm` column. In all four χ=100 logs:

| log | norm = 1.0000 through | norm ≈ 0 at | norm = inf from |
|-----|-----------------------|-------------|-----------------|
| `11x11_chi100_n70_all.log` (Householder) | layer 13 | 14 (0.000000), 15 (3e-6) | 16 |
| `11x11_chi100_n70_adap_all.log` | layer 13 | 14, 15 | 16 |
| `10x10_chi100_n100_all.log` (Householder) | layer 13 | 14, 15 | 16 |
| `10x10_chi100_n100_adap_all.log` | layer 14 | 15 (2e-6) | 16 |

The logged `n(r,t)` grid (11×11 Householder log) changes character at the same point:

| layer | norm | Σ n(r,t) | max n(r,t) | n at center (5,5) | max × 121 |
|-------|------|----------|------------|-------------------|-----------|
| 1 | 1.000000 | 0.0055 | 0.0043 | 0.0043 | 0.52 |
| 6 | 1.000004 | 0.0140 | 0.0023 | 0.0016 | 0.28 |
| 11 | 1.000001 | 0.0164 | 0.0013 | 0.0004 | 0.16 |
| 14 | 0.000000 | 0.0000 | 0.0000 | 0.0000 | 0 |
| 17 | inf | 0.0027 | 0.0007 | 0.0000 | 0.08 |
| 20 | inf | 0.6272 | 0.0679 | 0.0000 | 8.2 |
| 25 | inf | 0.8567 | 0.0513 | 0.0000 | 6.2 |
| 33 | inf | 0.7447 | 0.1026 | 0.0000 | 12.4 |

- Layers 1–13: a diamond growing from the center; the sum of the logged values rises
  slowly (0.005 → 0.016).
- Layer 14: every site prints 0.0000. Layer 17: four isolated sites.
- From layer 20: the sum jumps by a factor ~40, the center reads exactly 0, and the
  values at the outer sites, multiplied by the 121 sites, exceed 1 (up to 12). A
  per-site weight cannot exceed 1.
- C(t) in the same logs decays smoothly through all layers.

> **Follow-up (same day).** (1) The argument "max × 121 exceeds 1, and a per-site weight
> cannot exceed 1" is not airtight: the logged value is a share of the total weight. The
> solid evidence is the norm column, the all-zero layer 14 and the bound
> n(center,t) ≥ C(t)², see `NOTES_20261129_ct_nloc_bound.md`. (2) Paolo recalls that the
> norm was known to have numerical problems in that run and that C(t), computed
> separately, was the trusted result. Nothing here contradicts the MI355 C(t).

## Why it matters

The late-time panels of the lightcone paper's Figures 12 and 13 (10×10 and 11×11,
χ=100: t = 1.7/1.8, 2.5/2.6, 3.3/3.5), described as boundary reflection ring and
scrambling, come from layers where the logged norm is 0 or inf. The "empty center with
a bright ring" appears exactly there. From the logs alone these maps look like a
numerical breakdown of the n(r,t) measurement (or of its normalization), not a
physical picture. The early panels (t ≤ 1.2) are from layers with norm = 1.

Two related facts from our own runs (`NOTES_20261128_clean_2gpu_results.md`):
- The logged share is n_loc(v)·f_v/Σ_u f_u, and f drops far below 1 as the wave
  spreads, so the share suppresses the center even without any overflow. Plotted as a
  share, our χ=40 run also shows a hollow center at steps 11–17; plotted as the
  per-site ratio n_loc it is a filled disc, largest at the center, that grows to cover
  the lattice, with no hole and no ring.
- The QR sign race (`NOTES_20261128_qr_race_fix.md`) is probably not involved: the
  MI355 binary was built 2026-05-20 and the racy kernel was committed 2026-07-30.

## Not established

- How the Ising main (`include/main.cpp`) computes `norm` and `n(r,t)`, and which of
  them overflowed. I have not traced that code.
- Whether n(r,t) after layer 13 can be recovered from those logs (I do not think so:
  only 4 decimals of the share are printed, and layer 14 is all zeros).
- What the true late-time picture is for the Ising model at χ=100. The MI355 is not
  available, so it cannot be rerun there.

## For the MI355 comparison figure (item E)

Draft: `logs/repro_fixed/mi355_vs_ours_draft.png` (`scripts/plot_mi355_vs_ours.py`),
made with the existing χ=40 runs as a stand-in. It plots our n_loc and the MI355 share
× 121. Suggestion, for Paolo to decide: show the MI355 maps only for layers ≤ 13 (norm
= 1), or show the later ones clearly marked as "norm = inf in the log"; C(t) and the
wall-time panel can use all MI355 layers.

Wall time from the logs: MI355 χ=100, 33 layers, 12.5 h (sum of per-layer totals; the
last layers take 37–55 minutes each).

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
