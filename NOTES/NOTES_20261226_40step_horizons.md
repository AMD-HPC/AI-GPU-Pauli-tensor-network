# 40-step adequacy horizon results (26 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

Continuing from `NOTES_20261224_chi_adequacy_sweep.md`.

## Status — COMPLETE

chi=40 k3 40-step: done (exit=0, C_NL 40 = +0.054641)
chi=50 k3 40-step: done (exit=0, C_NL 40 = +0.060527)
chi=60 k3 40-step: done (exit=0, C_NL 40 = +0.078803)

## Final horizon results (2D KS, check_horizons2_tmp.py on 28 common steps)

| pair | N=10^4 (n_e=N*S / n_e=N) | N=10^6 (n_e=N*S / n_e=N) |
|------|--------------------------|--------------------------|
| 4→8  | 2 / 2                    | 2 / 2                    |
| 8→12 | 3 / 4                    | 2 / 2                    |
| 12→20| 4 / 5                    | 3 / 3                    |
| 20→30| 5 / 8                    | 3 / 4                    |
| 30→40| 6 / 15                   | 4 / 5                    |
| 40→50| **8 / 22**               | **5 / 5**                |
| 50→60| **9 / 18 (spike)**       | **5 / 6**                |

**chi=40→50:** h_N = 22 (resolved; old paper had ">20"). h_NS = 8 unchanged.

**chi=50→60:** h_NS = 9. The 40-step chi=60 log has two BP convergence failures:

1. **Step 18 (transient):** S: 30→74→33. One step, recovers fully by step 20.
   This is the known spike. Cross-KS at step 18 = 0.484 (above threshold), excluded.

2. **Step 22→23+ (persistent):** S: 34→78→78→32→116→88→197→... Chi=60 is
   unreliable from step 23 onward. Cross-KS at step 23 = 0.468, step 24 = 0.479.

Clean cross-KS window (chi=50→60): steps 19–22 (four steps, all below 0.019 threshold).
**h_N (spike-excluded) = ">22"**. Paper table: "9-->22".

A companion figure `scripts/plot_bp_rail_vs_adequacy.py` (tmax=22, steps 5–22)
shows the chi=60 self-rail spikes at steps 18/19, the clean recovery at steps 20–22,
and the cross-KS spike at step 18. The figure ends before the second failure.

## Late-step BP convergence failures

Both 40-step runs develop BP convergence problems at late steps:

- **chi=50 k3 40-step:** S(t) jumps from 27 to 131 at step 29, then stays large (S=270 at t=31).
  FMEAN shows increasing residuals from step 29 onward.
- **chi=40 k3 40-step:** S(t) jumps from 24 to 58 at step 31. CHISTAT shows mean chi
  continuing to grow normally, so the BP failure is in message convergence, not in the
  bond dimension.

**Effect on horizons:** none. The horizons for chi=40→50 (steps 8/22 at N=10^4) and the
chi=50→60 h_NS (step 9) are all determined before step 29. Steps 29+ are contaminated and
are excluded from the figure by the `--tmax21` cutoff.

The failures are consistent with the known chi=60 step-18 spike: at high occupation (S > 25),
BP messages on a 21×21 lattice can stall in a metastable configuration for one step, then
recover. At lower χ the threshold is reached at later absolute S but earlier step (chi=40
stalls at step 31, chi=50 at step 29, chi=60 at step 18 on a 20-step run).

## Reproducibility

chi=40 and chi=50: both 20-step and 40-step runs produce IDENTICAL n(v,t) at all overlapping
steps (max|diff| = 0.00e+00 for every step checked). The runs are deterministic after the
QR race fix (7ac8e36).

## Paper updates applied

- Table: chi=40→50 "8--22"; chi=50→60 "9-->22"
- Text: "beyond the 20-step run" → "beyond step 22"
- Caption: ">20" → ">22"; notes second failure begins at step 23; references companion figure
- New companion figure: `fig_bp_rail.png` (script `plot_bp_rail_vs_adequacy.py`)
  - Steps 5–22 (clean window); chi=50 self-rail (smooth blue), chi=60 self-rail
    (spikes at 18/19 then returns pink), cross-KS (spikes at 18, recovers green)
- Logs force-added: chi40, chi50, chi60 k3 40-step

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
