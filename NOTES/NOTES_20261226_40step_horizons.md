# 40-step adequacy horizon results (26 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

Continuing from `NOTES_20261224_chi_adequacy_sweep.md`.

## Status

chi=40 k3 40-step: done (exit=0, C_NL 40 = +0.054641)
chi=50 k3 40-step: done (exit=0, C_NL 40 = +0.060527)
chi=60 k3 40-step: RUNNING at step 12/40 (~47 min remaining)

## Horizon results so far (2D KS, plot_chi_adequacy.py)

Script run with `--tmax21 28` on current logs (chi=60 had 12 steps):

| pair | N=10^4 (n_e=N*S / n_e=N) | N=10^6 (n_e=N*S / n_e=N) |
|------|--------------------------|--------------------------|
| 4→8  | 2 / 2                    | 2 / 2                    |
| 8→12 | 3 / 4                    | 2 / 2                    |
| 12→20| 4 / 5                    | 3 / 3                    |
| 20→30| 5 / 8                    | 3 / 4                    |
| 30→40| 6 / 15                   | 4 / 5                    |
| 40→50| **8 / 22**               | **5 / 5**                |
| 50→60| **9 / >14**              | **5 / 6**                |

Old paper values: chi=40→50 "8--$>$20" and "5"; chi=50→60 "9--18" and "5--6".

**Key change:** chi=40→50 N=10^4 h_N = 22 (not ">20"). The 40-step run resolved the
second bound: at N=10^4 and n_e=N (most conservative), chi=40 and chi=50 are distinguishable
from step 22. h_NS = 8 is unchanged (same as the old 20-step result).

**chi=50→60 N=10^4 h_N pending:** h_NS = 9 is confirmed. h_N is >14 at time of writing
(chi=60 at step 14). The old "18" was the step-18 BP glitch in the chi=60 k3 20-step run;
the 40-step rerun should not have it (`21x21_chi60_k3_rerun.log` showed no spike).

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

## Next

1. chi=60 k3 40-step finishes → run `plot_chi_adequacy.py --tmax21 40` → get chi=50→60 h_N
2. Update paper table: "8--$>$20" → "8--22" for chi=40→50
3. Update paper text: "for all 20 steps" → more precise statement
4. Regenerate figure with --tmax21 40
5. Force-add logs, commit and push

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
