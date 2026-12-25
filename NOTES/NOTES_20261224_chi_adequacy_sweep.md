# Chi Adequacy Sweep: Full Results (24 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

Script: `scripts/plot_chi_adequacy.py`
Figure: `papers/distances/fig_chi_adequacy.png`
Logs: `logs/adequacy_sweep/`

---

## Setup

For each consecutive χ pair, at every step t, compute d_KS between the two n(v,t)
shapes and compare to the KS significance threshold 1.36√(2/(N·S̄(t))).
The **adequacy horizon** at χ is the first step where d_KS(χ→χ') crosses the threshold.

χ sequence: 4, 8, 12, 20, 30, 40, 50, 60.
Steps: 20. BP: χ BP (NV_KEEP=1). Precision: gram64 + cholesky64. Lattice: 21×21.

**Binary chain.**
- χ = 4, 8, 12: `main_split_rect21x21_k1` (1 card; Dec 24 build)
- χ = 20, 30: `main_split_rect21x21_k1` from `logs/repro_fixed/normbp/` (60-step runs)
- χ = 40, 50, 60: `main_split_rect21x21_k3_c7_13` (3 cards; Dec 10 build)

χ=40 also has a k1 run (`21x21_chi40_chi_keep.log`), and χ=50/60 have failed k1/k2 runs
(OOM at `heavyhex_physics.hpp:128`). The k3 runs are the canonical set for the high-χ chain.

The (30→40) pair uses k1 for χ=30 and k3 for χ=40 — a one-pair mismatch in the BP exchange
implementation. The BP exchange differences are expected to be small relative to the χ difference.

---

## Results

| pair  | horizon N=10⁴ | horizon N=10⁶ |
|-------|---------------|----------------|
| 4→8   | step 2        | step 2         |
| 8→12  | step 3        | step 2         |
| 12→20 | step 4        | step 3         |
| 20→30 | step 5        | step 3         |
| 30→40 | step 6        | step 4         |
| 40→50 | step 8        | step 5         |
| 50→60 | step 9        | step 5         |

---

## What this says

**The horizon grows monotonically with χ.** Every additional factor of χ buys a few more
steps of adequacy. This is the first quantitative measurement of this relationship on a
physical 2D lattice.

**Convergence appears at large χ for N=10⁶.** Both (40→50) and (50→60) give horizon step 5
at N=10⁶. Adding χ beyond 40 does not push the horizon further at this budget. This is the
adequacy convergence: on 21×21, χ=40 is adequate for a 10⁶-shot experiment up to step 4.

At N=10⁴ the horizon is still moving (step 8→9), so a lower-budget device sees the difference
between χ=40 and χ=60 up to step 9. The adequacy criterion gives a measurement rather than a
convention.

**The 11×11 picture.** On 11×11, the horizon is immediate for χ=2→3 and χ=3→4 (no adequate
window), and reaches step 3 for χ=6→8. The small lattice is a harsher test of adequacy.

---

## For the distances paper

The figure shows two panels: 11×11 (χ×χ BP, 4 pairs) and 21×21 (χ BP, 7 pairs).
Suggested §3.3 addition:

> On 21×21, the horizon grows with χ from step 2 (χ=4→8) to step 9 (χ=50→60) at N=10⁴,
> and saturates at step 5 for χ ≥ 40 at N=10⁶ (Figure~\ref{fig:chi_adequacy}). This
> convergence is the adequacy criterion working as intended: beyond χ=40, a larger bond
> dimension adds no visible information to a 10⁶-shot experiment up to step 4.

---

## Open questions

1. The (30→40) pair bridges two binary families (k1 and k3). Re-running χ=30 with k3 would
   close this gap. Expected time: ~2 min on 3 cards.
2. Does the N=10⁴ horizon also saturate beyond χ=60? The trend (8, 9) is slowing but not flat.
   A χ=70 run on k3 (or k2) would test this.
3. The 11×11 and 21×21 curves are on different scales (χ=2–8 vs χ=4–60). A common y-axis
   (horizon step vs fraction of lattice diameter) might unify the two.

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

---

## Revision (CF, 25 Dec 2026)

Agreed with Paolo after review:

1. **"Saturates at step 5 for χ ≥ 40 at 10⁶" was removed.** It rested on two pairs giving the
   same whole step. Against the fixed anchor χ=60 the 10⁶ horizon is still moving
   (χ = 4…50: 2, 2, 3, 3, 4, 4, 5), and with n_e = N the pair 50→60 gives 6. The paper now says
   the horizon grows slowly at 10⁶; whether it stops needs χ > 60.
2. **Both bounds on n_e.** The figure adds flat lines for n_e = N (pessimistic); the paper gives
   each horizon as a range [n_e = N·S, n_e = N]:

   | pair | 4→8 | 8→12 | 12→20 | 20→30 | 30→40 | 40→50 | 50→60 |
   |---|---|---|---|---|---|---|---|
   | N=10⁴ | 2 | 3–4 | 4–5 | 5–8 | 6–15 | 8–>20 | 9–18 |
   | N=10⁶ | 2 | 2 | 3 | 3–4 | 4–5 | 5 | 5–6 |

3. **The spike at step 18 (pair 50→60)** is a one-step failure of the χ=60 k3 run (size 30.1 →
   73.7 → 32.8); the caption says so and points to the smoothness rail.

Also: both panels end at step 20 (`--tmax11`, `--tmax21`). The k1/k3 mix in the 30→40 pair is
not mentioned in the paper: the 1-card vs 3-card agreement was already shown.
