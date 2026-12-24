# Direction F: The Adequacy Criterion — First Results (24 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

Script: `scripts/plot_chi_adequacy.py`
Figure: `papers/distances/fig_chi_adequacy.png`

---

## Setup

For each consecutive pair (χ, χ'), at every step t:
- compute d_KS between the two n(v,t) shapes (same BP, different bond dimension)
- compute the significance threshold = 1.36 √(2 / (N · S̄(t))) at budget N

The **adequacy horizon** at χ is the first step where d_KS(χ→χ') crosses the threshold:
before it, the two bond dimensions produce maps that are indistinguishable at N shots;
after it, χ' carries real information that χ misses.

Pairs:
- 11×11, χ×χ BP: 2→3, 3→4, 4→6, 6→8 (`logs/cf_local/` and `logs/repro_fixed/normbp/`)
- 21×21, χ BP: 20→30 (`logs/repro_fixed/normbp/`)

---

## Results

| lattice | pair | horizon at N=10⁴ | horizon at N=10⁶ |
|---------|------|-------------------|-------------------|
| 11×11   | 2→3  | step 1 (immediate) | step 1 (immediate) |
| 11×11   | 3→4  | step 1 (immediate) | step 1 (immediate) |
| 11×11   | 4→6  | step 2            | step 2             |
| 11×11   | 6→8  | step 3            | step 2             |
| 21×21   | 20→30| step 5            | step 3             |

---

## What this says

**Two regimes, starkly separated.**

**Small χ on 11×11:** d_KS(2→3) = 0.063 at step 1, d_KS(3→4) similarly large. There is
no window of adequacy. Even at the very first gate application, χ=2 and χ=3 produce
measurably different shapes — the truncation difference is too large to hide at any practical
budget. This is not a failure of the criterion; it is the criterion working correctly. It says:
*on 11×11, χ=2 is never adequate compared to χ=3, at any budget.*

**Large χ on 21×21:** d_KS(20→30) = 0.000 at step 1, 8×10⁻⁵ at step 2, 1.9×10⁻³ at step 3.
The two bond dimensions agree for the first 2 steps (at N=10⁶) or 4 steps (at N=10⁴), then
diverge steadily. The horizon is early: χ=20 and χ=30 on a 21×21 lattice are distinguishable
at 10⁶ shots from step 3. This quantifies what the community suspected but could not measure:
*χ=20 is adequate for a few steps, not for 60.*

**What "adequate" means here.** The adequacy horizon is not a convergence horizon. It says:
"at budget N, a larger χ adds no new visible information through step h." After step h, it does.
The honest statement for the review paper results: on 21×21, χ=20 and χ=30 are equivalent for
a 10⁴-shot experiment up to step 4. Any claim about the dynamics beyond that step carries a
bond-dimension systematic that a 10⁴-shot device cannot resolve — but a 10⁶-shot device can
resolve it from step 3.

---

## For the distances paper

This figure earns direction F as a named result. Suggested §3.3 addition (after the existing
paragraph ending "the two bond dimensions produce distributions that are unambiguously different"):

> At a budget of N shots the first step where this difference becomes visible is the
> **adequacy horizon**: χ is adequate up to that step, and a larger χ is needed after it.
> On 21×21, χ=20 against χ=30 gives horizons of step 3 (at 10⁶ shots) and step 5 (at 10⁴);
> on 11×11, χ=2→3 and χ=3→4 cross the threshold immediately — the small-χ regime has no
> window of adequacy at any budget (Figure~\ref{fig:chi_adequacy}).

---

## Open questions

1. Does the horizon scale predictably? On 11×11, the horizon moves from immediate (χ=2→3) to
   step 3 (χ=6→8) as χ grows. On 21×21 at χ=20→30 it is step 5. A plot of horizon vs χ_lo
   across lattice sizes would show whether there is a universal curve.

2. Does the trust map (direction A) flag the same step as the adequacy horizon? If the
   per-bond non-canonicality rises before the horizon, it is an early warning. If it rises at
   the same step, all three observables (gauge, environment via rank-k, observable) agree.

3. The 21×21 result uses only χ=20 and χ=30. At χ=40 or χ=60, does the horizon move later?
   If not — if adding more χ beyond 30 gives the same horizon as 20→30 — that is convergence
   in the adequacy sense (not in the absolute sense), and it is a strong result.

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
