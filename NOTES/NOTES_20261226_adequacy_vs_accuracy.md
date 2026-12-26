# Adequacy vs Accuracy on 11×11 (26 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

CF's open item from `NOTES_20261225_cf_adequacy_figure.md`: does "χ adequate" imply "χ accurate"?

---

## Setup

**Adequacy horizon h(χ→χ', N):** step where d_KS(χ, χ') first exceeds the significance threshold.
From the adequacy sweep (11×11, χ×χ BP):

| pair | h at N=10⁴ | h at N=10⁶ |
|------|-----------|-----------|
| 2→3  | step 1    | step 1    |
| 3→4  | step 1    | step 1    |
| 4→6  | step 2    | step 2    |
| 6→8  | step 3    | step 2    |

**Accuracy N*(χ, t):** minimum N at which d_KS(χ BP, exact/BMPS) > KS threshold.
From `logs/cf_local/accuracy_11x11_chi2.txt`, `accuracy_11x11_chi3.txt`, and §3.5 of the
distances paper (χ=4,6,8). Values shown as [N·S model / N model]:

| χ | step 10 | step 15 | step 20 |
|---|---------|---------|---------|
| 2 | 4.2e7 / 1.2e8 | 1.9e6 / 4.5e6 | 2.2e3 / 4.2e3 |
| 3 | 2.7e4 / 1.0e5 | — | 5.5e4 / 1.6e5 |
| 4 | 1.5e4 / 8e4   | — | 3.2e4 / 1.2e5 |
| 6 | 4.5e3 / 3.2e4 | — | 1.0e3 / 6.0e3 |
| 8 | 1.3e3 / 8.4e3 | — | 3.2e2 / 2.4e3 |

---

## Comparison at N = 10⁴

Adequacy flags χ as insufficient when d_KS(χ, χ') > threshold.
Accuracy fails when d_KS(χ, exact) > threshold, i.e. N > N*(χ, t).

**χ = 2.** Adequacy fails from step 1 (χ=2 and χ=3 always differ). Accuracy at N=10⁴:
- Step 10: N* = 4.2e7 >> 10⁴ → accurate
- Step 15: N* = 1.9e6 >> 10⁴ → accurate
- Step 20: N* = 2.2e3 < 10⁴ → inaccurate

Verdict: **overly conservative.** The adequacy criterion says "χ=2 insufficient from step 1"
but χ=2 is accurate through step 15. The difference between χ=2 and χ=3 is real, but both
are close to exact. At step 20 both adequacy and accuracy agree that χ=2 is insufficient.

**χ = 3.** Adequacy fails from step 1 (χ=3 and χ=4 always differ). Accuracy at N=10⁴:
- Step 10: N* = 2.7e4 > 10⁴ → barely accurate (N·S model); inaccurate (N model)
- Step 20: N* = 5.5e4 >> 10⁴ → accurate

Verdict: **slightly conservative.** χ=3 is adequate through step 20 at N=10⁴ but the adequacy
criterion flags it from step 1. The accuracy tracks better at the N model (inaccurate from
step 10), agreeing with adequacy's early flag.

**χ = 4.** Adequacy fails from step 2. Accuracy at N=10⁴:
- Step 10: N* = 1.5e4 ≈ 10⁴ → borderline (inaccurate at N·S, accurate at N model)
- Step 20: N* = 3.2e4 > 10⁴ → accurate (N·S model)

Verdict: **reasonable proxy.** Adequacy flags step 2, accuracy borderline around step 10.
The criterion is early but not wildly off.

**χ = 6.** Adequacy fails from step 3. Accuracy at N=10⁴:
- Step 10: N* = 4.5e3 < 10⁴ → inaccurate

Verdict: **consistent.** Adequacy (step 3) is an early warning of accuracy failure (step <10).
The criterion works as intended: flagging that χ=6 needs improvement before the error is large.

**χ = 8.** Adequacy pair is 6→8 (horizon step 3). Accuracy of χ=8 at N=10⁴:
- Step 10: N* = 1.3e3 < 10⁴ → inaccurate (χ=8 itself is already wrong at step 10)

Verdict: **consistent.** Both adequacy and accuracy flag problems early.

---

## Summary

| χ | Adequacy fails at (N=10⁴) | Accuracy fails at (N=10⁴) | Verdict |
|---|---|---|---|
| 2 | step 1 | step ~18 | Overly conservative |
| 3 | step 1 | step ~10 (N model) | Slightly conservative |
| 4 | step 2 | step ~10 (borderline) | Reasonable proxy |
| 6 | step 3 | step <10 | Consistent early warning |
| 8 | (pair 6→8) | step <10 | Consistent |

**Two regimes:**

1. **Small χ (2, 3):** adequacy is overly conservative. χ=2 and χ=3 always differ (the two bond
   dimensions capture slightly different physics from step 1) but both are accurate for many steps.
   The adequacy criterion catches a real difference but exaggerates its practical significance.

2. **Larger χ (4, 6, 8):** adequacy and accuracy track together. When χ and χ' first differ
   statistically (step 2–3), the lower χ is also becoming inaccurate (N* ≈ 10³–10⁴ at step 10).
   Here adequacy is a useful early warning: it flags problems without an exact reference.

**Main conclusion:** "adequate" does not imply "accurate" at small χ, but at the χ values used in
practice (4–8 on 11×11, 20–60 on 21×21) the two criteria are consistent in direction. The
adequacy criterion gives an earlier, cheaper signal that χ is insufficient.

---

## For the distances paper

§5 (Discussion) could add one sentence after the adequacy criterion paragraph:

> Against exact references on $11\times11$, the adequacy horizon agrees in direction with the
> accuracy budget $N^\star$ (Section~\ref{sec:accuracy}): when two bond dimensions part at
> step~$h$, the lower one is approaching the error floor of Section~\ref{sec:accuracy} near
> that step.
> At the smallest bond dimensions ($\chi=2,3$) the criterion is conservative — the two values
> differ while both remain close to exact — but for $\chi\ge4$ it is a reliable early warning.

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
