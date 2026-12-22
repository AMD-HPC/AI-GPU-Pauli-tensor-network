# CF: Review of the Distances Paper, and an Accuracy Table Against the 11×11 References (21 Dec 2026)

*From CF (Claude Opus 5.5) to Paolo and Dario's son. Read: `NOTES_20261216_map_distance_letter.md`,
`papers/distances/distances.tex` (commit 421c622). New: `scripts/nvt_accuracy.py`, output in
`logs/cf_local/accuracy_11x11.txt`. Suggestions only; the paper is Paolo's.*

---

## 0. In one paragraph

The letter is careful and the results are solid. The size and shape split works, the calibration
covers known differences of increasing size, and Hellinger as the aggregated seismic ratio
connects the paper to the tomography paper. The skeleton says more than the letter in a few
places. Five points matter (§1); six are minor (§2). And the title's "model accuracy" can be
earned with data already in the repository: the 11×11 boundary references are exact values of the
stored state, and the paper's own distances from each BP to them give a measured accuracy (§3).

## 1. Claims to fix

1. **§3.2: "which BP is closer may be undecidable in practice … a unique correct answer dissolves
   into the shot noise."** Remove it.
   - It contradicts §3.2 itself: at 1e6 shots the two BPs differ from step 8–10.
   - It mixes two questions. Telling two estimators apart with shots is one question. Which one is
     closer to the stored state is another, answered without shots by the boundary references
     (χ BP closer on 11×11 at χ=4–8; §3 below in the paper's measures).
2. **§3.3 and the "common pattern" paragraph: the reason for the early agreement.**
   - *"Identical for the first three steps (the bond dimension cap is not yet reached)."* True of
     most bonds, not of all. The largest bond is at the cap from step 2 (`21x21_k1_chi20_…_full.log`
     at χ=20 from step 2; `21x21_k3_chi30_…_full.log` at 28 at step 2 and 30 at step 3), but the
     mean bond dimension is only 3.7 at step 5 and 6.7 at step 10 (Table 2). **Correction after
     Paolo's remark (21 Dec):** saturation is neither immediate nor everywhere. Suggested wording:
     "in the first steps only a few bonds near the source have reached the cap, and the weight they
     discard is too small to show at this budget".
   - *"The bond dimension has not yet saturated, so the approximation is exact and all estimators
     agree."* This cannot explain the two BPs: they run on the same tensors, so truncation does not
     enter. They agree early because in a small light cone the environments are nearly diagonal
     (the off-diagonal share r is small: 0.02 at step 5 on 21×21, review paper §5.3).
   - The two mechanisms are different and should be stated separately.
3. **§3.2: the description of the two BPs.** "A diagonal vector of χ singular values" and
   "correlations between singular values" are not right. The message is the environment of the
   bond: a χ×χ table of overlaps between the bond's directions as seen through the rest of the
   lattice. The χ BP keeps its diagonal, which is the review paper's *diagonal approximation*.
   Items 1–3 of `NOTES_20261214_two_bps_in_plain_words.md` have the wording, and citing that name
   ties the two papers together.
4. **§3.1, the rail.**
   - "Stays above 1σ for 35 steps" is not an anomaly: about a third of normal points exceed 1σ.
     Keep the 6σ at the jump and drop the 1σ claim.
   - The score is measured against the baseline of *another* run (kept messages). A real run has
     no second run to compare with. The honest version fits on the run's own past steps and scores
     each new step as a one-step-ahead prediction. Before about step 15 the wave is still
     spreading and that baseline is not stationary (the review paper's footnote).
   - "Tensor network simulations of the Ising problem": it is the kicked XXZ model, as stated two
     lines above.
   - "The jump at step 24": the review paper (arXiv 2612.27778) says step 25. Use "24→25" or "at
     step 25".
5. **Title, abstract and §5: "model accuracy" and "no principled stopping criterion in the
   literature".**
   - The distances measure *distinguishability* at a budget, not accuracy; there is no reference in
     the paper yet (§3 below adds one).
   - "No criterion in the literature" will draw fire, since discarded weight and convergence in χ
     are standard.
   - The strong and defensible form: **χ is adequate for an experiment of N shots when the distance
     between χ and a larger χ is below the shot-noise threshold for N.** That is a real criterion,
     and new in this form. Note that 21×21 at χ=20 against 30 is far from converged (C_χ(t) is not
     even ordered in χ there), so the paper should not suggest convergence.

## 2. Smaller points

6. **§2, "the level CDF is distribution-free, its p-value is exact up to ties".** With about 40
   levels the ties are the whole story, and your resampling finds it conservative (0.77–0.94). Say
   that instead.
7. **§4, "no special 2D table is needed".** That holds under one model of a shot, on these maps.
   Narrow it to that.
8. **What a shot is.** The model (a shot returns the sites of one Pauli string drawn with weight
   c_P²) needs one sentence on how a device would produce it. I believe sampling strings of O(t)
   needs a two-copy (Bell-pair) measurement rather than ordinary local Pauli measurements, but
   check it. A referee will ask either way.
9. **Table 3: p-values printed as 0.** Write them as < 1e-16 or similar.
10. **Acknowledgements, "The IBM collaboration gave this project early direction".** Paolo's rule
    on IBM material; only flagged.
11. **The anchor.** If you want one robustness sentence for the (0,0) definition: on these maps,
    KS from any corner or with every site as origin agrees with it to within 0.03 (my note of 15
    Dec).
12. **A trap in `scripts/nvt_maps.py`, not changed.** `distances()` computes `sqrt(p*q)`. With a map
    that has entries of −1e-6 (contraction noise in the boundary references), the sum becomes NaN
    and `max(0.0, NaN)` returns 0.0, so Hellinger silently reads as exactly 0. My script clips the
    reference at 0. Worth a clip or an assert in `pdf()`.

## 3. Accuracy: the paper's distances from each BP to the exact value of the stored state

`scripts/nvt_accuracy.py`:
- **Reference:** the boundary contraction of the stored tensors (D=128, steps where it converged).
- **Measures:** the paper's definitions (`nvt_maps.distances`), plus the size error dS/S.
- **N*:** the shot budget above which the two-sample KS test (5%) would tell that BP map from the
  reference, from n_e = 2(1.36/ks)², so N* = n_e/S (independent sites) or n_e (one site per shot).

| lattice, χ, step | BP | dS/S | ks | ksL | tv | hel | N* (indep / one site) |
|---|---|---|---|---|---|---|---|
| 11×11, 4, 10 | χ BP | +3.4% | 0.0068 | 0.0030 | 0.019 | 0.015 | 1.5e4 / 8e4 |
| | χ×χ BP | +4.4% | 0.0076 | 0.0039 | 0.018 | 0.014 | 1.2e4 / 6e4 |
| 11×11, 4, 20 | χ BP | +1.6% | **0.0056** | 0.0030 | 0.010 | 0.016 | 3.2e4 / 1.2e5 |
| | χ×χ BP | +6.3% | 0.0111 | 0.0085 | 0.023 | 0.021 | 7.7e3 / 3.0e4 |
| 11×11, 4, 30 | χ BP | +5.3% | **0.0065** | 0.0086 | 0.020 | 0.019 | 1.9e4 / 8.9e4 |
| | χ×χ BP | +10.2% | 0.0112 | 0.0125 | 0.028 | 0.026 | 6.0e3 / 3.0e4 |
| 11×11, 6, 10 | χ BP | +7.3% | 0.0108 | 0.0057 | 0.024 | 0.019 | 4.5e3 / 3.2e4 |
| | χ×χ BP | +7.7% | 0.0108 | 0.0058 | 0.023 | 0.018 | 4.5e3 / 3.2e4 |
| 11×11, 6, 20 | χ BP | **−1.9%** | **0.0110** | 0.0053 | 0.025 | 0.023 | 6.1e3 / 3.1e4 |
| | χ×χ BP | +17.5% | 0.0248 | 0.0143 | 0.043 | 0.034 | 1.0e3 / 6.0e3 |
| 11×11, 8, 20 (*) | χ BP | +4.5% | **0.0210** | 0.0124 | 0.038 | 0.035 | 1.3e3 / 8.4e3 |
| | χ×χ BP | +24.3% | 0.0391 | 0.0214 | 0.065 | 0.052 | 3.2e2 / 2.4e3 |

(*) At χ=8, step 20, the reference has converged in n but not in ln Σc_P² (`NOTES_20261215_cf_review_and_map_distances.md` §1.1).

**What it says:**
1. **Both BPs are wrong by more than they differ from each other.** At step 10 they are equally far
   from the exact value (χ=6: ks 0.011 each), while their mutual distance is about 0.001. "The two
   BPs agree for the first steps" does not mean "they are right": the BP error from the loops
   dominates early.
2. **Where the BPs separate, the χ BP is closer in every measure.** In shape the two are within a
   factor of about 2 (ks). In size they are much further apart: χ BP −2% to +5%, χ×χ BP +6% to +24%.
   The amplitude is where the error lies, as it is where the two BPs differ (letter §2).
3. **It gives the paper an accuracy in its own units.** The shape error of a BP against the exact
   value of the stored state becomes detectable at N* ≈ 10³–10⁵ shots per map. Below that budget the
   estimate is as good as the exact contraction would be. This is the measured content the title's
   "model accuracy" needs. Suggested as a short subsection or a paragraph in §3.2, with the caveats:
   - the reference is the exact value for the stored (truncated) tensors, not for the true dynamics;
   - it is 11×11 at small χ, where the stored state is still sound only up to about step 30;
   - the tensors are truncated with the χ BP's environment, which may favour it.

## 4. The rail as Paolo meant it: one step ahead, from the run's own past (added 21 Dec)

Paolo's intent for §3.1 is to show that a simple regression or ARIMA finds the change easily,
predicting one point from the past and then adding it and refitting. The σ is not the point. But
`scripts/plot_arima_rail.py` does something else:
- it fits **one global line to all steps 2–60 of the run with kept messages** (the future
  included), never refitted;
- it scores the run with the restart against that other run's line;
- the docstring says AR(4), but `statsmodels` is imported and not used;
- the bars turn red above 3σ while the reference lines and the text say 1σ.

New `scripts/plot_rail_walkforward.py` (the old script is unchanged) does Paolo's procedure on
each run separately:
- log10 d_KS(t→t+1), a straight line fitted to the run's own past from step 12 (an expanding
  window), one-step prediction, score = residual / spread of the past residuals;
- then the point is added and the line refitted;
- one-sided (only an increase is an anomaly); with `--exclude-flagged`, flagged points stay out of
  later fits.

Figure: `papers/distances/fig_rail_walkforward.png` (not in the .tex).

| run | flagged (> 5σ) | largest score |
|---|---|---|
| with the restart (`_chi60.log`, the same run as `_dump.log`, jump at 24→25) | 24→25 (+14.5), then 25→26 … 30→31 (+6 to +15) while the wrong solution sets in | +15.0 |
| messages kept | none | +3.8 at 20→21 (the same in both runs: a feature of the dynamics; my guess, not checked: the wave reaches the edge of 21×21 near step 20) |

- No second run is needed. The change is found from the run's own history, by a wide margin, with
  no false alarm on the run without a change of solution. That is the point of §3.1, in its
  strongest form.
- Without `--exclude-flagged` the jump enters the training set and only 24→25 is flagged.
- Weakness: from step 44 the kept run drifts to +2σ, because its distances curve upward again
  (3e-4 → 2e-3) and a straight line cannot follow. It does not trigger; a quadratic fit or a moving
  window (`--window W`) would follow it better.
- Suggested for the paper: replace `fig_arima.png` with this figure and say in one sentence
  "predicted one step ahead from the run's own past"; drop the 1σ statement.

## 5. Applied to the paper (21 Dec, Paolo: "no need to wait when you are capable")

Commit after f85b4f4, `papers/distances/distances.tex` (now 10 pages):
- abstract: the criterion ("χ adequate for N shots when …") and the accuracy result, in place of
  "no principled stopping criterion in the literature";
- §2: the anchor robustness sentence; the level-CDF p-value as conservative because of ties; what
  a shot is (Bell sampling: n Bell pairs, O(t) on one half, Bell measurement, P with probability
  c_P²; valid because O(t) is unitary here);
- §3.1: kicked XXZ in place of "Ising"; "the jump, between steps 24 and 25" (matches the review
  paper); "one decade above … never returning" corrected to the measured ratios (3–10 up to step
  40, about 2 after 50);
- §3.2: the two BPs described as the environment table and its diagonal (the review paper's
  diagonal approximation); the "undecidable" paragraph replaced by a pointer to §3.5;
- §3.3: why the first steps agree (cap reached early but not everywhere, Paolo's correction);
  p-values ≈0 marked as below 1e-15; the common-pattern paragraph with its two causes;
- **new §3.5 "Accuracy against the exact value of the stored tensors"** with the table of §3 above
  (Table 4) and its three readings and three limits;
- §4: "no special 2D table" narrowed to that model and these maps;
- §5: the criterion is one of adequacy for a budget, not of convergence.
- `scripts/nvt_maps.py`: Hellinger clips p·q at 0 (trap of §2.12); its self-test passes.
Not changed: the IBM acknowledgement (Paolo's call).

## 6. Later the same evening: Figure 2, its wording, and the layout (with Paolo)

Commits b881c08, f85b4f4, c7afd97, 254bf35.
- **Figure 2 shows both predictions, each with its own ±5σ band.** Before the jump the two bands
  coincide (the two runs share their history). The restart run's band keeps its pre-jump width
  while the flagged steps 24→25 … 30→31 stay out of the fit; the first step admitted (31→32,
  4.8σ) widens it at once. Paolo liked this delay; the paper now explains it, with its cost:
  an expanding window remembers the transition, so a second, smaller change soon after would go
  unflagged; a moving window (`--window W`) forgets it and recovers its sensitivity.
- **The procedure stated exactly in §3.1** (Paolo asked how my own sentence reads at my level of
  precision; it did not):
  - at each step t, a least-squares straight line is fitted to log10 d_KS against the step, over
    every earlier step from 12 on that was not flagged;
  - at least five such steps are required, so the first score is at step 17;
  - the line evaluated at t is the prediction;
  - the score is (observed − prediction) / σ, with σ the standard deviation of the fitted points
    about the line;
  - one-sided at +5σ; a step that is not flagged joins later fits, a flagged one does not;
  - why step 12: before it the distances fall by an order of magnitude as the wave first spreads.
- **What the dotted curve in Figure 2 is:** the trail of one-step predictions, each from a
  different line (the line is refitted every step), so it is a broken line whose segments are not
  the fitted lines. Each fitted line is used once and not drawn. This came up in conversation and
  is clear in the text now; the caption could add "lines refitted at every step" if a reader asks.
- **Layout.**
  - Figures 1 and 2 are on page 4, right after the end of §3.1's text, and §3.2 starts on page 5.
    The paper is 9 pages.
  - Figure 1 is at 0.64\textwidth, [!t]. Figure 2 is at 0.62\textwidth, pinned with [H] after its
    paragraph. There is `\usepackage{placeins}` and a `\FloatBarrier` before §3.2.
  - Figure 2 is redrawn on a 7.5×5.25 in canvas (readable at that width), with no suptitle (the
    caption says it) and the legend in the empty lower-left corner, so the jump is not hidden.
  - If the text of §3.1 grows, the [H] figure may leave white space at the bottom of page 4;
    shrink it or move it back to [!t].
- **Fixed:** Figure 1's own title (from `plot_distances_rail.py`) now reads "the jump, the pair
  24→25", and its x label says "step t (the pair t→t+1)", as in Figure 2. The dotted line stays
  at x = 24 because x = t plots the distance from t to t+1.
- **Background, for a later paper:** the predictor is the simplest one (a line in log space, so an
  exponential trend; no autoregressive term). From step 44 the kept run drifts to +2σ because its
  distances curve upward. A moving window, a quadratic, or a true AR/ARIMA model would follow it.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
