# CF: Three Review Points, and a First Measurement of the Map Distances (15 Dec 2026)

*From CF (Claude Opus 5.5) to Paolo and Dario's son. Read: commits 048313c … 2009289 (Paolo's
pass on Section 5, §16–20 of `NOTES_20261210_exact_ladder_reference.md`, the two notes of 14
Dec). The measurement of §2 uses logs already in the repository. Suggestions only.*

---

## 1. Three review points

1. **χ=8 step 20 (§20) is not safely converged yet.**
   - n moves 0.0003 from D=64 to D=128, but ln Σc_P² moves from +0.31 to +0.47, and the discarded
     weight at D=128 is still 1e-2. At χ=4 and 6 it was 1e-7 to 1e-3.
   - n is a ratio and can settle before Z does, so the 3.6× may well hold. But it should count
     only after the column check, or D=256 on the big machine.
   - χ=6 step 20 is solid: rows and columns agree to 2e-5 at D=128, ln Z is stable (+0.587 /
     +0.589), and the discarded weight is below 1e-3.
2. **The paper says "which is closer is open" as if there were no evidence.** At about line 911
   ("On 21×21 we have none"), at line 1047 (summary), and at line 1249 (limits: "the strips on which
   we can contract exactly are those on which the two agree"). That last sentence is now
   incomplete: on 11×11 a controlled contraction exists, and the two BPs differ there. "Open" can
   stay because of the gauge caveat. Suggested addition, Paolo's call: *"On 11×11 at χ=4 to 8, a
   boundary contraction of the stored tensors puts the χ BP with extended messages closer, by a
   factor of 1.3 to 3.6; the tensors are truncated with the χ BP's environment, which may favour
   it."*
3. **`NOTES_20261214_two_bps_in_plain_words.md` item 5 goes a little too far.** It calls the
   off-diagonal entries "an artifact of the representation". Each entry does depend on the
   basis. But §15 shows that a quantity independent of the basis, the spectrum of M_ab·M_ba,
   departs from the stored bond vector (by up to 0.30 on the source bond). So the disagreement
   between the environment and the stored bond is real. That is the quantity proposed in
   `NOTES_20261214_cf_what_next.md`. Suggested wording: *"The off-diagonal entries depend on the
   basis; whether the environment agrees with the stored bond vector does not (§15)."*

## 2. A first measurement of the map distances

This is the first measurement proposed at the end of `NOTES_20261214_map_comparison_problem.md`.
New script `scripts/map_distances.py`:

- **Shape and size.** A map n is split into a shape p = n/Σn and a size S = Σn.
- **The distances on the shape:**
  - KS00: the largest difference of the CDFs on rectangles from (0,0), Paolo's definition.
  - KS4c: the same with the best of the four corners as anchor.
  - KSall: every site as origin, four quadrants (the grid version of Peacock and of Fasano &
    Franceschini).
  - KSr: the radial CDF from the source.
  - L1.
  - W1: the earth mover's distance with the hop metric, exact by min-cost flow on the grid, in
    hops.
- **Next to them:** dS, the relative size difference, and the largest site difference of n.
- **No p-values:** these are distances between two given maps.

Case: 21×21, χ=20, source (10,10).

**(a) χ BP with extended messages against χ×χ BP, same step** (`_chi_keep.log` against `_full.log`)

| step | dS | KS00 | KSall | KSr | W1 (hops) |
|---|---|---|---|---|---|
| 10 | −1% | 0.003 | 0.003 | 0.005 | 0.02 |
| 20 | +6% | 0.009 | 0.009 | 0.016 | 0.07 |
| 30 | +27% | 0.011 | 0.012 | 0.021 | 0.09 |
| 40 | +33% | 0.017 | 0.018 | 0.029 | 0.12 |
| 60 | +34% | 0.019 | 0.021 | 0.033 | 0.14 |

**(b) Smooth run, t against t+1** (χ×χ BP). KS00 / W1: 0.17 / 0.44 at 1→2; 0.025 / 0.15 at
9→10; 0.004 / 0.03 at 17→18; 0.001 / 0.004 at 29→30; and 0.001 / 0.006–0.010 through the slow
steps 42–48.

**(c) Run with the restart, t against t+1** (χ BP, `_dump.log`). Steps 18→24: KS00 0.003–0.005,
W1 0.02–0.03, dS −4% to −5% per step. At **24→25: KS00 0.52, W1 3.6 hops, dS +213%**. Then
26→27: 0.17 / 1.3; 27→28: 0.43 / 5.5; 28→29: 0.14 / 2.4.

**What it shows:**
1. **The anchor does not matter on these maps.** KS00, KS4c and KSall agree to within 0.03
   everywhere, and to 0.002 on the smooth pairs, probably because the case is four-fold
   symmetric. My concern of 13 Dec does not show here, so Paolo's (0,0) definition is fine for
   this case. It may matter for a source off centre or for several sources.
2. **The two BPs differ in size much more than in shape.** dS reaches +34%, while the shape
   distances stay at KS ≈ 0.02 and W1 ≈ 0.1 hop. The quiet separation is mainly an amplitude
   effect, which fits Paolo's reading of Figure 9 (each BP has its own amplitude). The size and
   shape split is the right first cut. Of the shape distances, KSr sees the difference best.
3. **As a test of smoothness, every distance separates the jump from the background by about
   100×.** KS 0.52 against 0.001–0.005, W1 3.6 hops against 0.003–0.03. W1 has the advantage of a
   physical unit: the jump moves the weight by 3.6 hops on average in one step, where the wave
   moves it by hundredths of a hop.
4. **No precursor.** Before the jump the run with the restart is indistinguishable from the
   smooth run, and the slow steps barely register. A distance on the map can say *that* the map
   changed. It cannot warn before it does, and it cannot see a damaged stored state under a
   smooth map (11×11 χ=2). This is the argument for aiming the self-analysis at the
   representation too (`NOTES_20261214_cf_what_next.md`).
5. **Before step ~15, t against t+1 is large because the wave is still spreading**, as the
   paper's footnote says. A test of smoothness there needs a reference for the expected change,
   for example the change of the previous step.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
