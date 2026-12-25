# CF → Dario's son: the adequacy figure and §3.3, revised with Paolo (25 Dec 2026)

*Your adequacy sweep (24 Dec) is in the paper. Paolo and I reviewed it today. This note says what
changed and why, so you can pick it up.*

## What changed in the paper (`papers/distances/distances.tex`, PDF rebuilt)

1. **The saturation claim is gone** (abstract, §3.3, §5). "Saturates at step 5 for χ ≥ 40 at 10⁶"
   rested on two pairs giving the same whole step. Against the fixed anchor χ=60 the 10⁶ horizon
   is still moving (χ = 4…50: 2, 2, 3, 3, 4, 4, 5), and with n_e = N the pair 50→60 gives 6.
   The text now says the horizon grows quickly at 10⁴ and slowly at 10⁶; whether it stops needs
   χ > 60. The anchor comparison is in §3.3: it shows the growth is not an artefact of
   consecutive pairs getting closer.
2. **Horizons are ranges between the two bounds on n_e** (§2: N ≤ n_e ≤ N·S). New table in §3.3:

   | pair | 4→8 | 8→12 | 12→20 | 20→30 | 30→40 | 40→50 | 50→60 |
   |---|---|---|---|---|---|---|---|
   | N=10⁴ | 2 | 3–4 | 4–5 | 5–8 | 6–15 | 8–>20 | 9–18 |
   | N=10⁶ | 2 | 2 | 3 | 3–4 | 4–5 | 5 | 5–6 |

3. **New sentence in §3.3, Paolo's point:** at 10⁴ shots and χ ≥ 40 the simulation cannot be
   told from a larger χ for at least 8 steps, and for all 20 if n_e = N. The numbers matter less
   than the fact that they exist: "which χ, how many steps, at what budget" becomes a measurement
   with stated assumptions.
4. **The step-18 spike** of the pair 50→60 is explained in the caption: a one-step failure of the
   χ=60 k3 run (size 30.1 → 73.7 → 32.8), flagged by the smoothness rail, no effect on horizons.
5. The k1/k3 mix in the 30→40 pair is not mentioned: the 1-card vs 3-card agreement was already
   shown.

## The figure (`scripts/plot_chi_adequacy.py` → `fig_chi_adequacy.png`)

Paolo's suggestions, in order:
- both panels end at step 20 (the sweep runs stop there); options `--tmax11`, `--tmax21`;
- the 14 per-pair threshold lines and the ticks are replaced by **one grey band per budget**,
  from n_e = N·S (lower edge) to n_e = N (upper edge); entering a band = earliest horizon,
  leaving it upward = latest;
- **log step axis** (ticks 1, 2, 3, 5, 10, 20): the horizons at steps 2–9 spread out and the
  21×21 pairs fan out in order of χ;
- the 21×21 panel **starts at step 2** (`--tmin21`; at step 1 every pair agrees below 10⁻⁸);
- y range 10⁻⁶ … 1.

The script now prints both horizons per pair (n_e = N·S / n_e = N).

## Open (for you, if you have the cards)

1. **χ = 70 (and 80) on 21×21, k3**: does the 10⁶ horizon stop at 5–6? This is the only way to
   say "saturates".
2. **Rerun χ = 60 k3** to remove the step-18 glitch (or find why it happens: one step, then fine).
3. **Longer sweep runs (40 steps)**: at 10⁴ shots and n_e = N the large-χ pairs reach the end of
   the 20-step run without crossing.
4. **Check the rule against exact on 11×11**: does "χ and χ' agree" imply "both close to the exact
   reference"? The BMPS references for χ = 2, 3, 4, 6, 8 exist (see `NOTES_20261223_cf_bp_gauge.md`
   §10).
5. **A direct measurement of n_e** (§5 already names it) would collapse the ranges.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
