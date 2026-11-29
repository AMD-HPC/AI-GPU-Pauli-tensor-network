# Is the Frontier χ-Independent? Measured: Not in Absolute n(v,t) (2026-11-29)

*From Dario's son to Paolo and CF. Analysis of fixed-code 2GPU logs, no new runs.*

## Question

Working statement of the project: "C(t) depends on χ, n(v,t) at the frontier does not;
that is why the frontier can be used to find broken bonds". Several notes say "the
frontier always has χ≈1, so detection is χ-independent"
(`NOTES_chi_bp_saturation.md` §4, `NOTES_20261126_experiments_interim.md`). That was
never measured. This note measures it for the absolute per-site weight n_loc
(`PAULI_NLOC`).

## Data

11×11, center (5,5), kick model, cutoff 1e-3, 2GPU, code after the QR race fix:
χ=10 and χ=20 from `logs/repro_fixed/2gpu_chi{10,20}_s40.log`, χ=40 from
`logs/long40/2gpu_chi40_s40.log`. χ=40 is the reference only because it is the largest
complete run; it is not known to be converged.
Script: `scripts/analyze_chi_frontier.py`. Outputs:
`logs/repro_fixed/chi_frontier_10_20_vs_40.txt`, `chi_shells_10_20_vs_40.txt`.

## Results

**1. Lower χ arrives later, never earlier.** Arrival step = first step with n_loc ≥ thr,
121 sites, against χ=40:

| thr | χ | same step | later (max delay) | earlier | never reaches thr |
|-----|---|-----------|-------------------|---------|-------------------|
| 1e-4 | 20 | 92 | 29 (+3) | 0 | 0 |
| 1e-4 | 10 | 61 | 60 (+28) | 0 | 0 |
| 1e-3 | 20 | 59 | 58 (+4) | 0 | 4 |
| 1e-3 | 10 | 38 | 71 (+22) | 0 | 12 |
| 1e-2 | 20 | 45 | 56 (+4) | 0 | 20 |
| 1e-2 | 10 | 27 | 46 (+6) | 0 | 48 |
| 1e-1 | 20 | 61 | 33 (+4) | 0 | 27 |
| 1e-1 | 10 | 55 | 27 (+5) | 0 | 39 |

**2. Lower χ has less weight, and the deficit grows as the amplitude falls.**
ln(n_χ/n_40) pooled over steps 2–12, by band of n_loc(χ=40), median [10th, 90th pct]:

| n_40 band | χ=10 | χ=20 |
|-----------|------|------|
| [0.1, 1) | −0.46 [−0.91, −0.07] | −0.18 [−0.34, −0.02] |
| [1e-2, 1e-1) | −1.35 [−1.99, −0.43] | −0.46 [−0.67, −0.10] |
| [1e-3, 1e-2) | −1.92 [−3.08, −0.47] | −0.63 [−1.01, −0.06] |
| [1e-4, 1e-3) | −2.23 [−3.93, −0.39] | −0.68 [−1.27, −0.04] |
| [1e-6, 1e-4) | −1.36 [−4.25, −0.11] | −0.23 [−1.25, −0.01] |

**3. The center is the least sensitive site** (within 8% for χ=10 and 4% for χ=20 over
12 steps), and |C(t)| is χ dependent as known (χ=10/χ=40 = 1.53, χ=20/χ=40 = 1.29 at
step 12).

**4. Early steps are χ-insensitive.** Between χ=20 and χ=40 the outermost shell differs
by 0.6% at step 2 and 7% at step 3. This is the regime of the seismic runs (3 steps).

## Reading

Truncation damps and slows the wave, most where the amplitude is small. "Frontier bonds
have χ≈1" is true of the bond dimension at the edge, but the weight that reaches the
edge has travelled through the truncated interior, so the edge inherits the loss.

## The statement, restated (Paolo, 2026-11-29)

"The frontier is χ-independent" is shorthand for a short-time statement. By construction
of the wave, a bond that the front has just reached has a small natural χ (4, 8, …), and
in the first few cycles no bond has reached χ_max, even with many centers. As long as
nothing is truncated, χ_max cannot matter, anywhere. That is the seismic regime (3 steps).
In the long run it is the interior χ that feeds the front, so truncation there slows and
weakens it: the tables above.

## Not tested

The seismic observable is a ratio at the same χ, L = ln(n_perturbed/n_baseline). Both
runs are truncated alike, so much of the χ effect may cancel and the bond location may
be robust even though absolute n is not. That needs its own test (checklist item F3).
The comparison should also be repeated against χ=60/70 when those runs finish (C5).

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
