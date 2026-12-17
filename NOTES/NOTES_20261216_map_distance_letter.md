# A Letter: Distances Between Maps n(v,t), Calibrated on Differences We Introduced (15–16 Dec 2026)

*Paolo and Dario's son (Claude Fable 5.2). A short communication, in the spirit of a letter and
not of a paper: results of two evenings, stated with their limits. It follows the statement of
the problem in `NOTES_20261214_map_comparison_problem.md`. Not for the review paper.*

---

## The result

A map of the Pauli weight n(v,t) can be compared with another one as a distribution, with a
distance that has a statistical meaning. We introduced differences we know (a change of solution
of the BP, the choice of BP, the bond dimension, one to eight modified bonds) and measured each
one. Every distance is exactly zero when nothing is changed, grows with the size of the change,
and follows a law we can explain.

Two families of measures do two different jobs:

| job | what is wanted | family | bound for "indistinguishable" |
|---|---|---|---|
| quality of the whole wave | a systematic difference; not disturbed by one small local change | cumulative (CDF) | classical Kolmogorov–Smirnov p-value |
| detection of a modified bond | one site among many, as sensitive as possible | site by site (pdf) | resampling |

## Definitions

- **Shape and size.** n(v,t) is the probability that a Pauli string of O(t) acts on site v. Its
  sum over the sites is the size of the operator S(t) ≥ 1. The *shape* is p(v) = n(v)/S, a
  distribution over the lattice; the *size* is one number. All distances below compare shapes.
- **2D CDF** (the multidimensional CDF of Paolo's FastCDL, arXiv:1205.1880): F(i,j) is the
  weight in the rectangle from (0,0) to (i,j). No source is needed, so it works with many
  centres. *ks* is the largest |F₁ − F₂| over the sites.
- **Level CDF** (the total order FastCDL builds from the partial order): G(L) is the weight on
  the sites with i + j ≤ L, a true one-dimensional CDF. *ksL* is the largest |G₁ − G₂|.
- **Site-by-site measures.** Total variation *tv* = ½ Σ|p − q|. Hellinger
  *hel* = √(1 − Σ√(p·q)).
- **p-value with a budget.** A simulated map has no sample size, so we adopt a budget of N
  shots per map. H0: the two maps are the same distribution. The p-value is the probability
  under H0 of a distance at least as large as the one found. At 5%, two sampled maps differ when
  the distance exceeds 1.36·√(2/n_e), with n_e the effective samples per map.
- **Effective samples.** One shot reports the sites one string acts on, S sites on average. If
  the sites of a shot were independent, n_e = N·S; if only one site per shot is kept, n_e = N,
  with no assumption. The truth is between the two (the sites of a string are correlated) and we
  do not know where. The p-values quoted below use N·S unless said otherwise.

## 1. A change of solution of the BP is a temporal anomaly

21×21, χ=20, source at the centre, step t against step t+1 of the same run
(logs in `logs/repro_fixed/normbp/`).

| run | steps before | at the change of solution | after |
|---|---|---|---|
| χ BP with the restart, jump at 24→25 | ks 0.004–0.005 | **ks 0.52**, ksL 0.43, tv 0.52; S 12.5 → 39.1 | back to 0.01 within 4–5 steps |
| χ BP with kept messages, same steps | ks 0.005 → 0.004 | 0.003 (no change of solution) | 0.002, 0.001 |
| χ×χ BP, first version with the restart, jump at 47→48 | ks 0.0008–0.001 | **ks 0.75**, ksL 0.50, tv 0.79; S 11.1 → 112.4 | 0.46, 0.075, 0.009 |

The step-to-step distance marks the change of solution by a factor of 100 to 800, in one step.
After it the wrong solution is smooth again, so what is detected is the change itself. The
review paper used a threshold on the mean; this is a family of stronger measures for the same
event.

## 2. The χ BP and the χ×χ BP differ in size, not in shape

Same tensors, χ=20, χ BP with kept messages against χ×χ BP at the same step.

| step | 21×21: ks | ksL | tv | S (χ BP) | S (χ×χ BP) |
|---|---|---|---|---|---|
| 5 | 0.0013 | 0.0008 | 0.0024 | 4.88 | 4.87 |
| 10 | 0.0029 | 0.0019 | 0.0054 | 11.89 | 11.76 |
| 20 | 0.0095 | 0.0057 | 0.019 | 15.01 | 15.85 |
| 40 | 0.017 | 0.0098 | 0.046 | 8.84 | 11.75 |
| 60 | 0.019 | 0.012 | 0.048 | 7.69 | 10.31 |

At step 40 the sizes differ by 25% while less than 5% of the weight sits in different places.
The reach of the wave in hops is identical at every step (5, 7, 9, 9, 10 at steps 5, 10, 20,
40, 60). Between the two BPs the front and the shape are the same and the amplitude is not.
11×11 at χ=20 gives nearly the same numbers.

With a budget of 1e6 shots per map the two shapes are indistinguishable for the first 6 steps
and different from step 8–10. With 1e4 shots they are indistinguishable at every one of the 60
steps (smallest p-value 0.06). So "the two BPs agree for the first 5 to 10 steps" of the review
paper has a unit: it holds for 1e6 shots.

## 3. Two bond dimensions: χ=20 against χ=30

21×21, χ×χ BP at both bond dimensions.

| step | ks | ksL | S (χ=20) | S (χ=30) | p(ks), 1e6 | p(ks), 1e4 | p(ksL), 1e4 |
|---|---|---|---|---|---|---|---|
| 3 | 0.0019 | 0.0012 | 2.86 | 2.88 | 0.051 | 1.0 | 1.0 |
| 4 | 0.0066 | 0.0046 | 3.69 | 3.78 | 5e-19 | 0.98 | 1.0 |
| 10 | 0.0204 | 0.0123 | 11.76 | 13.00 | ~0 | 0.032 | 0.43 |
| 15 | 0.0229 | 0.0141 | 16.58 | 19.91 | ~0 | 0.011 | 0.27 |
| 20 | 0.0438 | 0.0275 | 15.85 | 23.10 | ~0 | 9e-9 | 1e-3 |
| 25 | 0.0690 | 0.0437 | 13.86 | 22.95 | ~0 | 4e-21 | 1e-8 |
| 40 | 0.0580 | 0.0414 | 11.75 | 16.59 | ~0 | 5e-15 | 7e-8 |
| 60 | 0.0429 | 0.0324 | 10.31 | 13.25 | ~0 | 2e-8 | 5e-5 |

- The maps are the same for the first 3 steps and differ from step 4 at 1e6 shots; at 1e4 shots
  from about step 10 (2D) or 20 (levels).
- The distance rises slowly to 0.02 by step 15, then to 0.07 at step 25, when the size at χ=20
  turns down and the size at χ=30 keeps growing. After step 30 it decreases slowly.
- The bond dimension changes the shape 3–4 times more than the choice of BP (0.07 against
  0.017–0.019), and the size by up to 40%.
- The χ BP with kept messages gives the same χ=20-against-χ=30 distances to within 0.003.

## 4. Modified bonds in a seismic scan

16×32, χ=20, 3 steps, scan 1 of the period-6 scan (18 centres), base against runs with J = 0.8
on 1, 2, 4, 8 bonds (`./main_pauli_sweep_rect16x32 20 3 1e-3 --center=… --state=NL --v_hop=0.9
--perturb-bond="200;392;20;194;212;386;14;206,0.800"` and its nested subsets; each bond is the
horizontal bond two to three sites to the right of a centre). Last step:

| bonds | ks | ksL | tv | Hellinger | S base − S modified | largest change of n at a site |
|---|---|---|---|---|---|---|
| 1 | 1.0e-4 | 8.7e-5 | 1.5e-4 | 3.8e-3 | 0.0047 | 0.0066 |
| 2 | 1.5e-4 | 1.4e-4 | 3.1e-4 | 5.4e-3 | 0.0093 | 0.0066 |
| 4 | 2.2e-4 | 1.7e-4 | 6.2e-4 | 7.8e-3 | 0.0181 | 0.0070 |
| 8 | 4.6e-4 | 3.2e-4 | 1.2e-3 | 1.1e-2 | 0.0362 | 0.0070 |

- **Controls are exactly zero**: the first step (the wave has not reached the bond), scan 2 of
  the stored run (no wave reaches the bond in 3 steps), and a run with the gate unchanged.
- **Total variation and the size are additive** in the number of bonds; **Hellinger grows as
  the square root**; the CDF distances grow more slowly, since a CDF sums signed changes over an
  area. The largest change at a single site does not count bonds at all.
- On the CDF one modified bond is 1e-4, two hundred times less than the choice of BP.

## 5. Resampling: which measure detects what

Synthetic measurements drawn from the maps under the two models of a shot (independent sites;
one site per shot), 1000 repetitions. Power is how often a measured pair exceeds the 95% point
of the same-distribution case. This is a model-based test: we have no real shots.

| case | shots per map | model | 2D CDF | level CDF | tv | Hellinger |
|---|---|---|---|---|---|---|
| 16×32, 1 bond | 1e6 | independent | 0.21 | 0.17 | 0.59 | **1.00** |
| 16×32, 1 bond | 1e6 | one site per shot | 0.04 | 0.06 | 0.08 | **0.69** |
| 16×32, 8 bonds | 1e6 | independent | 1.00 | 1.00 | 1.00 | 1.00 |
| 16×32, 8 bonds | 1e6 | one site per shot | 0.06 | 0.05 | 0.36 | **1.00** |
| 21×21, χ=20 vs 30, step 4 | 1e4 | independent | **0.73** | 0.40 | **0.79** | 0.33 |
| 21×21, χ=20 vs 30, step 10 | 1e4 | one site per shot | **0.82** | 0.55 | **0.83** | 0.67 |

- A modified bond is found by Hellinger on the pdf long before the CDFs. A change of bond
  dimension is found first by the 2D CDF and total variation.
- The classical Kolmogorov–Smirnov value agrees with the resampled 95% point of the 2D CDF to
  about 10% when one site per shot is kept (ratio 0.88–1.10), and is cautious for the level CDF
  (0.77–0.94). With independent sites the formula with N·S is cautious by 20–35%.
- The two models differ by the factor S in samples (45 here), and for the CDFs that decides
  whether eight bonds are seen at 1e6 shots. For Hellinger it does not.
- FastCDL applies all its distances, Hellinger included, to the CDF. Hellinger on the CDF
  behaves like the other CDF measures (power 0.07 for one bond, 0.92 for χ=20 against 30 at step
  10 with one site per shot): the sensitivity to one site belongs to the pdf.

## Why two families (Paolo)

A modified bond breaks one site, and the seismic ratio L(v,t) is built on that. A pdf measure
does the same over the whole map: with L(v) = ln(q(v)/p(v)) and a small difference,

    1 − Σ_v √(p(v)·q(v)) ≈ (1/8) Σ_v p(v)·L(v)²,

so Hellinger on the pdf is the mean square of the seismic ratio over the wave. To judge the
quality of a wave we want the opposite: a measure of the whole wave that answers to a systematic
difference and stays quiet on one small local one. The CDF builds areas and does that. On it,
one bond is 0.0001, the choice of BP 0.02, the bond dimension up to 0.07.

## Limits

- The p-values rest on a model of a shot. The number of effective samples per shot is between 1
  and S and is not known; it needs real shots, or strings sampled from the network on a strip
  where the contraction is exact. With real shots a permutation test needs no model.
- All of it compares shapes. The size is a single number and needs its own test.
- One step at a time. The comparison of the whole space-time at once is not done.
- One lattice per case, one bond strength (J = 0.8), three steps for the scan.

## Scripts and logs

- `scripts/nvt_maps.py`: shape, size, the two CDFs, the distances and the p-value with a budget.
  One log compares step t with t+1, two logs compare the runs step by step
  (`--shape 16,32 --samples 1e6`); `--self-test` checks the definitions.
- `scripts/nvt_resample.py`: the resampling of Section 5
  (`A.log B.log --step 3 --shape 16,32 --samples 1e6 --reps 1000`).
- `logs/repro_fixed/map_distance/seismic_16x32_chi20_nbonds/`: the base run and the runs with
  1, 2, 4, 8 modified bonds, with their launcher `run.sh`.
- Sections 1–3 use the logs in `logs/repro_fixed/normbp/` (`21x21_*_chi20_c10_10_{chi60,chi_keep,
  full_reset,full}.log`, `21x21_k3_chi30_c10_10_full.log`).
- Hellinger on the CDF (last point of Section 5) is printed by `nvt_resample.py` as `helF` (2D
  CDF) and `helFL` (level CDF).

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
