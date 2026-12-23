# Distances Paper: Code Audit (22 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

---

## 1. What this codebase is

Paper: **"Statistical Distances for the Pauli Weight: Calibration, Anomaly Detection,
and Model Accuracy"**
File: `papers/distances/distances.tex` (9 pages, build with 4× pdflatex/bibtex)
Status: submitted for AMD author program review (2026-12-21); arXiv next after approval.

The codebase lives entirely in `scripts/` alongside the rest of CppSim. Five scripts
belong to this paper; the others in `scripts/` belong to the review paper (2612.27778).

---

## 2. Script map

```
nvt_maps.py              ← library + CLI tool (the foundation: read, pdf, distances, KS)
  ↑ imported by
  ├── nvt_resample.py    ← resampling power analysis (§4 of the paper)
  ├── nvt_accuracy.py    ← accuracy vs boundary-MPS references (§3.5, CF, 21 Dec)
  ├── plot_distances_rail.py     ← Figure 1: 4-panel step-to-step distances
  └── plot_rail_walkforward.py   ← Figure 2: walk-forward anomaly detector (CF, 21 Dec)

boundary_mps_nvt.py      ← produces the BMPS reference maps consumed by nvt_accuracy.py
                            (uses PyTorch; must dump tensors from a 1-strip run first)

plot_arima_rail.py       ← SUPERSEDED. Old Figure 2 (global in-sample fit, wrong run).
                            Kept for reference. Do not use in the paper.
```

### What each script does

**`nvt_maps.py`** — core library.
- `read_maps(path)` → `(steps, n)` where `n[k]` is the site map at `steps[k]`
- `pdf(n)` → normalised probability `p = n / S`; `size(n)` → `S = Σ n`
- `cdf(p)` → 2D CDF `F(i,j)`; `cdf_levels(p)` → 1D level CDF `G(L)`
- `distances(p, q)` → dict with `ks, ksL, cvm, tv, hel, js` and argmax positions
- `ks_pvalue(D, n_e)`, `ks_threshold(n_e)` — classical KS law
- CLI: one log → step-to-step distances; two logs → same-step comparison; `--self-test`

**`nvt_resample.py`** — `§4` of the paper.
Two models of a shot (independent sites / one site per shot); null and alternative
distributions; power at 95% null threshold; ratio of resampled to classical KS value.
Run from repo root: `python3 scripts/nvt_resample.py A.log B.log --step 3 --shape 16,32 --samples 1e6`

**`nvt_accuracy.py`** — `§3.5` of the paper (CF, 21 Dec).
Distances from each BP map to the boundary-MPS reference (`BMPS` lines in the ref file).
`N*` = budget at which the BP map becomes distinguishable from the exact value of the stored
tensors (independent sites / one site per shot).
Run: `python3 scripts/nvt_accuracy.py --ref BMPS_FILE --D 128 --steps 10,20 --bp A.log --bp B.log`
Reference maps (input, `BMPS` lines): `logs/cf_local/bmps_11x11_chi4_maps.txt`,
`logs/repro_fixed/normbp/bmps_11x11_chi{6,8}_maps.txt`. Output (Table 4): `logs/cf_local/accuracy_11x11.txt`

**`plot_distances_rail.py`** — Figure 1 (4-panel log-scale time series).
Both runs (restart / kept messages) across steps 2–60. Dotted line at t=24.
Hardcoded logs: `logs/repro_fixed/normbp/21x21_k1_chi20_c10_10_chi60.log` (restart)
                `logs/repro_fixed/normbp/21x21_k1_chi20_c10_10_chi_keep.log` (kept)
Run: `python3 scripts/plot_distances_rail.py --out papers/distances/fig_rail.png`

**`plot_rail_walkforward.py`** — Figure 2 (walk-forward anomaly detector, CF, 21 Dec).
For each run separately: expanding window of its own past from step 12, one-step-ahead
prediction, score = residual / σ_past, one-sided +5σ threshold.
Flagged steps excluded from later fits (`--exclude-flagged`).
No second run needed; kept run is shown as a sanity check only.
Result: restart run scores +14.5σ at the jump, never flagged on kept run.
Run: `python3 scripts/plot_rail_walkforward.py --out papers/distances/fig_rail_walkforward.png --exclude-flagged`

**`boundary_mps_nvt.py`** — produces BMPS reference maps.
Requires stored tensors from a 1-strip run (`NV_DUMP_DIR`, `NV_DUMP_STEPS`), PyTorch.
Boundary dimension doubled until convergence; rows and columns give the same answer.
See `NOTES/NOTES_20261213_cf_reply.md §4` for details.

---

## 3. Figures in the paper

| Figure | File | Script |
|--------|------|--------|
| 1 | `papers/distances/fig_rail.png` | `scripts/plot_distances_rail.py` |
| 2 | `papers/distances/fig_rail_walkforward.png` | `scripts/plot_rail_walkforward.py --exclude-flagged` |

Both figures are committed and reproducible from the repo root.

---

## 4. Data

21×21 runs (Figures 1 and 2, §3.1–§3.3):
  `logs/repro_fixed/normbp/21x21_k1_chi20_c10_10_chi60.log`      (restart)
  `logs/repro_fixed/normbp/21x21_k1_chi20_c10_10_chi_keep.log`   (kept messages)
  `logs/repro_fixed/normbp/21x21_k1_chi20_c10_10_chi30_*.log`    (χ=30 for §3.3)

16×32 runs (seismic, §3.4):
  `logs/repro_fixed/normbp/` — period-6 quincunx, 18 centres, bonds 1/2/4/8

11×11 boundary references (§3.5):
  `logs/cf_local/bmps_11x11_chi4_maps.txt` — BMPS reference maps, χ=4, steps 10/20/30 (CF)
  `logs/repro_fixed/normbp/bmps_11x11_chi{6,8}_maps.txt` — χ=6 (steps 10, 20) and χ=8 (step 20) (DS)
  `logs/cf_local/accuracy_11x11.txt` — the resulting table (Table 4), output of `nvt_accuracy.py`

---

## 5. Cleanup done in this session (22 Dec 2026)

1. `nvt_resample.py`: added `sys.path.insert(0, ...)` guard so it can be run from the
   repo root (not just from `scripts/`).

2. `plot_distances_rail.py`: replaced subprocess call to `nvt_maps.py` with direct
   import (`read_maps`, `pdf`, `distances`), consistent with the other scripts.
   The old version parsed stdout text, which was fragile.

3. `papers/distances/fig_arima.png`: removed from git. The old Figure 2 (global
   in-sample regression) is superseded by `fig_rail_walkforward.png` and is no longer
   referenced in the paper.

4. `scripts/plot_arima_rail.py`: docstring updated to say SUPERSEDED. The script is
   kept for reference; do not use it for the paper.

5. `papers/distances/distances.tex`: IBM acknowledgement line removed (Paolo's call).

---

## 6. What a future agent should know

- The two BPs are described as "environment table / diagonal" (the review paper's
  diagonal approximation). Do not revert to "diagonal vector of χ singular values".

- The early agreement of the two BPs (steps 1–5) is explained by nearly-diagonal
  environments in a small light cone (off-diagonal share r ≈ 0.02 at step 5),
  not by truncation. The χ=20 vs χ=30 early agreement is explained separately by the
  cap not yet reached at most bonds (mean χ = 3.7 at step 5, max = 20 from step 2).
  These two causes are stated separately in §3.3.

- §3.5 (accuracy) has three limits: (a) reference is exact for the stored truncated
  tensors, not the true dynamics; (b) small lattice, bond dimension low; (c) tensors
  were truncated with the χ BP's environment, which may favour it.

- The adequacy criterion in §5: "χ adequate for N shots when its map cannot be told
  from that of a larger χ at that budget." This is a criterion of *adequacy for a budget*,
  not of convergence (χ=20 and χ=30 on 21×21 are far from converged).

- `distances.tex~` is an emacs backup file in `papers/distances/`. It is not tracked
  by git. Leave it alone.

- The paper was submitted to the AMD author program on 2026-12-21. After approval,
  submit to arXiv (Paolo submits).
