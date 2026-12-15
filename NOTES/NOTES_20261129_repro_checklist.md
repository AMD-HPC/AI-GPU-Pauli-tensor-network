# Reproduction Checklist — fixed code (started 2026-11-28 night)

Code: commit 7ac8e36 (QR sign-fix race fixed, per-site `PAULI_NLOC`, fixed 2GPU C(t)).
All runs: 11×11, center=61 (site (5,5)), cutoff 1e-3, unless stated.
Logs: `logs/repro_fixed/`. Status: [ ] to do, [~] running, [x] done, [!] problem.

## One page (6 December 2026): what we have, by branch

Each row is one claim, its number, and where the evidence is. The paper and the README
are cut from this table; everything below it is the detail.

| Branch | Claim | Number | Evidence |
|---|---|---|---|
| Performance | Mixed-precision SVD and QR are faster and closer to double | 5–9× per step; matches double | `NOTES_20261202_experiment_list.md` |
| Performance | One node, 1 → 2 → 3 cards, generated programs | 21×11, χ=40, step 32.9 → 19.0 → 13.1 s (1.73×, 2.51×); C(40) equal to 1e-6 | section I |
| Performance | Largest 21×21 on three cards | χ=60 (measured; 61 and 62 do not fit) | `logs/repro_fixed/normbp/*_OOM.log` |
| C(t) | Same answer on 1, 2, 3 cards | 21×11, χ=40, generated programs: 1, 2, 3 strips agree to 3e-6 at every one of 40 steps (8 Dec). With the single-precision routines the layouts differ by 2–7e-4 at χ=10 on 11×11 (the older 0.14% / 0.30%); with the mixed-precision ones by 3e-6: the layout dependence is the routines, not the cut | sections I, J |
| C(t) | Limit | no double reference above χ=50; late C(t) 1–2% at χ=50 (11×11). On 21×21 late C(t) is not converged in χ (step 30: 0.264 … 0.080 for χ=20 … 60, not monotonic) | experiment list; norm-BP notes, addendum |
| n(v,t) | Wave maps equal on 1 and 2 cards; n(centre) ≥ C² holds | to ~1e-4 early, ≤1e-2 late | sections A–C, `NOTES_20261129_ct_nloc_bound.md` |
| n(v,t) | Limit: the norm BP leaves the right solution | 21×21, step 26–45 depending on χ (not monotonic) and source; same in double, with or without cuts | `NOTES_20261205_21x21_two_sources_norm_bp.md` |
| n(v,t) | **Cause found (10 Dec, CF's review):** the norm BP works on the entrywise-squared network, a surrogate of the double layer; exact contractions on strips of 2, 3, 5 rows: the true n never jumps, the squared network goes wrong first, the BP then jumps to it | ladder χ=10: squared network wrong from step 33, BP jumps at 50; true mean changes ≤0.0056/step | `NOTES_20261210_exact_ladder_reference.md` |
| n(v,t) | **Repair:** BP on the double layer, matrix messages (`NV_FULL=1`, default unchanged), warm start, messages kept when a bond changes dimension; check: Bethe ln Z (`NV_LNZ`) near 0 | strips: follows the exact value 80 steps; 21×21 χ=20: no jump in 60 steps (squared: 25–27); hexagonal with hopping 0.2: squared jumps at 69, matrix does not; BP 3.5–5× longer | same note; reply to CF `NOTES_20261210_reply_to_cf.md` |
| n(v,t) | χ BP as an optimization of the χ×χ BP: switch on the fly (`NV_FULL_FROM=N`), also at or after the χ BP's jump; going back to the χ BP fails again; χ×χ BP on streams (`NV_STREAMS=3`) | switch at 20 on 21×21: equal to the χ×χ run to 2e-7; streams: 2.2× (2), 3.0× (3) at χ=20; 11×11: no jump in either BP, maps equal to 0.006 for 10 steps, 25–30% apart in the mean by step 40 | `NOTES_20261210_exact_ladder_reference.md` §5–8 |
| Seismic | 1024 qubits, perturbed bond at rank 1 | score 5.767 (3 cards), 5.943 (2 cards), 5.758 (older program); flat for χ=20–40 | sections G, H5 |
| Seismic | Time for a full trial (two scans, base and perturbed) | 61 s on 3 cards with mixed-precision SVD/QR; 149 s with the default routines; older program about 8.3 min | H6 |
| Seismic | Success rate, 64 random bonds, 1024 qubits, bond with its ZZ rotation removed (the gate of `--perturb-bond`) | rank 1: 81% (52/64); rank 1 or 2: 98% (63/64); one edge bond out of reach | H7 |
| Seismic | The same for a real 20% weaker coupling (both angles × 0.8) | rank 1: 59% (38/64); rank 1 or 2: 78% (50/64); scores 5× smaller | `NOTES_20261207_model_formulation.md` |
| Model | What the kick programs simulate, spelled out and checked | bond gate exp[i(Jε/2)(XX+YY)]·exp[i(J/2)ZZ], kick R_x(0.9π); exact C(2) = 0.827008 vs 0.826859 | `NOTES_20261207_model_formulation.md` |
| Seismic | Same score on 2 and 3 cards, three repeats, χ=20–40 | 5.899 on the unnormalised n(v,t); flat to 0.3% in χ | H6 |

**Open**
- A stopping rule for n(v,t): none tested ("mean chi rising" failed at χ=60).
- Seismic: a tie-break for the rank-2 cases (neighbouring bond); the edge bond out of reach of the period-6 centres.
- Figures; README; paper skeleton.
- Not pushed: commit 562135e.

## Summary of what was done (28–30 November 2026)

Logs: `logs/repro_fixed/`. Timing detail: `NOTES_20261130_timing_and_scaling.md`.
The item-by-item checklist with every number follows below.

### Wave simulation, 11×11, 40 cycles

| item | result |
|------|--------|
| 1GPU, χ=10, 20, 30, 40, 50, 60 | all complete |
| 2GPU, χ=10, 20, 30, 40, 50, 60, 70 | all complete; χ=70 is the first on MI100 |
| Sign of C(t) | correct at every step of every run |
| Bound n(center) ≥ C² and Σn ≥ 1 | holds on every run |
| 1GPU against 2GPU, C(t) | within 0.48% (χ=50), 0.14% or better at the other χ |
| 1GPU against 2GPU, per-site n_loc | within about 1e-4 early, at most 1e-2 late |
| Repeat runs (1GPU χ=10, 20, 40; 2GPU χ=10 and 70) | identical in every printed digit |
| χ convergence of C(t) | χ=60 within 10% of χ=70 for 38 of 40 steps; not monotone in χ |
| The bet | \|C\| rises at steps 17–20 at χ=60; flattens only at χ=70 |
| 7×7 lattice, χ=20, 40, 60 | same onset step as 11×11, stronger bump on the smaller lattice |
| Frontier against χ | absolute n at the edge depends on χ after the first few steps |

### Seismic

| item | result |
|------|--------|
| 16×32 (512 qubits) with the fixed code | bond 200 at rank 1, score 5.859, unchanged |
| 32×32 (1024 qubits), four trials | bond 200 at rank 1, score 5.758, unchanged and identical |
| χ scan, 16×32 (χ=10–40) | bond found at every χ; score within 1.6% |
| χ scan, 32×32 (χ=10–40) | bond found at every χ; within 0.3% for χ≥20 |
| 16×32 without `--v_hop` | bond found, score 5.510 |
| 31×31 (961 qubits) on the generated 2GPU program | bond 194 at rank 1, score 5.741 against 3.302, matching the legacy run |

### Bugs found and fixed

| item | result |
|------|--------|
| QR sign race (`NOTES_20261128_qr_race_fix.md`) | fixed; all runs since are reproducible |
| 2GPU C(t) sign for centers away from the cut (`NOTES_20261129_cut_row_sync_sign.md`) | fixed; 7×14 and off-cut centers correct against 1GPU |
| Generator accepting unequal halves silently | now refuses with a message |

### Timing

| item | result |
|------|--------|
| 1GPU against 2GPU, gates + BP per step | 2GPU 1.65–1.77 times faster at every χ |
| χ=70 step by phase | gates 377 s, C(t) BP 36 s, n(v,t) about 440 s, redundant per-half BP 98 s |
| BP convergence | reached tolerance at every step; the kick helps convergence, the split speeds each sweep |
| Record against the MI355 log at χ=70 | step-by-step table and figure, kept as a record (not front page) |
| Cross-checks on one MI100 | Ising program at χ=50 and 60; kick model with cutoff 1e-11 |
| Three-GPU ball park | a third card buys lattice size (about 15×15 at χ=70), not χ |

### Code, figures and notes

| item | result |
|------|--------|
| New per-step lines in the 2GPU programs | `TIME` (time by phase) and `CHISTAT` (bond dimension carried) |
| 31×31 program, Makefile target, seismic script | generated and run |
| Figures | `ct_repro.png` (C(t) for all χ), `ct_and_time.png` (accuracy and speed), `gate_bp_mi355_chi70.png` (gate and BP time) |
| Notes written | this checklist; `NOTES_20261129_chi_frontier.md`; `NOTES_20261129_cut_row_sync_sign.md`; `NOTES_20261130_timing_and_scaling.md` |
| Old notes corrected | the two that claimed the frontier is χ-independent |

### Not done

- n(v,t) map figures and the final MI355 comparison figure.
- Remove the redundant per-half BP; switch to skip C(t) in seismic runs.
- k-strip generator (32×32, three GPUs): output names, `--v_hop`, unequal halves / middle strip.
- 1GPU 31×31 reference.
- Campaign summary with "then and now" lines for the old results.
- Awaiting Paolo: Makefile `HEADERS` list; whether 2GPU `PAULI_NL` should use the combined total.


## A. Wave, 1GPU (GPU2), 40 cycles

- [x] A1  χ=10  (40 steps, done 00:16)
- [x] A2  χ=20  (40 steps, done 00:44)
- [x] A3  χ=30  (40 steps, done 01:47)
- [x] A4  χ=40  (40 steps, done 03:46)
- [x] A5  χ=50  (40 steps, done 08:57)
- [x] A6  χ=60  (40 steps, done 14:35)

## B. Wave, 2GPU (GPU0+1), 40 cycles

- [x] B1  χ=10  (40 steps, done 00:14)
- [x] B2  χ=20  (40 steps, done 00:31)
- [x] B3  χ=30  (40 steps, done 01:13)
- [x] B4  χ=40  (40 steps, done 02:47)
- [x] B5  χ=50  (40 steps, done 07:00; a 5-minute χ=10 test shared the GPUs around steps 26–28)
- [x] B6  χ=60  (40 steps, done 11:41)
- [x] B7  χ=70  (40 steps, done 19:59; wall time 8.3 h, gates + BP 4.0 h)
        (2GPU only; 1GPU runs out of memory)

## C. Checks on A and B (analysis, no GPU)

For each χ where both A and B exist:
- [ ] C1  n_loc 2GPU vs 1GPU per site and cycle (`analyze_2gpu_bias.py --state NLOC`):
        per-side medians, residual, largest site difference, lattice maps
- [ ] C2  C(t) 2GPU vs 1GPU, all 40 steps; sign alternation
- [ ] C3  total local weight Σf, 1GPU vs 2GPU
- [x] C4  run-to-run reproducibility: one repeat of 1GPU χ=20 and χ=40 (bit-identical?)
        Both repeats are identical to the first runs in every printed digit over 40 cycles.
- [x] C5  χ convergence of C(t) across χ=10…70 (table below; n_loc: `NOTES_20261129_chi_frontier.md`)
- [~] C6  timing table: seconds per step and 1GPU/2GPU speedup per χ (table below; gates/BP split and
        the MI355 comparison wait for the final χ=70 run and the cross-checks, `phase9.sh`, `phase10.sh`)
- [~] C7  wavefront figure (n_loc maps at selected cycles) and C(t) figure
        (C(t): `ct_repro.png`; accuracy + speed sketch: `ct_and_time.png`; n_loc maps to do)
- [ ] C8  bound n_loc(center) ≥ C(t)² and Σ_v n_loc ≥ 1 at every cycle
        (`NOTES_20261129_ct_nloc_bound.md`; printed by `summarize_long40.py`)

- [ ] C9  the plateau of |C(t)| (bet, 2026-11-29). Rule: Paolo wins if, at χ=50, 60 or
        70, |C(t)| has a point of zero derivative after the initial decay; D's son wins
        if it decays strictly at every step. Paolo's explanation: reflection of the wave
        at the lattice edge coming back to the center. Timing supports it: the front
        reaches the edge midpoints at step 6–7 (n_loc ≥ 1e-3) and 10–12 (≥ 1e-2), so the
        echo is due at the center at steps ~12–24; |C| rises at steps 13–21 (χ=10, 20),
        has a shoulder at step 28 (χ=30) and decays slowest at steps 20–24 (χ=40).
        Against: the feature weakens as χ grows.
        Deciding test (cheap, 1GPU): same χ on a smaller and a larger lattice (7×7 and
        15×15, χ=20). A reflection moves with the lattice size; a truncation artifact
        does not.
        Existing size series (Ising main, no kick; `logs/mi355x_20260519/` and
        `logs/NxN_chi050.log`): C(t) has a minimum at layer 7 (0.130) and a maximum at
        layer 9 (0.140), identical for every size 5×5 … 14×14 and for χ=50 and χ=100.
        So in the Ising model the bump exists (zero derivative, also at χ=100) but it
        does not move with the lattice size: not a reflection, not truncation, a local
        oscillation. Only 3×3 and 4×4 show extra, later turning points. A size series
        for the kick model does not exist yet; the test above is still needed there.
        7×7 kick model, 40 steps (2026-11-29): χ=20 rises at steps 14–21 (11×11: 13–20);
        χ=40 never rises, slowest decay at steps 20–24 on both lattices. The feature does
        not move with the lattice size: evidence against the reflection, for truncation.
        15×15 not run (no header). The bet at χ=50–70 is still open.
        7×7 at χ=60 (2026-11-29): rises at steps 17–21, from 0.1704 (step 16) to 0.1814
        (step 21), +6%; on 11×11 at χ=60 the rise is under 1% (0.1743 → 0.1757, steps
        17–20). Same onset step, stronger on the smaller lattice: consistent with a wall
        contribution on top of a χ effect ("both right").
        χ=50 (2026-11-29): no rise, but the shoulder is back and stronger than at χ=40:
        slowest decay −1.0% per step at step 20 (χ=40: about −4% there). And |C| is NOT
        monotone in χ: from step 16 on the χ=50 curve lies above χ=40
        (step 20: 0.155 vs 0.130; step 40: 0.0605 vs 0.0520). 1GPU and 2GPU agree on
        this to 5.6e-4. |C| at step 20 for χ=10…50: 0.331, 0.289, 0.179, 0.130, 0.155.
        χ=60 (2026-11-29): **the bet is settled, Paolo wins.** 2GPU χ=60: |C| rises at
        steps 17–20 (+0.3% per step; minimum 0.1746 at step 16, 0.1757 at step 20), then
        decays again at about 4% per step. The 1GPU χ=60 run (still running) shows the
        same rise. |C| at step 20: 0.176, above χ=50 (0.155) and χ=40 (0.130): the plateau
        near step 20 GROWS with χ from 40 to 60, so it is not a low-χ artifact. What
        remains open is its origin: the 7×7 test says it does not move with the lattice
        size.

### Results so far

| χ | cycles | per-side median (max) | max\|L\| where n_loc > 1e-3 | max \|ΔC\| | note |
|---|--------|------------------------|-------------------------------|-------------|------|
| 10 | 1–14 | ≤ 2e-6 | ≤ 7e-5 | 0 | clean |
| 10 | 15–20 | ≤ 4e-4 | 1e-4 → 6e-4 | 4e-5 | slow drift starts |
| 10 | 21–40 | ≤ 2.1e-3 | 2e-3 … 9e-3 | 3.2e-4 | smooth drift, no jumps; needs the repeat runs (C4) to tell 1GPU/2GPU difference from run-to-run noise |

| 20 | 1–11 | ≤ 9e-6 | ≤ 7e-5 | 1e-6 | clean |
| 20 | 12–17 | ≤ 6e-5 | 2e-4 → 9e-4 | 4.7e-5 | slow drift starts, at the right edge (col 9–10) |
| 20 | 18–40 | ≤ 2.6e-4 | 2e-3 … 1.0e-2 | 5.6e-5 | smooth drift, no jumps; C(t) sign alternates all 40 steps; bound holds (+0.164 at t=1, Σn ≥ 1.244) |
| 30 | 1–16 | ≤ 6e-6 | ≤ 9e-5 | 1e-6 | clean |
| 30 | 17–40 | ≤ 4.1e-4 | 3e-4 … 6.8e-3 | 2.0e-5 | smooth drift, no jumps; sign alternates all 40 steps; bound holds (+0.164 at t=1, Σn ≥ 1.244) |
| 40 | 1–12 | ≤ 1.1e-5 | ≤ 9e-5 | 3e-6 | clean |
| 40 | 13–40 | ≤ 2.8e-4 | 1e-4 … 5.9e-3 | 1.1e-5 | smooth drift, no jumps (the cycle-13 jump of the pre-fix run is gone); sign alternates all 40 steps; bound holds |
| 50 | 1–20 | ≤ 1.3e-4 | ≤ 1.9e-4 | 5e-5 | clean |
| 50 | 21–40 | ≤ 7.5e-4 | 3e-4 … 2.8e-3 | 5.6e-4 (step 27, 0.4% of \|C\|) | smooth drift; sign alternates all 40 steps; bound holds |
| 60 | 1–20 | ≤ 1.7e-4 | ≤ 3.6e-4 | 2.3e-5 | clean; both runs show the rise of \|C\| at steps 17–20 |
| 60 | 21–40 | ≤ 6.8e-4 | 1e-3 … 9.8e-3 (corner (0,0), cycle 25) | 3.7e-5 | smooth drift; sign alternates all 40 steps; bound holds |

Per-cycle tables: `logs/repro_fixed/summary_chi10.txt`, `summary_chi20.txt`, `summary_chi30.txt`, `summary_chi40.txt`, `summary_chi50.txt`, `summary_chi60.txt` (`analyze_pair.sh <chi>` makes them). C(t) figure: `ct_repro.png` (`scripts/plot_ct_repro.py`).

### χ convergence of |C(t)| (2GPU runs, χ=70 as reference)

| χ | within 1% of χ=70 through step | within 5% | within 10% | \|C\| at step 40, ratio to χ=70 |
|---|---|---|---|---|
| 10 | 2 | 4 | 5 | 0.2248, 2.39 |
| 20 | 4 | 6 | 8 | 0.2193, 2.33 |
| 30 | 5 | 8 | 12 | 0.1379, 1.47 |
| 40 | 6 | 15 | 16 | 0.0520, 0.55 |
| 50 | 11 | 15 | 25 | 0.0605, 0.64 |
| 60 | 17 | 21 | 38 | 0.0834, 0.89 |

χ=70: sign correct at all 40 steps; no rise (slowest decay −0.4% per step at step 18);
|C| = 0.170, 0.124, 0.094 at steps 20, 30, 40; bound holds (+0.164 at t=1, Σn ≥ 1.244).
C(t) is not monotone in χ: at step 40 the order is χ=40 < 50 < 60 < 70 < 30 < 20 < 10.
χ=70 is the reference only because it is the largest run.

### Time per step, gates + BP ("t" on the STEP line), mean of steps 26–40

| χ | 1GPU | 2GPU | 1GPU / 2GPU | 40 steps: 1GPU | 40 steps: 2GPU |
|---|------|------|-------------|----------------|----------------|
| 10 | 10.4 s | 6.1 s | 1.71 | 0.10 h | 0.06 h |
| 20 | 49.5 s | 28.0 s | 1.77 | 0.45 h | 0.26 h |
| 30 | 110 s | 62.5 s | 1.75 | 0.97 h | 0.57 h |
| 40 | 180 s | 106 s | 1.69 | 1.58 h | 0.95 h |
| 50 | 293 s | 176 s | 1.66 | 2.53 h | 1.57 h |
| 60 | 510 s | 309 s | 1.65 | 4.33 h | 2.67 h |
| 70 | does not fit | 475 s | | | 4.0 h |

"t" = gates (with cut-row syncs, kick, ghost update) + the per-half diagnostic BP. It does
not include the observables: norm BP and interleaved BP for n(v,t), cross-cut BP for
C(t), the Pauli profile. Wall time with observables, 40 steps: 1GPU χ=50 3.2 h, χ=60
5.6 h; 2GPU χ=50 2.7 h, χ=60 4.7 h, χ=70 8.3 h. The 2GPU programs now print a `TIME`
line (per-phase times) and a `CHISTAT` line (bond dimension carried) for later runs.

- [x] C4b repeat of 1GPU χ=10 and 2GPU χ=10 (40 cycles) to interpret the drift
        Both repeats are identical to the first runs in every printed digit. The code is
        deterministic; the late 1GPU/2GPU drift (up to ~1e-2 in n_loc) is a repeatable
        difference between the split and the unsplit calculation, not run-to-run noise.

## D. Second grid

- [x] D1  7×14 2GPU, χ=60, 5 steps (generator end-to-end check with the fixed code)
        First run: sign error of the 2GPU C(t) for centers away from the cut (magnitudes
        right). Cause and fix: `NOTES_20261129_cut_row_sync_sign.md`. After the rebuild
        (2026-11-29 20:05): C_NL = −0.9137, +0.8269, −0.7478, +0.6117, −0.5005, correct
        sign at all 5 steps (`2gpu_7x14_chi60_s5_syncfix.log`). 11×11 off-cut centers 17
        and 105, χ=20, 20 steps, 2GPU against 1GPU: sign correct at every step, max
        |ΔC| 2e-6, max |L| of n_loc 1.1e-4 and 3.5e-4.
        First `TIME` lines (7×14, χ=60, step 5): gates 36.3 s, per-half diagnostic BP
        9.1 s, interleaved norm BP 21.4 s, C(t) BP across the cut 1.3 s, profile 17.5 s.
        The C(t) BP is the cheap part; the n(v,t) measurement (norm BP + profile) is
        what costs.

## E. Comparison with MI355 (scope set by Paolo, 2026-11-28)

Reference: `logs/mi355x_20260519/11x11_chi100_n70_all.log` (Ising main, J=−1, h=−1,
cutoff 1e-11, χ=100, 34 layers). It is a different program and model from A/B and the
MI355 is no longer available, so nothing is rerun there and site-by-site numbers are not
compared.
- [ ] E1  wall-time comparison (per step and cumulative), MI355 vs our 1GPU and 2GPU
- [~] E2  qualitative C(t): decay of |C(t)|, MI355 vs ours
        (`scripts/plot_ct_vs_mi355.py`, `logs/repro_fixed/ct_vs_mi355.png`; χ=10, 20, 40 so far)
- [~] E3  n(v,t) grid plots showing the evolution, MI355 next to ours. MI355 maps only
        for layers 1–13 (its norm is 1 there; see `NOTES_20261129_mi355_norm_inf.md`)
        (`scripts/plot_mi355_vs_ours.py`, draft with χ=40)

## F. Seismic, 512 qubits (16×32, 1GPU binary on two GPUs)

- [x] F0  force-rebuild `main_pauli_sweep_rect16x32` with the fix (old binaries kept in `bin_prefix_20261128/`)
- [x] F1  rerun `run_seismic_period6_16x32.sh` for the existing trial(s) (same bond, J)
- [x] F2  detection result (δlnT, BFS) equals the earlier one; record how much δlnT moved
        RESULT: unchanged. Bond 200 rank 1, score 5.8592, runner-up bond 201 at 3.5061
        (identical to 4 decimals before and after); BFS declares nothing, as before.
        PAULI_NL new vs old: scan 1 identical in every printed digit; scan 2 differs at a
        few sites by at most 1.8e-6 absolute (2% of a ~1e-4 value).
- [x] F3  χ dependence of the seismic result on 16×32 (bond 200, J=0.8, 3 steps, fixed code):
        bond 200 at rank 1 at every χ. Score (runner-up bond 201): χ=10 5.938 (3.576),
        χ=20 5.847 (3.518), χ=30 5.845 (3.506), χ=40 5.859 (3.506). The score moves by
        1.6% over χ=10…40: the seismic ratio is χ-robust in 3 steps, as the earlier
        32×32 scan suggested, even though max χ reaches the cap at step 3.

## G. Seismic, 1024 qubits (32×32, 3-GPU legacy binary)

- [x] G0  force-rebuild `main_pauli_sweep_2gpu_rect32x32` with the fix
- [x] G1  rerun `run_seismic_period6_32x32.sh` for trials 1–3
- [x] G2  detection result equals the earlier one; record how much δlnT moved
        RESULT: unchanged. Bond 200 rank 1, score 5.7584, runner-up 3.4749, identical to
        4 decimals to the earlier trials. The three new trials are identical to each other
        in every printed PAULI_NL digit. New vs old: scan 2 identical; scan 1 differs at a
        few sites by at most 6e-7 absolute (2.5% of a small value), and the old scan-1 base
        log ends with BP residual 2.0e+03 on GPU0 where the new one has 1.2e+02.
        Wall time per trial about 8.3 minutes (two scans, base and perturbed).
- [x] G3  χ dependence of the 32×32 seismic result (legacy 3-GPU program, bond 200, J=0.8):
        bond 200 at rank 1 at every χ. Score (runner-up 201): χ=10 6.091 (3.666),
        χ=20 5.765 (3.469), χ=30 5.758 (3.475), χ=40 5.773 (3.475). Flat to 0.3% for
        χ=20…40, +6% at χ=10. Fourth χ=30 trial: 5.7584 again.

## Order

1. A1–A4 and B1–B4 in parallel (about 3.5 h).
2. Seismic window on all three GPUs: F, then G.
3. A5–A6 and B5–B7 (overnight; χ=60 on 1GPU alone is about 5.5 h).
C and E are filled in as the runs finish.

## H. Next: 32×32 seismic with the generated 2GPU program (Paolo, 2026-11-29)

Today the 1024-qubit seismic uses the legacy 3-GPU program
(`examples/main_pauli_sweep_2gpu_rect32x32.cpp`, slice BP on GPU2). Goal: the same
experiment with the generator (`gen_rect_2gpu_split.py`), i.e. the code with the proper
wave physics. Checked on 2026-11-29 (`--mem-estimate`, `--dry-run`), three gaps:

- [ ] H1  unequal halves. The generator builds one sub-grid of cut_row+1 rows for both
        GPUs, which is right only for odd NY (11 → 6+6, 7 → 4+4). For NY=32 the cut row
        must be odd (15), so GPU0 has 16 rows and GPU1 needs 17 (rows 15–31). Not
        detected today: `--nx 32 --ny 32` reports a single 16×32 sub-grid.
- [ ] H2  `--v_hop` (lightcone allocation). The seismic scripts use `--v_hop=0.9`; the
        generated program does not have it (it has `--center` lists, `--perturb-bond`,
        `--bp-max`). Without it memory is the limit: estimate 14.5 GB per GPU at χ=30,
        out of memory from χ≈40.
- [ ] H3  names. The generator would write `main_pauli_sweep_2gpu_rect32x32.cpp` and
        `rect_16x32.hpp`, which already exist (legacy 3-GPU program; 16×32 1GPU header).
        Needs an output-name option, or the legacy program renamed.
- [x] H0  31×31 (961 qubits) on the generated 2GPU program (Paolo: "can you do 33×33? or
        31×31"). Equal halves need NY = 4k+3 (the generator now refuses other NY; 33 and
        32 are refused, 31 and 35 work). `main_pauli_sweep_2gpu_rect31x31` (with the
        cut-row sync fix, `TIME`/`CHISTAT` lines, Makefile target),
        `scripts/run_seismic_period6_31x31_2gpu.sh`, graph `data/graphs/rect_31x31.json`.
        RESULT (2026-11-29, χ=30, 3 steps, no `--v_hop`, bond 195 = (6,15)–(6,16), J=0.8):
        - runs: smoke test OK (C_NL −0.9137, +0.8653); each scan about 4.7 min for base
          or perturbed; a full trial 20 min; two trials identical.
        - detection, bond 195: rank 1, score 1.317; runner-up is the neighbouring bond
          194 at 1.223. Correct, with a thin margin.
        - CORRECTION (2026-11-30): bond 195 is NOT the counterpart of bond 200 on 32×32.
          Bond 200 on 16×32/32×32 joins (6,14)–(6,15), two hops from the center at
          (6,12). Bond 195 on 31×31 joins (6,15)–(6,16), exactly midway between the
          centers at (6,12) and (6,18): the weakest position on the lattice. The thin
          margin was my choice of bond, not the code and not the missing `--v_hop`:
          * 16×32 1GPU, χ=30, without `--v_hop`: bond 200 rank 1, score 5.510 (with
            `--v_hop`: 5.845). The lightcone allocation hardly changes the score.
          * 11×11, two centers and a broken bond midway between them, 1GPU and 2GPU:
            same response to 3 digits, and equal to the 31×31 one (n_loc: −0.201 and
            −0.371 at steps 2 and 3; 31×31: −0.201 and −0.374). Single center, bond on
            the cut row: 2GPU == 1GPU to 4 digits (`logs/repro_fixed/perturb_check/`).
          * **31×31 with bond 194 = (6,14)–(6,15), the true counterpart: rank 1, score
            5.741, runner-up 3.302** (legacy 3-GPU 32×32: 5.758 and 3.475)
            (`seismic_31x31_2gpu_bond194/`). The generated 2GPU program reproduces the
            legacy detection, and it also found the bond in the hardest position.
        - the C(t) BP across the cut does not converge with 36 centers (200 iterations,
          delta 3.7e+03 at step 3) and the per-half diagnostic BP takes 112 s of the
          217 s step: for seismic runs both should be switched off (C(t) is not used).
        - A 1GPU 31×31 reference is not built yet.
- [ ] H4  validation: same bond 200, J=0.8, two period-6 scans; compare PAULI_NL site by
        site and the detection with the legacy 3-GPU logs (`logs/repro_fixed/seismic_32x32/`)
        and with a 1GPU 32×32 run where it fits (χ ≤ 31 by the estimate).

- [x] H5  DONE 2026-12-06 with the strip generator (`gen_rect_split.py`), which closes H1–H4:
        `--v_hop` added to `include/strips.hpp` (cones counted on the whole lattice, so they
        cross the cuts; stubs get the allocation of the bond they stand for; C(t) is switched
        off with `--v_hop`). Programs `main_split_rect32x32_k3_c11_21` (strips of 12, 11, 11
        rows) and `main_split_rect32x32_k2_c15`; script `scripts/run_seismic_period6_32x32_split.sh`
        (`CUTS=11_21` or `CUTS=15`). Bond 200, J=0.8, chi=30, 3 steps, `--v_hop=0.9`, n(v,t) only,
        default SVD/QR. Logs `logs/repro_fixed/seismic_32x32_split/`.
        | program | rank of bond 200 | score | runner-up (201) | one scan run |
        |---|---|---|---|---|
        | older 3-card program | 1 | 5.758 | 3.475 | about 2 min |
        | strips, 3 cards (cuts 11, 21) | 1 | 5.767 | 3.474 | 35–40 s |
        | strips, 2 cards (cut 15) | 1 | 5.943 | 3.552 | 48–51 s |
        About half of the bonds are allocated (3 strips: 390/756, 379/725, 362/693). Step 3
        is the whole cost (gates 29 s on 3 cards, 40 s on 2). The detection reads PAULI_NL
        (the share, normalised per strip), so the score depends a little on the layout (3%
        between 2 and 3 strips); not checked with PAULI_NLOC.
        Checks of `--v_hop` on 11×11, chi=10 (`logs/repro_fixed/vhop/`): without the option the
        output is unchanged (2 strips identical; 3 strips n(v,t) identical, C(t) BP differs in
        the 7th digit at step 6, not checked against run-to-run rounding of the old binary);
        a cone covering the lattice gives identical n(v,t); 3 centres with cones across the
        cuts: 2 strips == 3 strips to 5e-7; against no cone the largest difference is 4e-3 at
        a site outside the cone.
        Generator: takes the PTM table name from an existing header (the 16×32 table is
        spelled RECT_16x32). Do not use `--force` for 32×32 cut 15: it overwrites the tracked
        16×32 / 17×32 graph and table of the older programs.

- [x] H6  Seismic 32×32 on strips, speed and repeats (2026-12-06 evening; bond 200, J=0.8,
        3 steps; logs `logs/repro_fixed/seismic_32x32_split/`, speed runs in `speed/`).
        A trial = two scans, each base and perturbed (four runs).
        | layout, options | step 3 gates | one 36-centre run | full trial | score (share) | score (n_loc) |
        |---|---|---|---|---|---|
        | older 3-card program, `--v_hop` | | about 2 min | about 8.3 min | 5.758 | not printed |
        | 3 strips, no lightcone | 40.4 s | 54.8 s | 215 s | 5.381 | 5.787 |
        | 2 strips, `--v_hop=0.9` | 39.7 s | 50.4 s | 200 s | 5.943 | 5.899 |
        | 3 strips, `--v_hop=0.9` | 28.9 s | 36.9 s | 149 s | 5.767 | 5.899 |
        | 2 strips, `--v_hop`, gram64 + cholesky64 | 8.6 s | 18.8 s | 75 s | 5.943 | 5.899 |
        | 3 strips, `--v_hop`, gram64 + cholesky64 | 6.2 s | 14.0 s | 61 s | 5.767 | 5.899 |
        | the same with 2 lanes per card | 5.4 s | 13.7 s | 61 s | 5.767 | 5.899 |
        - Mixed-precision SVD/QR: gates of step 3 4.7× faster, whole trial 2.4× (3 strips);
          scores unchanged to 4 decimals. With it the BP and the start-up are about half of
          a run, so lanes add nothing here.
        - Lightcone: 1.5× on the run; the score without it is lower (as on 16×32).
        - Detection on `PAULI_NLOC` (`detect_delta_logT.py --state NLOC`, new option): 2 and 3
          strips give the same score, 5.8989 (runner-up 3.7277). The 3% difference on the
          share was the per-strip normalisation.
        - Repeats: trials 1–3 on 3 strips give 5.7669 / 3.4739 each; n(v,t) lines identical.
        - χ scan, 3 strips (share / n_loc; one run): χ=10 5.646 / 6.014, 16–18 s; χ=20
          5.758 / 5.914, 31–34 s; χ=30 5.767 / 5.899, 35–40 s; χ=40 5.774 / 5.897, 37–40 s.
          Flat to 0.3% for χ=20–40; time saturates because bonds do not pass ~30 in 3 steps.

- [x] H7  Seismic success rate, 32×32, 3 strips, 64 random bonds (seed 20261206), J=0.8,
        χ=30, `--v_hop=0.9`, default SVD/QR, detection on the share
        (`scripts/run_seismic_survey_32x32_split.sh`; `survey_k3_chi30/summary.txt`):
        true bond at rank 1 for 52 of 64 (81%); at rank 1 or 2 for 63 of 64 (98%).
        The 11 rank-2 cases lose to a neighbouring bond by 3% to 25% of the score. One bond gives no signal: 1311 = (9,31)–(10,31), on the right
        edge, 4 hops from the nearest centre. 16×32 (13 Nov): 81% at rank 1, 94% after
        the second pass.
        Rerun with `--svd=gram64 --qr=cholesky64` (`survey_k3_chi30_mixed/`, 33 min for the
        64 bonds, 31 s per bond): on the share the result is the same bond for bond
        (52 at rank 1, 11 at rank 2, same scores). On `PAULI_NLOC`: 39 at rank 1, 24 at
        rank 2, bond 1311 no signal. The extra rank-2 cases are near ties with a
        neighbouring bond (scores within about 1%). So the share is the better measure for
        naming the bond; n_loc is the one that does not depend on the layout. Both put
        the true bond in the first two for 63 of 64.

## I. One node, 1 → 2 → 3 cards, same problem (2026-12-06 night)

21×11, χ=40, 40 steps, centre 116, C(t) only, `--svd=gram64 --qr=cholesky64 --streams=1`.
Mean of steps 26–40 (`logs/repro_fixed/kstrip/21x11_k*_chi40_mixed_lanes1_ct*.log`):

| cards | gates | C(t) BP | step | speed-up | C(40) |
|---|---|---|---|---|---|
| 1, one strip (`main_split_rect21x11_k1`, 8 Dec) | 27.7 s | 5.2 s | 32.9 s | 1 | +0.052785 |
| 1, three strips on one card (`--cards=0,0,0`) | 29.5 s | 6.3 s | 35.9 s | 0.92 | +0.052784 |
| 2 (cut 11) | 16.0 s | 2.9 s | 19.0 s | 1.73 | +0.052784 |
| 3 (cuts 7, 13) | 11.1 s | 2.0 s | 13.1 s | 2.51 | +0.052784 |

The reference is the one-strip program (generator without `--cuts`, 8 Dec); speed-ups are
against it. Against three strips on one card they were 1.89 and 2.73. With 2 lanes per card (4 Dec): 2 cards 16.0 s, 3 cards 10.4 s.

## J. Layout dependence of C(t) is the single-precision routines, not the cut (2026-12-08)

Largest |ΔC| over 40 steps against one strip (one-strip programs from the generator,
`gen_rect_split.py` without `--cuts`). Logs `logs/repro_fixed/kstrip/layout11/` and
`logs/repro_fixed/kstrip/21x11_k{1,2,3}_chi{10,20,30,40}_mixed_lanes1_ct.log`.

| 11×11, χ=10 | k=2 cut 3 | k=2 cut 5 | k=2 cut 7 | k=3 cuts 3, 7 |
|---|---|---|---|---|
| library routines (gesvd, Householder, FP32) | 1.9e-4 | 3.2e-4 | 5.4e-4 | 7.0e-4 |
| mixed precision (gram64, cholesky64) | 3e-6 | 3e-6 | 2e-6 | 3e-6 |

One strip, library against mixed-precision routines: 2.4e-3.

| 21×11, mixed precision | χ=10 | χ=20 | χ=30 | χ=40 |
|---|---|---|---|---|
| 1 vs 2 strips | 4e-6 | 3.9e-5 | 1.2e-5 | 3e-6 |
| 1 vs 3 strips | 5e-6 | 1e-6 | 6e-6 | 2e-6 |

- The first row reproduces the numbers of 4 Dec (0.08–0.30% against the older one-card
  program) exactly, so those were a property of the routines, not of that program.
- I had written in the paper (8 Dec, for about an hour) that the layouts differ at small χ
  because of the truncation at the cut. The runs above show that is wrong: with the
  mixed-precision routines the layouts agree at every χ, χ=10 included.

- [x] H8  Seismic timing figure (2026-12-08): one run of scan 1 (36 sources, 3 steps) at
        χ = 10, 20, 30, 40 for eight configurations; sum of the three `TIME` totals, seconds.
        Logs `logs/repro_fixed/seismic_32x32_split/timing/`, figure
        `seismic_time_by_layout.png` (`scripts/plot_seismic_timing.py`).
        | configuration | χ=10 | 20 | 30 | 40 |
        |---|---|---|---|---|
        | 1 card, light cone, library | 36.4 | 78.7 | 91.0 | 94.1 |
        | 2 cards, light cone, library | 21.2 | 43.5 | 50.1 | 52.4 |
        | 3 cards, light cone, library | 16.9 | 31.9 | 36.0 | 38.0 |
        | 3 cards, no light cone, library | 28.6 | 46.1 | 52.8 | 53.7 |
        | 1 card, light cone, mixed | 18.9 | 25.2 | 29.2 | 32.6 |
        | 2 cards, light cone, mixed | 12.9 | 15.2 | 18.1 | 20.6 |
        | 3 cards, light cone, mixed | 9.7 | 12.3 | 13.9 | 15.3 |
        | 3 cards, no light cone, mixed | 17.5 | 20.3 | 22.1 | 23.9 |
        One card is the one-strip program `main_split_rect32x32_k1`. At χ=30, mixed: 29.2 →
        18.1 → 13.9 s on 1, 2, 3 cards (1.6×, 2.1×).

## K. Test system and placement of the cards (15 Dec 2026, reviewer's request)

Author-program review (E. Groenke, 15 Dec): the paper should give the test system and say
whether the PCIe placement of the cards relative to the two sockets matters, since the scaling
compares one, two and three cards. Paolo: do NOT name the server model in the paper.

**System (read from the node):** two-socket server, 2 × AMD EPYC 7F52 (16 cores each, 64
threads), 512 GB; 3 × AMD Instinct MI100 (32 GB) as PCIe cards, each on PCIe Gen4 ×16 (16 GT/s,
width 16); card 0 on socket 0 (NUMA node 0), cards 1 and 2 on socket 1; links between cards
PCIe only (`rocm-smi --showtopo`), no Infinity Fabric bridge; Ubuntu 24.04, kernel 6.8, ROCm
7.0.0 (HIP 7.0.51831, AMD clang 20), in a container.

**What crosses a cut** (`include/strips.hpp`, direct card-to-card `hipMemcpyPeer`): the site
tensors of the cut row twice per step (down after colours 0–2, back up after colour 3) with the
bond vectors of its bonds, and the messages of the cut bonds after every BP round. 21×11 at
χ=40: 11 tensors of 41 MB, about 0.9 GB per step per cut.

**Paper's scaling runs** (`kstrip/21x11_k{1,2,3}_chi40_mixed_lanes1_ct.log`): one card = card 0;
two cards = cards 0 and 1, one on each socket; three cards = 0, 1, 2.

**Placement test, two cards, 21×11, χ=40, 40 steps, C(t) only, mean of steps 26–40**
(`kstrip/21x11_k2_chi40_cards*.log`, same build, same evening):

| pair | sockets | gates | C(t) BP | step | C(40) |
|---|---|---|---|---|---|
| 0, 1 (paper's run, 8 Dec) | different | 16.00 | 2.93 | 18.99 | +0.052784 |
| 0, 1 | different | 15.96 | 2.93 | 18.93 | +0.052784 |
| 0, 1 (repeat) | different | 15.81 | 2.93 | 18.77 | +0.052784 |
| 0, 2 | different | 15.96 | 2.93 | 18.93 | +0.052784 |
| 1, 2 | same | 15.97 | 2.94 | 18.94 | +0.052784 |
| 1, 2 (repeat) | same | 16.05 | 2.93 | 19.02 | +0.052784 |

Run-to-run spread of the same pair 0.1–0.2 s (1%); across sockets 18.77–18.93 s, same socket
18.94–19.02 s: no measurable difference. The file `21x11_k2_chi40_cards01_two_sockets.log`
(first attempt) is NOT usable: another job shared card 0 from step 31.

## Status board (2026-11-29, 23:55 UTC) — done / running / to do

*Update 2026-11-30 05:50 UTC: per-phase timing, BP convergence, the step-by-step record
and the 3-GPU estimate are in `NOTES_20261130_timing_and_scaling.md`. Final χ=70 run at
step 38 of 40; last cross-check and the no-`--v_hop` seismic test still to run.*

**Done**
- A1–A6, B1–B7: 1GPU χ=10–60 and 2GPU χ=10–70, 11×11, 40 cycles. Sign of C(t) correct at
  every step of every run; bound holds; 1GPU/2GPU C(t) within 0.5% (χ=50) and 0.14% or
  better elsewhere; n_loc within ~1e-4 early and ≤ 1e-2 late.
- C1–C5, C8, C4, C4b: per-χ analyses, repeats identical digit for digit, χ convergence table.
- C9: the bet (|C| rises at steps 17–20 at χ=60, not at χ=70); 7×7 at χ=20, 40, 60.
- D1: 7×14, with the cut-row sync sign bug found and fixed (`NOTES_20261129_cut_row_sync_sign.md`).
- F0–F3, G0–G3: seismic 16×32 and 32×32 unchanged with the fixed code; χ scans flat.
- H0: 31×31 (961 qubits) seismic on the generated 2GPU program: runs, two identical
  trials, bond 195 at rank 1, thin margin (1.317 vs 1.223).
- Frontier vs χ (`NOTES_20261129_chi_frontier.md`); figures `ct_repro.png`, `ct_and_time.png`.

**Running (overnight)**
- `phase9.sh`: final 2GPU χ=70, 40 steps, rebuilt binary, `TIME`/`CHISTAT` lines (GPU0+1).
- `phase10.sh` on GPU2: Ising program on one MI100 at χ=50 (done: 1.39 h for 36 layers,
  MI355 log 1.02 h; steady-state gates 169 s vs 154 s), χ=60 (running), then the kick
  model 1GPU at χ=50 with cutoff 1e-11.
- `phase11.sh` on GPU2 after that: 16×32 seismic, χ=30, without `--v_hop`.

**To do**
- C6/E1: timing comparison with MI355, gates and BP separated (steps 1–16 already like
  for like: our gates 0.73 h vs 0.39 h; C(t) BP 0.04 h vs 0.05 h; ours carries more bond
  dimension early, χ min 22 / mean 67 at step 16 where MI355 still has bonds at 1).
  Our C(t) BP converged at every step of the χ=50, 60, 70 runs (max 143, 46, 51
  iterations, limit 200).
- C7/E2/E3: final figures (n_loc maps, MI355 comparison, speed panel with gates/BP split).
- 2GPU step: drop the per-half diagnostic BP; option to skip C(t) for seismic runs
  (with 36 centers the C(t) BP does not converge and is not used).
- H1–H4: 32×32 on the generated program (output names, `--v_hop`, unequal halves, validation);
  1GPU 31×31 reference; explain the thin 31×31 margin (phase 11 is the first test).
- Campaign summary note and "then and now" lines for the old results.
- Awaiting Paolo: Makefile `HEADERS` list; whether 2GPU `PAULI_NL` should use the combined total.

## Queue after phase 1 (`logs/repro_fixed/phase23.sh`, status in `phase23.status`)

Started 2026-11-29 02:40 UTC; it waits for phase 1 and then runs without supervision.
- Seismic: 16×32 trial 1 (bond 200, J=0.8), then 32×32 trials 1–3 (bond 200, J=0.8),
  new logs in `logs/repro_fixed/seismic_16x32/`, `seismic_32x32/`; earlier seismic logs
  are untouched. "Before" detection results from the earlier logs:
  `logs/repro_fixed/seismic_before/` (16×32: bond 200 rank 1, score 5.859, runner-up
  3.506; 32×32 trial 2: bond 200 rank 1, score 5.758, runner-up 3.475; BFS on 16×32
  declares nothing, as before).
- GPU2: repeats of 1GPU χ=10 and χ=20 (C4, C4b); 7×7 χ=20 and χ=40, 40 steps (C9,
  smaller lattice only: a 15×15 header does not exist yet); χ=50; χ=60; repeat of χ=40.
- GPU0+1: repeat of 2GPU χ=10 (C4b); 7×14 χ=60 5 steps (D1); χ=50; χ=60; χ=70.
- Note for F3: in the earlier seismic logs max χ reaches χ_max at step 3 (40 on 16×32,
  30 on 32×32), so some bonds are truncated in the last seismic step. An earlier χ scan
  on 32×32 (single center, χ=10…40, `logs/seismic_32x32/chi_scan`) gave δlnT 2.40, 2.38,
  2.40, 2.41: the ratio was flat in χ there. To be repeated with the fixed binary.
