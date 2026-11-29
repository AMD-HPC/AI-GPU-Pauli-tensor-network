# Reproduction Checklist — fixed code (started 2026-11-28 night)

Code: commit 7ac8e36 (QR sign-fix race fixed, per-site `PAULI_NLOC`, fixed 2GPU C(t)).
All runs: 11×11, center=61 (site (5,5)), cutoff 1e-3, unless stated.
Logs: `logs/repro_fixed/`. Status: [ ] to do, [~] running, [x] done, [!] problem.

## A. Wave, 1GPU (GPU2), 40 cycles

- [~] A1  χ=10
- [ ] A2  χ=20
- [ ] A3  χ=30
- [ ] A4  χ=40
- [ ] A5  χ=50
- [ ] A6  χ=60

## B. Wave, 2GPU (GPU0+1), 40 cycles

- [~] B1  χ=10
- [ ] B2  χ=20
- [ ] B3  χ=30
- [ ] B4  χ=40
- [ ] B5  χ=50
- [ ] B6  χ=60
- [ ] B7  χ=70 (2GPU only; 1GPU runs out of memory)

## C. Checks on A and B (analysis, no GPU)

For each χ where both A and B exist:
- [ ] C1  n_loc 2GPU vs 1GPU per site and cycle (`analyze_2gpu_bias.py --state NLOC`):
        per-side medians, residual, largest site difference, lattice maps
- [ ] C2  C(t) 2GPU vs 1GPU, all 40 steps; sign alternation
- [ ] C3  total local weight Σf, 1GPU vs 2GPU
- [ ] C4  run-to-run reproducibility: one repeat of 1GPU χ=20 and χ=40 (bit-identical?)
- [ ] C5  χ convergence of n_loc and C(t) across χ=10…60(70)
- [ ] C6  timing table: seconds per step and 1GPU/2GPU speedup per χ
- [ ] C7  wavefront figure (n_loc maps at selected cycles) and C(t) figure

## D. Second grid

- [ ] D1  7×14 2GPU, χ=60, 5 steps (generator end-to-end check with the fixed code)

## E. Comparison with MI355

Reference: `logs/mi355x_20260519/11x11_chi100_n70_all.log` (Ising main, J=−1, h=−1,
cutoff 1e-11, χ=100, 34 layers). It is a different program and model from A/B, so
site-by-site numbers are not comparable. **Scope to be decided by Paolo:**
- [ ] E1  qualitative: wave phases (diamond, reflection ring, scrambling) and C(t) decay,
        MI355 vs our χ=60 1GPU and χ=70 2GPU; wall-clock comparison
- [ ] E2  (optional) rerun the Ising main on one of our GPUs with the MI355 parameters at
        the largest χ that fits, for a same-model comparison against the MI355 log
- [ ] E3  (optional) make the 2GPU binary run the MI355 model (needs Ising PTMs)

## F. Seismic, 512 qubits (16×32, 1GPU binary on two GPUs)

- [ ] F0  force-rebuild `main_pauli_sweep_rect16x32` with the fix
- [ ] F1  rerun `run_seismic_period6_16x32.sh` for the existing trial(s) (same bond, J)
- [ ] F2  detection result (δlnT, BFS) equals the earlier one; record how much δlnT moved

## G. Seismic, 1024 qubits (32×32, 3-GPU legacy binary)

- [ ] G0  force-rebuild `main_pauli_sweep_2gpu_rect32x32` with the fix
- [ ] G1  rerun `run_seismic_period6_32x32.sh` for trials 1–3
- [ ] G2  detection result equals the earlier one; record how much δlnT moved

## Order

1. A1–A4 and B1–B4 in parallel (about 3.5 h).
2. Seismic window on all three GPUs: F, then G.
3. A5–A6 and B5–B7 (overnight; χ=60 on 1GPU alone is about 5.5 h).
C and E1 are filled in as the runs finish.
