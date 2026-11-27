# Weekend Experiment Plan — 2026-11-27

## Objective

Systematic comparison of 1GPU vs 2GPU across chi=10..60 to:
1. Measure the chi convergence of n(v,t) and C(t) in each architecture
2. Isolate the pure 2GPU split artifact as a function of chi
3. Extrapolate to chi=70/75 behavior without running unstable simulations

---

## Running Experiments

### Chi sweep (RUNNING — PIDs 3007016/3007017)

Grid: 11×11, center=61 (row5,col5), 40 steps, cutoff=1e-3  
Logs: `logs/chi_sweep/{1gpu,2gpu}_chi{N}_s40.log`

| chi | 1GPU (GPU2) | 2GPU (GPU0+1) | Expected time | Status |
|-----|------------|--------------|---------------|--------|
| 10 | running | running | <1 min | **ACTIVE** |
| 20 | queued | queued | 10 min | queued |
| 30 | queued | queued | 13 min | queued |
| 40 | queued | queued | 22 min | queued |
| 50 | queued | queued | 33 min | queued |
| 60 | queued | queued | 40 min | queued |

Both run sequentially within each GPU set, in parallel across GPU sets.  
Total wall time: ~2 hours (limited by 1GPU chi=60).

---

## Available Reference Data

| Log | Steps | Notes |
|-----|-------|-------|
| `logs/exp2_wavefront/2gpu_chi60_s40.log` | 40 | chi=60 2GPU, NO C(t) |
| `logs/exp_ct70/2gpu_chi70_s40_partial.log` | 14 | chi=70 2GPU, WITH C(t), steps 1-14 valid (steps 9-14 physics broken after Type 2 failure) |

---

## Analysis Plan (after sweep completes)

Script: `scripts/analyze_2gpu_vs_1gpu.py`

### Question 1: Chi convergence
```
D_chi(chi→chi+10, v, t) = n(v,t,chi+10) - n(v,t,chi)
```
For each chi pair (10→20, 20→30, ..., 50→60) within each architecture.  
Expect: |D_chi| decreasing as chi increases → convergence.  
Key: at what chi does D_chi < threshold (e.g. 1e-4)?  
Separately for 1GPU and 2GPU.

### Question 2: Architecture artifact
```
D_arch(chi, v, t) = n_2GPU(v,t,chi) - n_1GPU(v,t,chi)
```
For each chi value (10, 20, 30, 40, 50, 60).  
Expect: D_arch is small (<<D_chi) if 2GPU is faithful.  
Key: does D_arch grow with chi? With time step? With proximity to cut?

### Question 3: C(t) comparison
```
C_1GPU(t, chi) vs C_2GPU(t, chi)
```
For each chi: does C(t) sign pattern hold in 2GPU?  
At what step does the sign break for each chi?  
Extrapolate: predict the breakdown step for chi=70, 75.

### Question 4: Frontier reliability
```
D_arch(row4, 5, t) vs D_arch(row0, 5, t)
```
Near-cut (row4) vs far-from-cut (row0).  
If D_arch is larger near the cut: frontier detection biased for bonds near cut.

### Extrapolation to chi=70/75
Fit D_arch(chi, t) = f(chi) → predict D_arch at chi=70, 75.  
Fit C(t) sign breakdown step vs chi → predict step at which chi=70 fails.  
This gives the "regime of trustworthiness" for the 2GPU architecture.

---

## What We Already Know

1. **C(t) sign = physics validity check.** Wrong sign means gauge is corrupted.  
   The site kick (R_z transverse field) requires correct Vidal gauge from BP.

2. **chi=70 at step 9: catastrophic Type 2 failure** (both GPUs, bp1 delta=177).  
   State corrupted downstream. Even bp-max=200 may not help (fundamental BP instability at the saturation transition).

3. **Spatial asymmetry D(r,c,t)** exists in chi=60 2GPU:  
   - D(row4↔6) ≈ −1.1e-4 at step 1 (downward frontier slightly stronger)  
   - Peak: step 23, max|D| = 1.2e-4 (scrambling phase)  
   - Systematic, not random — from Trotter ordering (Color 3 fires after Color 2)

4. **Trotter coloring breaks C4 by construction** even on 1GPU.  
   The 2GPU split adds a stale-row-5 artifact but the base asymmetry is algorithmic.

5. **chi convergence (1GPU, step 5):**  
   chi=20→40: 6.3% change in sum_n(v,5)  
   chi=40→60: 3.3% change — chi=40 adequate for 5 steps

---

## Key Questions Still Open

1. At what chi does D_arch saturate? (Is chi=20 2GPU already close to chi=20 1GPU?)
2. Does D_arch grow with time steps, or stay bounded?
3. Is the C(t) sign failure step chi-dependent as expected (earlier for higher chi)?
4. Can we extrapolate to predict chi=70/75 behavior without running them?
5. Are there chi values where 2GPU is BETTER than 1GPU for some metric? (Unlikely, but check)

---

## Tools

| Script | Purpose |
|--------|---------|
| `analyze_2gpu_vs_1gpu.py` | Main comparison: D_arch, D_chi, C(t) |
| `analyze_symmetry_2gpu.py` | Spatial D(r,c,t) within 2GPU |
| `analyze_experiments_20261126.py` | Full experiment summary |
