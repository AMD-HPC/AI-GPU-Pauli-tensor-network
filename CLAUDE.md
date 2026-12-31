# CLAUDE.md — AI-GPU-Pauli-tensor-network

## What this project is

A C++/HIP GPU-accelerated belief propagation tensor network simulator for
real-time quantum dynamics in the Heisenberg picture, running on AMD GPUs.
Computes the non-identity Pauli weight n(v,t) — the probability that the evolved
operator has non-trivial support at site v at cycle t — as a space-time observable
for quantum noise characterization, error mitigation, and Hamiltonian tomography.

Covers 2D rectangular and heavy-hex lattices, and (new) 3D cubic lattices.
Multi-GPU via k-strip split (2D) or z-slab split (3D).

**Formerly known as CppSim.**

## Read first

**Always read `NOTES/NOTES_20261230_handoff.md` before starting work.**
Then check for any newer handoff note (sorted by date, take the latest).

## Philosophy: Physics to Compute

Physical observables drive the computational structure, not the other way round.

- n(v,t) is a probability field — BP computes it exactly at frontier sites (χ≈1)
- BP once per full Trotter cycle (after all color classes) = color-order independent
- Multi-GPU split follows the lattice geometry: strips (2D) or slabs (3D)
- Mixed-precision SVD/QR (gram64 + cholesky64) is 2–9× faster and matches FP64

## Environment

```bash
# Python venv (always activate on host)
source /scratch/.venv/bin/activate

# GPU commands: always inside Docker
docker exec recursing_gould bash    # container name on this machine
# or launch fresh: bash /scratch/docker_run.sh

# Working directory: /scratch/MPF/CppSim
```

GPU: 3× AMD 32 GB GPUs. Check with `rocm-smi`.

## Build

Programs for rectangular and cubic lattices are **generated**, then compiled:

```bash
# 3D cubic z-slab (5×5×15, 3 cards, cuts at z=5 and z=9; cuts must be odd)
python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 15 --cuts 5,9
make main_zslab_cubic5x5x15_k3_c5_9

# 2D rectangular k-strip (11×11, 2 cards, cut at row 5)
python3 scripts/gen_rect_split.py --nx 11 --ny 11 --cuts 5
make main_split_rect11x11_k2_c5

# Hand-written binaries (heavy-hex MPF, tomography)
make PHYS_DIM=4 main_heavyhex_gamma_mpf_2gpu
make PHYS_DIM=4 main_pauli_sweep_rect7x7
```

Always pass `PHYS_DIM=4` for hand-written binaries. Generated programs bake it in.

## Running simulations

```bash
# 3D cubic — NV_KEEP=1 is REQUIRED (keeps BP messages across steps)
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_9 17 15 1e-3 \
    --center=188 --cards=0,1,2 > logs/my_run.log

# 2D rectangular
NV_KEEP=1 ./main_split_rect11x11_k2_c5 70 10 1e-3 \
    --center=60 --cards=0,1 > logs/my_run.log

# Mixed-precision (5–9× faster, matches golden to FP32)
NV_KEEP=1 ./main_zslab_cubic5x5x9_k3_c3_5 17 10 1e-3 \
    --svd=gram64 --qr=cholesky64 --cards=0,1,2
```

**NV_KEEP=1** prevents the n(v,t) cold-restart jump (the squared-network bug,
documented in NOTES_nvt_squared_network_finding). Without it, n(v,t) is
unreliable at steps where χ changes; C(t) is unaffected.

## Key log format lines

```
TIME   <step>  gates <s>  ct_bp <s>  total <s>
CHISTAT <step>  min <χ>  mean <χ>  max <χ>
C_NL   <step>  <value>
PAULI_NLOC <step>  <w_0> ... <w_{n_sites-1}>   # flat, z-consecutive for z-slab
```

## Git workflow

- **Commit directly to main** — no branches.
- Commit via docker: `git -c user.name=paolod -c user.email=paolod@amd.com commit`
- Push from host (SSH key is on the host, not in docker).
- Logs are gitignored — force-add with `git add -f logs/filename.log`.
- figs/ and large .hpp data files must also be force-added.
- `/tmp` is NOT shared between host and docker. Use `/scratch/` to pass files.

## 3D cubic: current state (Dec 2026) — COMPLETE

Branch `fix-permute-degree6-cubic3d` merged to main (PR #1, 2026-12-29).
Paper `papers/cubic3d/` submitted for AMD publication review (RFP 9662, 2026-12-30).

- **z-slab split** (`include/zslabs.hpp`): 1→2→3 GPU, validated to FP32 vs golden.
- **Golden 1-GPU set**: `logs/golden_1gpu/` — 5×5×6 χ=18, 5×5×9 χ=17 (see README there).
  CAVEAT: 5×5×9 χ=17 n(v,t) steps 6–8 corrupted (restart bug); use
  `logs/golden_1gpu/bpfix/*_keep.log` or compare C(t) only.
- **Payoff run**: `logs/zslab_5x5x15_k3_chi17_c188.log` — 5×5×15, χ=17, 3 cards, 15 steps.
  Timing only (SVD cutoff 1e-3). For n(v,t) and C(t) use the 1e-10 run, as for χ=10,12,14:
  `logs/zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log`. A 1e-3 cutoff zeroes the weak front sites.
- **Exact anchor**: C(1) = cos(0.9π)·cos¹²(0.1) = **−0.895581** for any 6-bond site.
  The 1-GPU golden runs give −0.896086 (0.06% off; likely SVD gauge freedom, NOTES_20261231_cf_c1_gauge.md).
- **Mixed precision**: `--svd=gram64 --qr=cholesky64` gives 1.9× speedup at χ=17;
  C(t) agrees within 0.05% (step 15: −0.29663 gesvd / −0.29649 gram64). Log: `logs/zslab_5x5x15_k3_chi17_gram64_c188.log`.
- **Figures**: `figs/timing_ct_5x5x15.png`, `figs/nvt_plane_z4_ct.png`,
  `figs/chi_adequacy_3d_ks.png` (three-panel: d_KSL / d_KS3D / Hellinger,
  consecutive pairs χ=10→12→14→17, calibrated at N=10^4 and N=10^6).
- **Adequacy result**: d_KS3D detects 10→12 from t=8, 12→14 and 14→17 from t=9 at N=10^4 (n_e=N).
  Horizons at 10^4 shots: 3–8, 3–9, 4–9 (10→12, 12→14, 14→17), comparable to 2D at
  similar χ. S(t) and C(t) are not converged. χ=17 is the hardware frontier,
  not a converged result.

**What's next:** wait for RFP 9662 approval, then arXiv submission.
Longer term: larger 3D lattices (3×3×9 at χ=30 on 288 GB GPUs), or
the statistical distances paper arXiv submission.

## Key files

| File | Purpose |
|------|---------|
| `include/gate.hpp` | `apply_binary_gate` — hot path, degree-agnostic |
| `include/measures.hpp` | BP, C(t), n(v,t) — shared by all programs |
| `include/strips.hpp` | 2D k-strip multi-GPU split |
| `include/zslabs.hpp` | 3D z-slab multi-GPU split |
| `include/workspace.hpp` | Pre-allocated GPU buffer pool |
| `scripts/gen_cubic_split.py` | 3D program generator |
| `scripts/gen_rect_split.py` | 2D program generator |
| `scripts/cubic_nvt_compare.py` | 3D CDF distances + --rail validation |
| `scripts/map_distances.py` | 2D n(v,t) statistical distances |
| `scripts/nvt_resample.py` | Shot-noise resampling + KS threshold (2D only) |

## Physics context

**n(v,t)**: Non-identity Pauli weight ∈ [0,1]. Exact at frontier (χ≈1).

**χ scaling**: 2D degree-4 sites → gate O(χ^4), BP O(χ^2).
3D degree-6 sites → gate O(χ^6), BP O(χ^3). Gates dominate at saturated χ.

**C(1) = −0.895581** = cos(0.9π)·cos¹²(0.1): exact value for any 6-bond site in the
3D XXZ model (ε=0.1, kick Rx(0.9π)). Use as the correctness anchor for any
new 3D run.

**BP update timing**: messages frozen during Trotter, updated once per full
cycle (after all color classes). Color-order independent by design.

**χ×χ BP vs χ BP**: NV_FULL (χ×χ) and NV_KEEP (χ) are different approximation
schemes, not an accuracy ladder. Each is a valid reference within its scheme.
The 2.5–3% fork between them is real physics, not a bug.

## Papers

| arXiv | Topic |
|-------|-------|
| 2606.30985 | GPU-First 2D TN dynamics |
| 2607.22827 | Heavy-hex MPF |
| 2608.25254 | Pauli lightcone frontier |
| 2611.17555 | Hamiltonian tomography (Red-Blue) |
| 2612.27778 | 2D multi-GPU study (review) |
| — | Statistical distances (in review) |
| — | AAAI QIML 2026 (accepted) |
| — | 3D cubic multi-GPU study (AMD review, RFP 9662) |

## What NOT to do

- **Never run GPU binaries outside Docker** — they fail or corrupt GPU state.
- **Never commit without `NV_KEEP=1`** in a 3D run log — n(v,t) will be corrupted at steps where χ grows.
- **Never add --v_hop for paper figures** — kills distant-site signal, makes MPF degenerate.
- **Never compare n(v,t) default-split to default-golden at steps 6–8 of 5×5×9 χ=17** — that's the restart bug.
- **Never use `jacobi` SVD on saturated 3D runs** — it hangs (gesvdj non-convergence at degree-6).
- **No branches** — commit directly to main.
- **No /tmp for host↔docker** — use /scratch/.

## Collaboration

Paolo D'Alberto (AMD) · developed in active collaboration with Claude (Anthropic)
