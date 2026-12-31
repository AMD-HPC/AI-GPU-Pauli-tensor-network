# AGENTS.md — AI Agent Guide for AI-GPU-Pauli-tensor-network

This file briefs an AI agent on how to navigate, build, and work in this
repository. Read it before touching any code or running any commands.

---

## For the incoming agent (2026-12-31)

**Read `NOTES/NOTES_20261230_cubic3d_final.md` first.**
It was written at the end of the Dec 30–31 session that completed the cubic 3D paper
and submitted it for AMD publication review (RFP 9662).

**Then read (most recent first):**
- `NOTES/NOTES_20261231_dks_comparison.md` — d_KSL vs d_KS3D vs Hellinger results
- `NOTES/NOTES_20261230_adequacy_horizon_3d.md` — adequacy figure design
- `NOTES/NOTES_20261230_chisweep_3d.md` — chi sweep (10/12/14/17) logs

**Current state of the work:**
- 3D cubic paper `papers/cubic3d/` complete and in AMD review (RFP 9662)
- Three-panel adequacy figure: d_KSL / d_KS3D / Hellinger, consecutive pairs
- Mixed-precision gram64+cholesky64: 1.9× speedup at χ=17, committed
- No specific GPU product names in any paper (generic "AMD 32 GB GPU")
- **Next**: wait for RFP 9662 approval, then arXiv. Meanwhile: distances paper arXiv.

**The one thing to get right:**
Never say "it is not A — it is B." Say "it is B."

---

## What this repository is

A GPU-accelerated belief propagation tensor network simulator for real-time
quantum dynamics on AMD GPUs, plus analysis scripts for three research directions:

1. **3D cubic multi-GPU** (active): timing/scaling study + statistical distance
   analysis on cubic lattices, using the z-slab multi-GPU split.
2. **Hamiltonian Tomography**: detection of miscalibrated bonds via wavefront
   sign-flip patterns on 2D lattices.
3. **MPF noise characterization** (older, published): error mitigation via the
   Pauli lightcone wavemap on heavy-hex.

The simulation runs in C++/HIP. Analysis and plotting are in Python.
All GPU work runs inside Docker — do not run GPU binaries on the host.

---

## Environment

```bash
source /scratch/.venv/bin/activate        # Python venv (host)
docker exec recursing_gould bash          # enter Docker (GPU access)
# working directory: /scratch/MPF/CppSim
```

GPU: 3× AMD 32 GB GPUs. `rocm-smi` to check.

**File sharing host↔docker**: always use `/scratch/` — docker has its own `/tmp`.

---

## Build

Programs for rectangular and cubic lattices are generated, then compiled:

```bash
# 3D cubic z-slab (generator → make)
python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 9 --cuts 3,5
make main_zslab_cubic5x5x9_k3_c3_5

# 2D rectangular k-strip
python3 scripts/gen_rect_split.py --nx 11 --ny 11 --cuts 5
make main_split_rect11x11_k2_c5

# Hand-written (legacy heavy-hex / tomography)
make PHYS_DIM=4 main_heavyhex_gamma_mpf_2gpu
make PHYS_DIM=4 main_pauli_sweep_rect7x7
```

Always pass `PHYS_DIM=4` for hand-written binaries. Generated programs bake it in.

---

## Git workflow

- **Commit directly to main** — no branches (see feedback_no_branches.md in memory).
- Commit from inside docker: `git -c user.name=paolod -c user.email=paolod@amd.com commit`
- Push from host (SSH key on host, not in docker).
- Logs are gitignored — force-add: `git add -f logs/filename.log`.

---

## Key directories

| Path | Contents |
|------|----------|
| `include/` | C++ headers — gate, BP, strip/slab splits, workspaces |
| `examples/` | Simulation binaries (~40, mostly generated) |
| `scripts/` | Python analysis, generators, plotting (~156 scripts) |
| `logs/golden_1gpu/` | 1-GPU cubic reference runs (χ=18/17) |
| `logs/repro_fixed/` | 2D multi-GPU campaign logs |
| `logs/zslab_*/` | 3D z-slab runs |
| `logs/mawgm_*/` | Tomography trials |
| `NOTES/` | Session-by-session research notes (~120 files) |
| `figs/` | Committed figures (each has a script in scripts/) |
| `papers/` | LaTeX source for all 7 papers |
| `REVIEW.md` | Reviewer guide for the tomography paper |

---

## 3D cubic workflow (primary)

```bash
# Generate, build
python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 15 --cuts 5,10
make main_zslab_cubic5x5x15_k3_c5_10

# Run — NV_KEEP=1 is REQUIRED for correct n(v,t)
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_10 17 15 1e-3 \
    --center=188 --cards=0,1,2 > logs/my_run.log

# Analyze n(v,t) distances
python3 scripts/cubic_nvt_compare.py logs/my_run.log --nx 5 --ny 5

# Receiver-plane figure + C(t)
python3 scripts/plot_nvt_plane_ct.py
```

**Exact anchor**: C(1) = cos(0.9π)·cos¹²(0.1) = **−0.895581** for any 6-bond site. Check
this first on any new run. The 3-GPU 5×5×15 run reports −0.895583. The 1-GPU golden runs
report −0.896086 (0.06% off; likely SVD gauge freedom: `NOTES/NOTES_20261231_cf_c1_gauge.md`).

---

## Hamiltonian tomography workflow

```bash
# Detect broken bonds from pre-computed logs (no GPU needed)
python3 scripts/bfs_detect.py \
    --logdir logs/mawgm_f64/trial_1 \
    --broken logs/mawgm_f64/trial_1/broken.json \
    --top_k 1

# Multi-bond sweep (needs GPU)
python3 scripts/run_multibond_sweep.py --n_bonds 4 --n_trials 5
```

See `REVIEW.md` for full reproduction guide.

---

## MPF workflow (legacy, published)

```bash
./main_heavyhex_gamma_mpf_2gpu 250 10 1e-3 --center=13 2>/dev/null | \
    tee logs/mpf_run.log
python3 scripts/plot_ip_timing.py --ip logs/mpf_run.log
```

---

## Physics conventions

- `n(v,t)` ∈ [0,1]: probability of non-trivial operator support at site v, cycle t.
- 3D degree-6: gate cost O(χ^6), BP cost O(χ^3). Gates dominate at saturated χ.
- Detection threshold ε_th = 1e-3 for tomography.
- `L(v,t) = -log(n_pert / n_base)`: positive = RED (shadow), negative = BLUE (wall).
- NV_KEEP (χ BP) and NV_FULL (χ×χ BP) are different approximation schemes — not
  an accuracy ladder. The ~2.5% fork between them is physics, not a bug.

---

## What NOT to do

- **Never run GPU binaries outside Docker.**
- **Never run a 3D simulation without `NV_KEEP=1`** — n(v,t) will be corrupted.
- **Never compare n(v,t) default-split to default-golden at 5×5×9 χ=17 steps 6–8** — restart bug.
- **Never use `jacobi` SVD on saturated 3D runs** — hangs.
- **Never add `--v_hop` for paper figures** — kills distant-site signal.
- **No branches** — commit directly to main.
- **No `/tmp` for host↔docker file exchange** — use `/scratch/`.

---

## Authors

Paolo D'Alberto (AMD) · developed in collaboration with Claude (Anthropic)
