# AI-GPU-Pauli-tensor-network (agp-tns)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

AI-assisted, GPU-direct tensor network simulator for real-time quantum dynamics
on AMD GPUs, using the Pauli transfer matrix (PTM) basis throughout.
Implements operator evolution in the Heisenberg picture with belief propagation (BP)
on the Bethe lattice, designed on the philosophy of Physics to Compute.

*Formerly known as CppSim.*

![Pauli weight n(v,t) spreading — 4×4 to 11×11](logs/wavefront_scaling.gif)

*Non-identity Pauli weight n(v,t) spreading outward from the center site across
four lattice sizes (4×4 → 7×7 → 10×10 → 11×11), simulated on AMD GPUs.
Color encodes log₁₀ n(v,t); white = below threshold. The wavefront is the leading
edge of quantum entanglement propagation.*

## Why n(v,t)?

The non-identity Pauli weight $n(v,t)$ is the central observable of this repository.
The choice is not arbitrary — it is the **only computationally tractable observable
for large quantum lattices** in any dimension.

**Global observables** such as the autocorrelation $C(t) = \langle Z_c(t) Z_c(0) \rangle$
require contracting the full tensor network — a cost of O(χ^(2×degree)) per site.
In 2D (degree 4): O(χ^8). In 3D (degree 6): O(χ^12). At χ=50 this is intractable.

**Local observables** such as $n(v,t) = \sum_{P: P_v \neq I} c_P(t)^2$ are computed
via belief propagation as a product of incoming messages — cost O(χ^degree) per site.
In 2D: O(χ^4). In 3D: O(χ^6). Both tractable at useful χ.

The wavefront propagates locally, correlations are local, and detection is local
(frontier crossing at each site). $n(v,t)$ is the natural observable for quantum
lattices precisely because it respects the locality that makes belief propagation
feasible and accurate.

**Two inferences from one measurement:**
- **Noise characterization** (MPF papers): known Hamiltonian → infer noise γ from n(v,t)
- **Hamiltonian tomography** (this paper): known noise baseline → infer δJ from n(v,t)

Both use the same circuits, the same hardware protocol, and the same observable.
In 3D, $n(v,t)$ via local BP contraction is not just the best path — it is the
only computationally tractable path to error mitigation and fault detection
at any useful bond dimension.

## Papers

| Paper | Directory | arXiv |
|-------|-----------|-------|
| GPU-First Heisenberg-Picture TN Dynamics | `papers/ising_lightcone/` | [![arXiv](https://img.shields.io/badge/arXiv-2606.30985-b31b1b.svg)](https://arxiv.org/abs/2606.30985) |
| TN Simulation on Heavy-Hex Lattices | `papers/heavyhex/` | [![arXiv](https://img.shields.io/badge/arXiv-2607.22827-b31b1b.svg)](https://arxiv.org/abs/2607.22827) |
| The Pauli Lightcone: Information-Theoretic Error Mitigation | `papers/frontier/` | [![arXiv](https://img.shields.io/badge/arXiv-2608.25254-b31b1b.svg)](https://arxiv.org/abs/2608.25254) |
| A Multi-GPU Study of 2D Operator Dynamics: Timing, Autocorrelation, and Pauli Weight | `papers/review/` | [![arXiv](https://img.shields.io/badge/arXiv-2612.27778-b31b1b.svg)](https://arxiv.org/abs/2612.27778) |
| QIML 2026: The Pauli Lightcone Frontier as a Space-Time Observable | `papers/frontier/aaai/` | AAAI QIML 2026 (accepted) |
| Red-Blue Hamiltonian Tomography via the Operator Lightcone Wavemap | `papers/tomography/` | [![arXiv](https://img.shields.io/badge/arXiv-2611.17555-b31b1b.svg)](https://arxiv.org/abs/2611.17555) |
| Statistical Distances for Pauli Weight Maps | `papers/distances/` | (in review) |
| A Multi-GPU Study of 3D Operator Dynamics: Scaling, Autocorrelation, and Statistical Distances | `papers/cubic3d/` | (AMD review, RFP 9662) |

## Repository Structure

```
CppSim/
├── include/          # Topology-agnostic kernels (shared by all programs)
│   ├── types.hpp, grid.hpp     # Scalar type, base Grid (Site, Bond, Gate)
│   ├── gate.hpp                # apply_binary_gate — hot path, degree-agnostic
│   ├── measures.hpp            # BP sweeps, C(t), n(v,t) (all topologies)
│   ├── strips.hpp              # 2D k-strip multi-GPU split
│   ├── zslabs.hpp              # 3D z-slab multi-GPU split
│   ├── workspace.hpp           # Pre-allocated GPU buffer pool
│   ├── diag_gauge_ip.hpp       # DG gauge inner product (GPU, heavy-hex MPF)
│   └── *_data.hpp              # Pre-built PTMs for each topology
│
├── examples/         # Hand-written and generator-produced simulation binaries
│   ├── main_heavyhex_gamma_mpf_2gpu.cpp   # Heavy-hex gamma-MPF (2-GPU pipeline)
│   ├── main_ising*.cpp                    # 2D Ising (arXiv:2606.30985 baseline)
│   └── ...                               # ~40 binaries; most are generated
│
├── scripts/          # Generators, analysis, and plotting (~156 scripts)
│   ├── gen_rect_split.py        # 2D rectangular k-strip program generator
│   ├── gen_cubic_split.py       # 3D cubic z-slab program generator
│   ├── gen_cubic_header.py      # Per-bond PTM header for cubic topologies
│   ├── cubic_nvt_compare.py     # 3D CDF distances + --rail comparisons
│   ├── map_distances.py         # 2D n(v,t) statistical / stochastic distances
│   ├── nvt_resample.py          # Shot-noise resampling + KS threshold
│   ├── plot_timing_ct_5x5x15.py # Gates vs BP timing + C(t) (3D payoff)
│   ├── plot_nvt_plane_ct.py     # Receiver-plane heatmaps + C(t) combined
│   ├── plot_dks_consecutive.py  # Consecutive-step d_KS(n(v,t), n(v,t+1))
│   ├── bfs_detect.py            # BFS + integral bond detection (tomography)
│   └── ...
│
├── test/             # Unit and validation tests
├── data/graphs/      # Graph topologies (heavy_hex_3x3, rect_NxN, cubic NxNxN)
├── logs/
│   ├── golden_1gpu/      # 1-GPU reference runs for 3D cubic (χ=18, χ=17)
│   ├── repro_fixed/      # 2D multi-GPU campaign logs (χ=10–70, 11×11)
│   ├── zslab_*/          # 3D z-slab runs (5×5×15, χ=17, 3 cards)
│   ├── mawgm_*/          # Tomography trials (1-, 2-, 4-, 8-bond)
│   └── ...               # Legacy heavy-hex, lightcone logs
├── NOTES/            # Session-by-session research notes
├── REVIEW.md         # Reviewer guide for the tomography paper
└── papers/
    ├── ising_lightcone/  # arXiv:2606.30985
    ├── heavyhex/         # arXiv:2607.22827
    ├── frontier/         # arXiv:2608.25254 + AAAI QIML 2026
    ├── review/           # arXiv:2612.27778  (2D multi-GPU study)
    ├── distances/        # Statistical distances for Pauli weight (in review)
    ├── cubic3d/          # 3D cubic multi-GPU study (AMD review)
    └── tomography/       # arXiv:2611.17555
```

## Build

Programs for rectangular and cubic lattices are generated from topology descriptors,
then compiled with the shared Makefile:

```bash
# 3D cubic z-slab (5×5×15, 3 cards, cuts at z=5 and z=10)
python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 15 --cuts 5,10
make main_zslab_cubic5x5x15_k3_c5_10

# 2D rectangular k-strip (11×11, 2 cards, cut at row 5)
python3 scripts/gen_rect_split.py --nx 11 --ny 11 --cuts 5
make main_split_rect11x11_k2_c5

# Heavy-hex gamma-MPF (hand-written, 2-GPU pipeline)
make PHYS_DIM=4 main_heavyhex_gamma_mpf_2gpu
```

Requires: ROCm ≥ 6.0, rocBLAS, rocSOLVER, HIP C++17.
Always pass `PHYS_DIM=4` (Pauli basis, D=4).

## Quick Start

### 3D cubic z-slab (3-GPU, 375 sites)

```bash
# Generate, build, run (NV_KEEP=1 keeps BP messages across steps — required)
python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 15 --cuts 5,10
make main_zslab_cubic5x5x15_k3_c5_10
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_10 17 15 1e-3 --center=188 --cards=0,1,2 \
    > logs/my_cubic_run.log

# Analyze n(v,t) distances and receiver-plane figure
python3 scripts/cubic_nvt_compare.py logs/my_cubic_run.log --nx 5 --ny 5
python3 scripts/plot_nvt_plane_ct.py
```

### 2D rectangular k-strip (2-GPU, 11×11)

```bash
python3 scripts/gen_rect_split.py --nx 11 --ny 11 --cuts 5
make main_split_rect11x11_k2_c5
NV_KEEP=1 ./main_split_rect11x11_k2_c5 70 10 1e-3 --center=60 --cards=0,1 \
    > logs/my_2d_run.log
```

### Heavy-hex gamma-MPF

```bash
# 2-GPU: GPU 0 Trotter, GPU 1 inner products (overlapped)
./main_heavyhex_gamma_mpf_2gpu 250 10 1e-3 --center=13 2>/dev/null | \
    tee logs/mpf_run.log
python3 scripts/plot_ip_timing.py --ip logs/mpf_run.log
```

### Hamiltonian tomography (bond fault detection)

```bash
python3 scripts/bfs_detect.py \
    --logdir logs/mawgm_f64/trial_1 \
    --broken logs/mawgm_f64/trial_1/broken.json \
    --top_k 1
```

See `REVIEW.md` for a full guide to reproducing the tomography results.

## Key Results

### 3D cubic 5×5×15 (375 sites, 3× AMD 32 GB GPUs, χ=17)

| Metric | Value |
|--------|-------|
| Step time (saturated, χ=17) | ~310 s/step (gates 180 s, BP 130 s) |
| χ saturation step | 4 |
| C(1) | −0.895583 (exact: −0.896086; 0.06% step-1 ct_bp artifact) |
| Consecutive d_KS | 0.22 (t=1→2) → 0.007 (t=14→15), knee at t≈4 |
| Multi-GPU agreement | 2-GPU and 3-GPU match 1-GPU to float precision (|ΔC| < 5×10⁻⁵) |

Gate time scales as χ^6 (degree-6 cubic sites); BP scales as χ^3.
At saturated χ, gates dominate by ~1.4×.

### 2D rectangular 11×11 (121 sites, 2× AMD 32 GB GPUs, χ=70)

| Metric | Value |
|--------|-------|
| Step time (gates + BP) | ~510 s/step total |
| Multi-GPU agreement | 2-GPU C(t) matches 1-GPU to 10⁻⁶ |
| Speedup (gram64+cholesky64) | ~5–9× vs default SVD/QR |

See arXiv:2612.27778 for the full 2D multi-GPU timing and autocorrelation study.

### Heavy-hex 3×3 (68 sites, gamma-MPF)

| Metric | Value |
|--------|-------|
| Lightcone velocity | v_hop = 0.253 ± 0.002 hops/cycle (ε=0.10) |
| Faithful cycles | 12 from site 13 (3 hops to boundary) |
| Speedup vs Julia | ~10× at χ=430 |
| IP overhead at δ=10⁻³ | Zero — hidden under Trotter |

## Design

**Topology-agnostic**: `apply_binary_gate`, `bp_update`, `autocorrelation_with_bp`
work on any `Grid` subclass. New topology = new grid class + PTMs, no kernel changes.

**Heisenberg picture + PTMs**: operators evolve, not states. PTMs are 16×16 real
matrices acting on the Pauli basis {I,X,Y,Z}⊗².

**Two multi-GPU modes.** (1) *MPF pipeline* (heavy-hex): GPU 0 runs Trotter on 4
noise-amplified states; GPU 1 computes inner products in parallel. No tensor state
crosses the interconnect — only scalar overlaps. (2) *Lattice split* (2D k-strip /
3D z-slab): the site tensor state is distributed; each GPU owns a contiguous strip
(2D) or slab (3D) of sites. Per-cut communication is a thin ghost-layer exchange of
BP message χ-vectors. Both modes are validated to float-precision agreement with
single-GPU reference runs.

**Lightcone**: n(v,t) Pauli weight per site measures operator spreading.
v_hop = 0.253 hops/cycle is topology+ε dependent only — not χ or δ.
Center site 13 gives 12 faithful cycles before boundary reflection.

## Authors

Paolo D'Alberto (AMD) · developed in collaboration with Claude (Anthropic)
