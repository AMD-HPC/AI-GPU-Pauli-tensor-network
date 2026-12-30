# ASOC paper — Chi, Ouyang, Yang, Lin, Chan (2026-12-29)

arXiv:2612.46167 — "Classical simulation of long-time quench dynamics in two dimensions"
Code: https://github.com/Chi-RZ/ASOC (Python/PyTorch, CUDA, NVIDIA H200)

## What they do

Introduce **alternating state–operator compression (ASOC)**: the state (Schrödinger picture,
MPS along a 2D snake path) and the observable (Heisenberg picture, MPS) are compressed
alternately, each guiding the other's truncation. At each cut the RTM projector preserves
the state–observable overlap, not just the state norm. χ = bond dimension of the snake MPS.

Benchmarks: 11×11 critical Ising quench, 97-qubit Google XY, 56-qubit Quantinuum Ising.

## χ comparison

| Method | χ / D | Reliable Jt (Ising 11×11) |
|--------|--------|---------------------------|
| Sparse Pauli dynamics (SPD) | — | ~1.0 |
| PEPO + L2BP (their thermal_bp) | DO = 32–64 | ~1.4 |
| PEPS + simple update + BP | D = 32–48 | ~2.2 |
| Hybrid PEPS + PEPO | D=48 / DO=32 | ~3.0 |
| **ASOC** | **χ = 2048–4096** | **~5.0** |

Their `thermal_bp` module implements L2BP on a PEPO — same mechanism as our measures.hpp
(message passing on bond graph, projectors to compress χ). Their D = 32–64 is the same
scale as our χ = 60–70 in 2D. We are competitive in that tier.

## Their code structure

`src/asoc/`: MPS-MPO snake compression (the ASOC method).
`src/thermal_bp/`: L2BP on PEPO, thermal-weighted variant. This is the PEPO+BP comparison
in Fig. 2 — the tier we compete in directly.

Python + PyTorch + opt_einsum + cotengra. CUDA on NVIDIA H200. No ROCm support.

## Why ASOC does not extend to 3D

ASOC's snake-path MPS carries the full 2D cross-section entanglement in one bond. On an
11×11 lattice, bond χ=2048 is already needed. In 3D, the snake would have to carry an
NX×NY plane's worth of entanglement per bond — the required χ scales exponentially with
the cross-section. ASOC is inherently a 2D method.

PEPO+BP (what we do) scales as χ^degree per site (χ^4 in 2D, χ^6 in 3D). It extends to
3D at a cost — but that cost is exactly what the z-slab multi-GPU split is designed to pay.

## Positioning

In 2D: our χ~60 is in the PEPO+BP tier. ASOC at χ=2048 beats this tier by ~3× in time
reach, but it's purely 2D and Python/NVIDIA.

In 3D: **we have the field to ourselves.** Neither ASOC nor any MPS-snake method can reach
3D cubic at useful volume. PEPO+BP (z-slab) is the only viable path for systematic 3D
multi-GPU dynamics at meaningful χ.

## To cite

Begušić & Chan, PRX Quantum 6, 020302 (2025) = reference [10] in ASOC = "sparse Pauli
dynamics" = the approach most similar to ours in philosophy.

ASOC itself (arXiv:2612.46167) is the current state of the art for 2D and the right
comparison point for any 2D benchmark we publish.
