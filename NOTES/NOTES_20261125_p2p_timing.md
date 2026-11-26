# 2GPU P2P Swap + Timing Benchmark — 2026-11-25

## P2P GPU swap (no CPU hop)

Replaced D2H → CPU-side col-major transpose → H2D with:
  1. gpu_tensor_permute() on GPU0 to swap boff0↔stub slots → scratch buffer
  2. hipMemcpyPeer() scratch → GPU1 PSI  (forward sync)
  
  1. hipMemcpyPeer() GPU1 PSI → scratch0 on GPU0  (reverse sync)
  2. gpu_tensor_permute() on GPU0 to swap boff1↔boff0 slots → PSI[row5]

Scratch buffers: D × chi_max^4 per GPU, allocated once at startup, reused every step.
The CPU transpose functions (swap_psi_dims23, swap_psi_dims12) are still in the file
for reference but no longer called in the hot path.

## Timing: center=(5,5), cutoff=1e-3, MI100 × 2 GPUs

```
 chi  step   1GPU(s)   2GPU(s)   speedup  bp_iters
───────────────────────────────────────────────────
  10     1      0.99      1.09      0.91×        5
  10     2      0.49      0.38      1.29×        7
  10     3      2.06      1.60      1.29×        8
  10     4      3.77      2.52      1.50×        8
  10     5      5.26      3.22      1.63×        9
  20     1      0.97      1.09      0.89×        5
  20     2      0.48      0.39      1.23×        7
  20     3      3.52      2.84      1.24×        9
  20     4      8.93      6.06      1.47×        9
  20     5     15.10      9.76      1.55×        9
  40     1      0.99      1.09      0.91×        5
  40     2      0.63      0.39      1.62×        7
  40     3      4.68      4.36      1.07×        9
  40     4     17.21     13.06      1.32×        9
  40     5     33.42     23.34      1.43×       10
  60     1      0.99      1.10      0.90×        5
  60     2      0.49      0.42      1.17×        7
  60     3      4.87      5.23      0.93×        9
  60     4     24.69     21.42      1.15×       10
  60     5     60.07     45.82      1.31×       11
```

Note: 1GPU OOMs at chi=80+ on 11×11 (needs ~2.65 GB workspace).
      chi@step=1 is always 4 (wavefront is a small 4-site diamond at step 1).

## Key observations

1. Step 1 is always ~0.9× (2GPU slower): chi=4 saturates a single GPU, overhead dominates.

2. Best speedup at chi=20 steps 3-4: 1.47-1.55×. Chi=20 saturates the full 11×11 but
   not the 6×11 half-grids → Trotter (chi^3) parallelizes well.

3. Chi=60 step 3: 2GPU is 0.93× (slower). The measurement BP loop runs 9 iterations on
   TWO 6×11 grids (cost ∝ chi^2 × iters × 2 grids) while Trotter saving is only 2× on
   chi^3 ops. At step 3 the wavefront has just saturated chi=60 — both effects are roughly
   equal, BP wins by a hair.

4. Speedup returns at steps 4-5 for chi≥40: Trotter gate time (chi^4 for 4-leg PSI SVD)
   dominates; 2GPU cuts that in half. At chi=40 step 5: 1.43×.

5. bp_iters grows from 5 (step 1, small lightcone) to 10-11 (step 5, full 11×11 wavefront).
   This is O(lightcone radius) convergence as expected from BP propagation theory.

## Bottleneck going forward

The interleaved BP measurement loop is the remaining overhead:
  - Runs 9-11 iterations × 2 grids at chi^2 cost per bond
  - 1GPU only needs ~6-8 BP sweeps on the full grid (no domain split, faster convergence)
  - Fix: chi-vector diagonal BP messages for the interleaved part (chi^1 instead of chi^2)
    or reduce warm-up sweeps (currently 20, may be excessive for large chi).

## Architecture note

The 2→3→4 GPU generalization follows the same pattern:
  - Each new cut adds one more ghost row, one more P2P swap pair, one more interleaved loop.
  - For N GPUs: each GPU handles rows 0..(11/N) in a 11×N grid split.
  - The col-major P2P swap generalizes to any cut bond color and any grid topology.
