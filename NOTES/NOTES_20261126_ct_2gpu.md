# C(t) Computation in 2GPU Split — Exact at Bethe Level
# 2026-11-26

## Key insight

The Bethe C(t) formula factorizes exactly over sites and bonds:

    log|C(t)| = Σ_v log|vs_v| - Σ_e log|Z_e|

Each term depends only on the LOCAL messages at that site/bond.
The 2GPU split-sum is therefore EXACT at the Bethe level — not an approximation.

## Decomposition

    log|C(t)| = [Σ_{v∈GPU0}        log|vs_v| - Σ_{e∈GPU0}        log|Z_e| - ½ log|Z_cut|]
              + [Σ_{v∈GPU1,v≠row5} log|vs_v| - Σ_{e∈GPU1}        log|Z_e| - ½ log|Z_cut|]

Conditions for exactness:
1. Interleaved BP has converged to the global Bethe fixed point
2. Row5 counted once (GPU0 owns it)
3. Cut bond Z_e split ½+½ to avoid double-counting

For C4-symmetric 11×11 (unique BP fixed point): interleaved BP converges to the SAME
fixed point as global BP → split-sum gives exact global Bethe C(t).

After the interleaved BP, GPU0 already has the cut bond messages (injected from GPU1
via set_norm_bp_msg). All local messages needed for vs_v and Z_e on GPU0 are present.

## Implementation needed

Add `partial_autocorrelation()` to measures.hpp:
- Computes Σ_v log|vs_v| - Σ_e log|Z_e| for a half-grid using EXISTING BP messages
  (no new BP sweeps — messages already converged from interleaved loop)
- Returns: (log_sum, sign) pair
- For GPU0: include cut bond's ½ Z_cut contribution via stub bond message
- For GPU1: same, exclude row0 (= global row5, owned by GPU0)

Then in main_pauli_sweep_2gpu_rect*:
1. After interleaved BP loop, call partial_autocorrelation() on each GPU
2. D2H transfer of two (log_sum, sign) scalars (8 bytes each — negligible)
3. CPU combines: log|C(t)| = log_sum0 + log_sum1
4. Print: C_nl = exp(log_sum0 + log_sum1) × sign0 × sign1

## Why this is correct (not an approximation)

The only approximation is the Bethe approximation itself (treating 2D lattice as a tree).
This same approximation applies to the 1GPU C(t) computation. The 2GPU split adds NO
additional approximation — it is the same tensor network operation done additively.

Same Bethe fixed point → same messages → same C(t). Exact.

## TODO for tomorrow

1. Add partial_autocorrelation() to measures.hpp
2. Add C(t) output + timing breakdown (t_trotter, t_gauge_bp, t_meas_bp) to generator template
3. Regenerate main_pauli_sweep_2gpu_rect11x11.cpp, rebuild in docker
4. Run chi=70, 40 cycles:
   - Expected: ~500s/step, ~5.5h total
   - C(t): monotone decay, C4-protected (no traps)
   - n(r,t): Figure 13 equivalent on commodity hardware
   - chi=70 extends exact coverage to step ~15 (vs step ~10 for chi=60)
