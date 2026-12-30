# Cubic 3D DiagEnv Fix (27 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

## Summary

`main_pauli_sweep_cubic3x3x3` runs chi=1 (product state) cleanly but crashes at
chi≥2 with a GPU memory fault:

```
Memory access fault by GPU node-1 (Agent id: 4) on address 0x7f...
Reason: Page not present or supervisor privilege
```

Root cause: `MAX_DEGREE=4` hardcoded in `include/types.hpp` for 2D rectangular
grids. The cubic 3D grid has degree 6 at interior sites. The `DiagEnv` struct and
both fast-path kernels hardcode 4 dimensions, so any site with degree > 4 writes
out of bounds.

## Debugging path

The crash occurs AFTER all Trotter gates complete cleanly:
- 54 bond gates (all color classes, [CKS] debug in gate.hpp): all pass
- 27 site kick gates (including site 13 degree=6, vol=128): all pass, `hipFree`
  synchronizes device after kick
- Crash location: `autocorrelation_with_bp` → `bp_converge` → `bp_update_norm`,
  the first function that builds a `DiagEnv` for each site

## Root cause: DiagEnv overflow

```cpp
// include/measures.hpp line 616
struct DiagEnv {
    const Scalar* m[4];   // ← overflow for degree-6 sites
    int c[4];
    int ms[4];
};
```

Instantiation (lines 664, 1370, 1675, 2597):
```cpp
DiagEnv e{{nullptr,nullptr,nullptr,nullptr},{1,1,1,1},{1,1,1,1}};
for (int d = 0; d < MAX_DEGREE; d++) {   // MAX_DEGREE=6 (after fix)
    const int li = src.bond_local[d];    // li = 4 or 5 for interior sites
    e.c[li] = eb.chi;                    // ← OVERFLOW before fix
```

The overflowed value is then used as a tensor size `n_slice`, then as a GPU buffer
pointer, causing the page-fault.

## Additional hardcoded-4 sites in measures.hpp

| Location | Code | Issue |
|---|---|---|
| Line 632 | `int i3 = (int)(q / e.c[2])` in `vs_diag_partial_kernel` | 4D only: unrolls i0..i3 |
| Line 642 | increment chain `++i3` | 4D only: no i4,i5 |
| Line 637-640 | `e.m[0]..e.m[3]` message loop | misses bonds 4 and 5 |
| Line 673 | `n = e.c[0]*e.c[1]*e.c[2]*e.c[3]` | misses factors c[4]*c[5] |
| Line 968 | `long long st[4]` in `bp_msg_partial_kernel` | 4D strides |
| Line 969 | `int om[3]` | 3 other-modes, need 5 for degree-6 |
| Line 977-978 | index unroll `i0,i1,i2` | 3D "other" only |
| Line 982 | `idx = base + i0*st[om[0]] + i1*st[om[1]] + i2*st[om[2]]` | misses om[3],om[4] |
| Line 988-990 | `e.m[om[0]]..e.m[om[2]]` | misses om[3],om[4] |
| Line 992 | increment chain `++i2` | truncated |
| Line 1385 | `n_slice = cdim[0]*cdim[1]*cdim[2]*cdim[3]` | misses c[4]*c[5] |
| Line 1690 | same | same |

## Fix

**Step 1**: `include/types.hpp` line 88: `MAX_DEGREE 4` → `MAX_DEGREE 6`

All loops in `gate.hpp`, `workspace.hpp`, `trotter.hpp`, `measures.hpp` already
iterate `for (int d = 0; d < MAX_DEGREE; d++)` and are gated on `bond_id[d] >= 0`,
so they extend correctly to 6 with no other change.

**Step 2**: `struct DiagEnv` — change array sizes from `[4]` to `[MAX_DEGREE]`.

**Step 3**: All 4 `DiagEnv` initialisations — change from 4-element to 6-element
(or use `{}` default + explicit loop).

**Step 4**: `vs_diag_partial_kernel` — extend index unrolling from 4D to 6D (add
i4, i5; extend carry chain; add `e.m[4]` and `e.m[5]` message applications).

**Step 5**: `bp_msg_partial_kernel` — extend `st[4]` to `st[MAX_DEGREE]`, `om[3]`
to `om[MAX_DEGREE-1]`, add indices i3, i4 for the two extra other-modes, extend
index computation and carry chain.

**Step 6**: All three `n_slice` products — multiply by `e.c[4]*e.c[5]`.

## Correctness note

For 2D rectangular grids (degree ≤ 4): `bond_id[4]=bond_id[5]=-1`, so `c[4]=c[5]=1`
and `m[4]=m[5]=nullptr`. Multiplying by `c[4]*c[5]=1×1=1` and skipping the nullptr
message checks is a no-op. The extended kernels are backward-compatible.

## State (2026-12-27)

Fix implemented in `include/types.hpp` (MAX_DEGREE 4→6) and `include/measures.hpp`
(DiagEnv struct, 4 initialisations, both kernels, 3 n_slice products).
Debug prints in `trotter.hpp` removed.

Smoke test `./main_pauli_sweep_cubic3x3x3 2 5 1e-10 --center=14` PASSES:
- 5 steps complete, no crash
- Pauli weight spreads across all 27 sites
- Step 1 chi saturates from 1→2; step 2 chi=2 everywhere (all 54 bonds)
- BP converges: step 2 `bp 7/2.38e-07`, step 3 `bp 7/1.91e-06`
- C(t) values sensible: C_nl ranges from -0.019 to +0.103 over 5 steps
- 2D rectangular grids unaffected: extra c[4]=c[5]=1 dimensions are no-ops

Next: chi=5 and chi=10 runs, then 7×7×9 and 11×11×12 for adequacy analysis.
