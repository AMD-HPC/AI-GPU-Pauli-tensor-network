# 2-GPU cubic z-slab split: working and validated (2026-12-28)

The first 3D multi-GPU operator-dynamics run. The z-slab split (design:
NOTES_20261228_cubic_zslab_design.md) is implemented and reproduces the 1-GPU golden to
float precision. "multigpu for 3D", first half, delivered.

## What was built

- `include/zslabs.hpp` — the 3D analog of strips.hpp. Cut = a z-plane of NX*NY single Z-edges;
  ghost plane -> gates internal; colours 0,1,2,3,4 on every slab, forward_copy the shared plane,
  colour 5 (the cut Z-bonds) on the slab below, reverse_copy. Reuses the per-edge machinery
  (stubs/ghosts/inject/exchange_norm/exchange_ct); the one new piece is the shared-plane X+Y mesh
  sync in forward/reverse copy, and 3D ownership (cut plane + its in-plane mesh belong to the slab
  above; cut Z-bonds to the slab below).
- `scripts/gen_cubic_split.py` — emits the slab headers (NX*NY*H cubes via gen_cubic_header.py,
  each built with z_offset = its global z0 for GLOBAL Z-bond parity) and the k-slab program;
  reuses the full cube's uniform kick PTM (entry [0]).
- `scripts/gen_cubic_header.py` — gained `z_offset` (committed 1536d66; byte-identical at 0).
- Makefile: pattern rule `main_zslab_%`.
- Generated: `examples/main_zslab_cubic5x5x6_k2_c3.cpp` (and `_k1`), `include/cubic_5x5x4.hpp`,
  `include/cubic_5x5x3.hpp`.

## 2-GPU vs 1-GPU golden, 5x5x6, cut z=3 (slab A z0..3 on card 0 with the source at (1,1,1);
## slab B z3..5 on card 1), chi=8, 8 steps

C(t): max |Δ| = 3.8e-5 (0.005%) over 8 steps, sign alternating. C(1) = -0.896084 vs the golden
-0.896086 (the 6-neighbour 3D value).

| step | golden | 2-GPU | Δ |
|---|---|---|---|
| 1 | -0.896086 | -0.896084 | 2e-6 |
| 2 | +0.805089 | +0.805094 | 5e-6 |
| 3 | -0.767597 | -0.767635 | 3.8e-5 |
| 4 | +0.725070 | +0.725098 | 2.8e-5 |
| 5 | -0.683971 | -0.683998 | 2.7e-5 |
| 6 | +0.644595 | +0.644609 | 1.4e-5 |
| 7 | -0.580523 | -0.580529 | 6e-6 |
| 8 | +0.542715 | +0.542718 | 3e-6 |

n(v,t) (PAULI_NLOC): step 1 max|dn| = 8e-9 (exact); steps 2-8 max|dn| ~1e-5, which at these
magnitudes is FP32 round-off (Paolo: "1e-5 is literally float precision"), not a physics
difference. Total weight S(t) matches to ~1e-4. Log: logs/golden_1gpu/zbounce_check/zslab_k2_chi8.log.

The split is exact: the cut reproduces the single-GPU cube. The 15-17% boundary-adjacent residual
seen in the 2D two-card program (per-domain vs global normalisation) does NOT appear here at chi=8
-- n(v,t) matches to float precision across the cut plane.

## Why it matched on the first correct build

- The per-edge cross-cut machinery is the validated 2D code, reused unchanged (the cut is single
  edges, NX*NY of them). Only the shared-plane mesh sync (X+Y, not one H row) and the 6-colour
  schedule were new, and they are small and local.
- z_offset gives the lower slab the correct GLOBAL Z-bond parity, so the cut bond is colour 5 and
  all gates fire in the full-cube schedule.
- The plane-site tensor is degree 6 (4 in-plane + boff0 + stub); the generic swap(boff,stub)
  permute from 2D carries over because both slabs assign the same bond slots to the plane site.

## 3-GPU (k=3) works too, same session

5x5x9, cuts z=3,5 -> slabs z0-3 (card 0, source at (1,1,1)), z3-5 (card 1, the MIDDLE slab:
plays "below" at its top cut z3 and "above" at its bottom cut z5), z5-8 (card 2). Depths 4,3,4.
chi=8, 8 steps, vs the 1-GPU 5x5x9 chi=8 golden:

- C(t): max |Δ| = 4.8e-5 over 8 steps (the second cut adds essentially nothing over k=2's 3.8e-5).
- n(v,t): max|dn| ~1.4e-5 = FP32 round-off; S(t) matches to 1e-4.
- Log: logs/golden_1gpu/zbounce_check/zslab_k3_chi8.log. Binary main_zslab_cubic5x5x9_k3_c3_5.

The MIDDLE slab works: both cuts (each up/lo with its own scratch on the `up` card, its own mesh
from per-cut Ha,Hb) reproduce the single-GPU cube. The single-node 1 -> 2 -> 3 card story is now
real, every step to float precision. (5x5x6 cannot do k=3 -- only odd planes 1,3 are available and
that leaves a 2-layer slab; 5x5x9 is the smallest cube that does.)

## Next (after the break)

1. chi=18 confirmation against the 5x5x6 chi=18 golden (slower: plane-site scratch is D*chi^6,
   ~0.5 GB at chi=18). Expect the same FP32-level agreement.
2. 5x5x9 (the z-bounce cube), k=2 cut z=5; then k=3 (three cards).
3. chi x chi (NV_FULL) scheme across the cut -- the full-matrix cross-cut update is the one new
   heavy piece; the diagonal chi-BP cross-cut is now proven.
4. The stochastic-distance (resampling) layer lifted to 3D -- the second half of the thesis.

---

*Paolo D'Alberto (AMD) - notes with Claude (Anthropic)*
