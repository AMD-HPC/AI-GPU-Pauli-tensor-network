# START HERE next cubic session: multi-GPU z-slab — harden, scale, payoff (plan, 29 Dec)

## Intent / north star (Paolo, 28 Dec)

Reproduce, in 3D, the TWO analyses we did in 2D: the TIMING/scaling study (the multi-GPU
performance paper) AND the DISTANCE analysis (n(v,t) statistical/stochastic distances). i.e.
"do the 2D timing + distance analysis again, in the cube." That is the whole cubic goal; every
experiment below serves one of those two pillars (items 1-2 = timing, the distance pillar =
the 3D stochastic-distance lift that starts the day after, on the maps this engine produces).

The z-slab engine is correct (1->2->3 cards, FP32-exact vs golden; see
NOTES_20261228_cubic_zslab_2gpu_works.md, branch at ec23cb4). Tomorrow = make the
"multigpu for 3D" story airtight and then USE it to do a cube 1-GPU can't.
Scope decided with Paolo: ALL multi-GPU today; stochastic distance (3D) starts the day after.
Payoff direction decided: a TALL cube at moderate chi (not higher chi, not bigger cross-section).

## 1. Harden at golden chi (fast; reuses the goldens)

- 1a. 2-GPU `main_zslab_cubic5x5x6_k2_c3 18 10 1e-3 --cards=0,1` vs `logs/golden_1gpu/5x5x6_chi18_nl.log`.
- 1b. 3-GPU `main_zslab_cubic5x5x9_k3_c3_5 17 10 1e-3 --cards=0,1,2` vs `logs/golden_1gpu/5x5x9_chi17_nl.log`.
- Compare C(t) (direct) and n(v,t). WATCH: does the 2D-style 15-17% boundary-adjacent residual
  (per-domain vs global normalisation) stay absent at golden chi as it did at chi=8? That is the
  one real risk of the harden step.
- n(v,t) caveat: the 5x5x9 chi=17 golden has the squared-network cold-RESTART bug at steps 6-7
  (NOTES nvt_squared_network_finding). Compare LIKE-FOR-LIKE: run the split with `NV_KEEP=1` and
  compare to `logs/golden_1gpu/bpfix/5x5x9_chi17_keep.log`, OR compare C(t) only (restart-free).
  Do NOT compare default-split n(v,t) to the default golden at steps 6-7 — that is the bug, not us.

## 2. Scaling / timing table (the "optimized" claim)

- Generate the k=1 baseline: `python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 9` -> build
  `main_zslab_cubic5x5x9_k1`. (k=2 cut z=3 and k=3 cuts 3,5 already exist.)
- Pick a matched chi all three configs fit on one card (chi=14 is safe). Run 1 / 2 / 3 cards,
  15-20 steps, `--observables=ct` (keeps it clean). Report seconds/step at saturation from the
  TIME/STEP lines.
- Ideal speedup = tallest-slab fraction of 9 layers: k=2 cut z=3 -> tallest 6/9 ~ 1.5x; k=3 cuts
  3,5 -> tallest 4/9 ~ 2.25x. Report measured vs ideal (the 2D k-strip hit its ideal; see
  NOTES_20261204_kstrip_results rung 5).
- Default algorithms (gesvd/Householder) first = the reference; mixed precision (gram64 +
  cholesky64) is a separate speed axis, note it if time allows.

## 3. The payoff: a tall cube 1-GPU CANNOT fit, on 3 cards (the "first")

- Target: `5x5x15` at chi=17 on 3 cards. Split into 3 balanced slabs with odd cuts: `--cuts 5,9`
  -> slabs z0-5 (6), z5-9 (5), z9-14 (6); source (1,1,1) at z=1 in slab 0.
- PREP: the generator needs `include/cubic_5x5x15_ideal_kick_eps010_data.hpp` (uniform gate; reuse
  entry [0]). It does not exist yet -> generate it (gen_cubic_graph.py + build_ptm.py pipeline, as
  the other cubic kick tables were made), OR teach gen_cubic_split.py to point at any existing
  uniform cubic kick table. Decide first thing.
- First confirm 1-GPU can't fit `5x5x15` at chi=17 on one 32 GiB card (mem estimate) — that is the
  POINT of the run. The z-slab buys z-depth: each slab is only ~5-6 layers.
- Correctness WITHOUT a full golden (1-GPU can't produce one, by design):
  * C(1) MUST = -0.896086 (local 6-neighbour value, size-independent) — the built-in anchor.
  * early C(t) and bulk n(v,t) are size-independent until the wavefront reaches a z-face, so the
    tall cube's early steps must match 5x5x9 / 5x5x6 step-for-step (cross-check against those
    goldens); they diverge only once the wave hits the farther z-wall. That divergence is the
    PHYSICS the taller cube exists to show (more lightcone before the bounce).
- Deliverable: a 3-card 5x5x15 chi=17 run, C(1) anchor hit, early steps matching the smaller
  cubes, and the first n(v,t) maps on a cube beyond single-GPU reach.

## 4. Enabler (only if chi matters later; NOT needed for the tall-chi=17 payoff)

- The cut-plane sites are degree 6; `forward/reverse_copy` currently allocates scratch_up
  statically at `D*chi_max^6` (~0.5 GB at chi=18, explodes at high chi). Size it to the ACTUAL
  tensor instead (`site_elems` already computes it per copy) to lift the chi cap. Deferred: the
  tall-cube payoff is at chi=17 where the static alloc is fine.

## Notes / anchors

- C(1) = -0.896086 is the universal correctness check for any cube size.
- Keep NV_KEEP in mind for every n(v,t) comparison (restart bug otherwise).
- Commit binaries? No — commit generated .cpp + headers + logs as before; binaries are build
  artifacts.
- The story to protect (cppsim-2gpu-goal-framing): single-node 1->2->3 GPU scaling; MI355 timing
  stays in NOTES/logs, never front page.

---

*Paolo D'Alberto (AMD) - notes with Claude (Anthropic)*
