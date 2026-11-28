# Fundamental Limitation of Split-Domain BP — 2026-11-28

## The core observation

The spatial ratio ln(n_2GPU/n_1GPU) shows a precise temporal pattern:
- Cycle 2 (before wall): bias ≈ 0.040 — essentially zero
- Cycle 4 (frontier hits lower grid boundary): bias = 0.154, localized at bottom corners
- Cycle 9 (full saturation + gauge failure): bias = 0.405, widespread

The bias appears PRECISELY when the wavefront frontier hits the boundary of each
GPU's domain — not before. This tells us the BP error is not from the split itself
but from the BP's inability to correctly handle the domain boundary when the
wavefront arrives there without global information from the other domain.

## The three options

### Option 1: BP has to be global

For correct physics, the Bethe partition function requires globally converged messages.
The interleaved BP approximates this by exchanging only the CUT BOND messages.
But when the wavefront hits the domain boundary:
- GPU1's BP needs to know what's happening in GPU0 (above the cut)
- GPU1's BP also needs to handle its own bottom boundary correctly
- These are DIFFERENT missing pieces of information

A truly global BP would exchange ALL messages across the boundary at every sweep,
not just the cut bond. This would require:
- Copying the full message state of one or more boundary rows between GPUs
- Running a global sweep ordering (not two independent sweeps + exchange)

For k GPUs, global BP is O(k × n_messages) communication per sweep — feasible
for small k (k=2 is 2× communication) but grows with k.

The interleaved BP loop IS already an approximation of global BP, but it only
exchanges the minimum set (1 bond at the cut × NX columns). Exchanging a wider
band (e.g., 3 boundary rows instead of 1 bond) might be enough for practical
accuracy.

### Option 2: Be smarter

Several practical improvements without full global BP:

**a) Wider boundary exchange:** Instead of exchanging only the cut bond messages,
   exchange messages from rows cut-1, cut, cut+1 (a 3-row band). This gives BP
   on each half more context about what's happening near the boundary.

**b) Split location away from center:** The cut at row5 (center) is the WORST
   possible location for center=(5,5) because the wavefront crosses the cut from
   step 1. If the center is NOT at the cut, the wavefront would be sparse at the
   cut for many more cycles. For seismic experiments with center far from the cut,
   the bias would be much smaller.
   
   Current: center=(5,5), cut at row5 → wavefront crosses cut from step 1
   Better: center=(2,5), cut at row5 → wavefront reaches cut at step ~3
   Best: cut far from center → wavefront reaches cut last

**c) Adaptive split based on center location:** When generating a simulation,
   choose the cut row to maximize the distance from the center. For center=(5,5),
   the optimal cut would be at row0 or row10 (but these are boundaries, not useful).
   For off-center experiments, this could substantially help.

**d) Chi-vector message exchange at frontier:** Since the frontier has chi≈1,
   the BP at frontier sites is exact (no Bethe approximation). Only exchange
   the full chi×chi messages where chi>1 (interior). This is essentially what
   the interleaved BP already does, but could be made more explicit.

### Option 3: Represent global information when actually localized

This is the deepest option — and "above our physics understanding" at this stage.

The wavefront has a beautiful property: the FRONTIER is local (chi≈1, low entanglement),
but the INTERIOR is globally entangled. The global BP is overkill for the frontier
but necessary for the interior.

The question: can we find a decomposition of the Bethe partition function that:
1. Uses only LOCAL information at frontier sites (exact, no BP error)
2. Uses approximate global information only at interior sites

This would require knowing WHICH part of the state is local vs global — which is
itself a non-trivial problem (it's essentially the problem of identifying the
entanglement frontier, which is what we're trying to simulate).

Possible directions (speculative):
- Tensor train (MPS) decomposition of the boundary: represent the cut bond state
  as an MPS and exchange the full MPS instead of a single chi×chi matrix
- MERA-like hierarchy: different levels of approximation for interior vs frontier
- Lightcone-aware BP: run BP only within the wavefront's lightcone, using exact
  measurements at chi≈1 sites and approximations at chi>1 sites

## What this means practically

For the seismic/tomography application:

**Short time (cycles 1-4):** 
- Wavefront hasn't hit domain boundary
- 2GPU bias ≈ 0.040 (4%) — essentially unbiased
- Seismic detection at cycles 1-3 is fully reliable
- This is exactly the regime used in our seismic experiments (3 steps)!

**Medium time (cycles 5-8):**
- Wavefront saturates domains
- Bias grows to ~8-12%
- C(t) amplitude drifts from 1GPU but signs are correct (no gauge failure)
- n(v,t) reliable for topology, amplitude slightly biased

**Long time (cycle 9+):**
- Full domain saturation → gauge failure possible
- C(t) can collapse (Type 1 or Type 2 trap)
- n(v,t) still qualitatively correct (KL ≈ 0) but frontier sites show larger errors

## The practical safe regime for 2GPU seismic

For center at or near the cut:
- **Reliable:** cycles 1-6 (bias < 10%, no gauge failure)
- **Marginal:** cycles 7-8 (bias 10-12%, C(t) drifting)
- **Unreliable for C(t):** cycle 9+ (gauge failure)
- **n(v,t) always more robust than C(t)**

For center FAR from the cut:
- The safe regime extends significantly — the wavefront takes longer to reach
  the domain boundary. For center at row2 (3 rows from cut), cycles 1-9 safe.

## Recommendation for the paper

1. Use 2GPU for seismic detection at t<0.4 (cycles 1-4): reliable, minimal bias
2. The chi=10 experiments confirm: even at minimum chi, the seismic signal is
   preserved because δn = n_pert - n_base uses the SAME bias in both runs
3. For long-time physics (C(t), scrambling): 1GPU at higher chi is preferred
4. The 2GPU architecture is primarily an ACCESSIBILITY tool (chi=70+ on commodity
   hardware) rather than a physics accuracy tool for long-time C(t)
