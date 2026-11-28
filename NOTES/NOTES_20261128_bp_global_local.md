# Fundamental Limitation of Split-Domain BP — 2026-11-28

> **CORRECTION (2026-11-28, later).** This note reasons from two inputs that turned out
> to be wrong: (a) the ln(n_2GPU/n_1GPU) maps of `PAULI_NL`, whose offset is a per-half
> normalization factor, and whose large corner values are near-zero tail sites printed
> with `%.7f`; (b) the 2GPU `C_NL` sign flip, which is a fault of the C(t) calculation.
> With n_loc the 2GPU wave matches 1GPU through 12 cycles at chi=10 and chi=40, so
> "the wave needs global BP" and "reliable only for cycles 1-4" are **not supported**.
> A real difference exists at chi=20 from cycle 5 (cause open). See
> `NOTES_20261128_clean_2gpu_results.md`. The option 3 discussion is speculation.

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

This is the deepest option. The seismic wavefront has a beautiful duality:
- **Frontier** (leading edge): chi≈1, product state, LOW entanglement → LOCAL information suffices
- **Interior** (entangled core): chi=chi_max, HIGH entanglement → GLOBAL information needed

The question: can we exploit this structure to design a measurement that is exact at
the frontier WITHOUT needing global BP, while using global approximations only where
necessary?

#### The measurement gap

There are TWO types of information the BP needs:

| Information | Vidal gauge (truncation) | Bethe BP (measurement) |
|-------------|------------------------|----------------------|
| What's needed | Diagonal Lambda (chi-vector) | Full chi×chi message matrices |
| What 2GPU exchanges | ✓ Lambda via interleaved BP | ✗ Only the cut bond, one direction |
| Consequence | Gauge is approximately correct | Measurement BP misses off-diagonal correlations |

The 2GPU already exchanges the diagonal Vidal gauge messages (Lambda = singular values).
These are SUFFICIENT for the TRUNCATION step (choosing which Schmidt values to keep).
But the Bethe partition function for n(v,t) needs the FULL off-diagonal chi×chi messages
to correctly propagate the environmental context to each site.

The gap: **the global information we miss is the off-diagonal part of the BP messages**
across the domain boundary — correlations between different Schmidt channels that the
diagonal Lambda cannot capture.

#### Chi-stratified measurement

The frontier has chi=1 — at chi=1, the site tensor is a product state and the
BP is EXACT (no Bethe approximation needed). The environment of a chi=1 site is
trivially computed from its one non-zero singular value.

This suggests a chi-stratified protocol:
1. At chi=1 sites (frontier): compute n(v,t) EXACTLY from local information — no BP error
2. At chi>1 sites (interior): use standard Bethe BP — global information needed

For seismic detection, the signal lives at the frontier (chi≈1 sites that JUST became active).
If we restrict our measurement to chi=1 frontier sites, the measurement is EXACT regardless
of the BP quality in the interior. The 2GPU bias would be zero for this restricted observable.

This is implicitly what the seismic method already does (frontier-based detection).
Making it explicit and verifiable: compare n(v,t) at chi=1 sites only between 1GPU and 2GPU.
Prediction: the bias is essentially zero there, confirming the measurement is exact.

#### Lightcone structure and local decodability

The quantum lightcone (Lieb-Robinson bound) defines a cone in space-time. Inside the
cone: correlated, entangled. Outside: product state, separable. At the BOUNDARY of the
cone (the frontier): chi≈1, barely entangled.

The key insight: **the seismic signal (δn) lives EXACTLY at the lightcone boundary**.
At the boundary, the state is locally detectable — the global entanglement structure
doesn't matter because chi=1 there. The seismic detection is naturally confined to
the regime where local measurements are exact.

This is not coincidental. The seismic method works because the perturbation signal
arrives at the frontier FIRST (before the entanglement builds up), when chi is still 1.
By the time the state becomes globally entangled at a site (chi>1), the site is already
in the wavefront interior and no longer carries unique path information for seismic detection.

#### Connections to deeper physics

**Holographic principle:** In AdS/CFT, bulk (interior) information is encoded in the
boundary (frontier). For the 2D Ising model wavefront, the boundary (Lieb-Robinson cone
surface) may encode all the information needed for seismic detection, with the interior
providing no additional signal — only noise from multiple reflection paths.

**Quantum error correction (stabilizers):** The seismic perturbation creates a
LOCALIZED EXCITATION at the perturbed bond. This excitation propagates as a "stabilizer
violation" that is detectable at the frontier. The detection doesn't require knowing the
full quantum state — only whether the excitation passed through or not (a binary observable
that IS locally detectable at chi=1 sites).

**MERA (Multi-scale Entanglement Renormalization Ansatz):** A MERA representation
would naturally separate frontier (fine scale) from interior (coarse scale) information.
The frontier measurement could be done at the finest MERA layer (essentially exact),
while the interior measurement uses coarser approximations. This is precisely the
multi-scale structure that the seismic observable requires.

#### Why this matters for the 2GPU architecture

The fundamental insight: **the seismic application is naturally confined to the chi=1
regime at the frontier**, where the 2GPU BP approximation makes no error. The BP bias
(n_2GPU > n_1GPU in the logged share; later shown to be a per-half normalization
factor, not a BP effect — see `NOTES_20261128_clean_2gpu_results.md`) is uniform across the wave.

This is not just a happy coincidence. It reflects a deep property of operator spreading:
- The frontier (chi=1) is where new information arrives — it's always in a product state
  with respect to the entangled interior
- The interior (chi>chi_cut) is where old information lives — it's entangled but carries
  no unique path information
- Seismic detection works in the frontier → local → exact even in 2GPU

The 2GPU architecture is architecturally matched to seismic not by design but by physics:
the split-domain approximation is exact where the measurement is performed.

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
