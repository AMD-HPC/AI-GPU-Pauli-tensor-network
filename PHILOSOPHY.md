# AI-GPU-Pauli-tensor-network (agp-tns): Physics to Compute

*A design philosophy and scientific context document.*
*Formerly known as CppSim.*

---

## What CppSim is

CppSim is a GPU tensor network simulator for real-time quantum dynamics on 2D
and 3D lattices. It simulates the kicked Heisenberg (XXZ) model in the Heisenberg
picture using Pauli transfer matrices (PTMs) and belief propagation (BP).
It runs on AMD GPUs (MI60, MI100, MI355X) in float32, achieves 9–10× speedup
over reference Julia implementations at saturated bond dimension, and has been
validated across multiple topologies and noise models.

But describing what it does misses the point. The more important question is
*why it was built the way it was*, and what it enables beyond raw performance.

---

## 1. Capabilities

CppSim simulates the kicked Heisenberg model on 2D lattices of arbitrary
topology — rectangular grids, heavy-hex (IBM quantum processor geometry),
and any graph that can be described as a colored bond structure.
Gate application, belief propagation, and workspace management are
topology-agnostic: adding a new lattice requires only a new grid class.
The simulator supports:

- Noiseless (ideal) evolution
- Noisy evolution with per-bond hardware PTMs from device characterization
- Synthetic depolarizing noise for controlled experiments
- Multi-product formula (MPF) error mitigation via noise amplification (γ-MPF)
- Pauli weight lightcone measurement: $n(v,t)$ per site per cycle
- Inner products $\langle\psi_i|\psi_j\rangle$ for full MPF coefficient computation

---

## 2. Computational assumptions

Two assumptions are made explicitly and deliberately.

**A. Pre-composed gates.** The hardware gate decomposition
$G_1 \cdot M_n \cdot G_2 \cdot M_n \cdot G_3 \cdot M_n \cdot G_4$
is pre-composed into a single 16×16 PTM per bond before simulation.
This eliminates intermediate steps and makes the simulation independent
of any specific gate ordering on the quantum processor.
A physical quantum computation does not necessarily decompose gates the
same way; tying the simulation to a specific sub-gate sequence would
introduce false precision. Speed is a secondary benefit.

**B. Messages frozen during Trotter, updated once per full cycle.**
Belief propagation messages are updated once per complete Trotter step,
after all color classes have been applied. Updating after each color class
would make the result order-dependent — the simulation would privilege
whichever color is processed first, introducing a non-physical asymmetry.
Freezing messages removes this ambiguity. It is also consistent with how
observables are recorded: as end-of-cycle snapshots, after the kick gate fires.

---

## 3. Engineering design

CppSim is optimized for float32 operations on modern AMD GPUs and their
linear algebra libraries (rocBLAS, rocsolver).

**Single pre-allocation.** The entire simulation state — site tensors $|\psi\rangle$,
bond messages, gate workspace, and inner product temporaries — is allocated once
at initialization in a custom layout designed for the access patterns of the
Trotter step and BP sweep. No dynamic allocation occurs during simulation.
This eliminates allocation overhead, fragmentation, and unpredictable latency.

**Multi-GPU design.** Two complementary modes, both pre-defined at compile time
rather than discovered at runtime.
*MPF pipeline* (heavy-hex): GPU 0 runs Trotter on noise-amplified states; GPU 1
computes inner products in parallel. Only scalar overlaps cross the interconnect.
*Lattice split* (2D k-strip, 3D z-slab): the site tensor state is distributed
across cards; each GPU owns a contiguous strip or slab of lattice sites. Per-cut
communication is a thin ghost-layer exchange of BP message χ-vectors at each cut
plane — not full tensor state. C(t) is assembled from per-slab Bethe log-factors
via a convergence loop. Both modes match single-GPU reference runs to float
precision.

**Counterintuitive portability.** Simplicity and bare-metal GPU support make
the simulator predictable and portable across GPU generations. Higher-level
frameworks make dynamic decisions about layout and scheduling that may or may
not adapt gracefully to new hardware. CppSim makes those decisions explicitly
at the HIP/C++ level. When rocBLAS improves its SGEMM, the improvement flows
through directly. Moving to a new GPU generation means recompiling.

---

## 4. Physics to Compute

Most simulation tools follow the direction **Compute to Physics**: take an
existing framework and express the physics in whatever idioms it provides.
The physics gets shaped by the tool.

CppSim inverts this: **Physics to Compute**. The physical structure of the
problem — Pauli basis, PTM, QR gauge, Trotter coloring, Lieb-Robinson causality —
directly determines the computational structure.

- The memory layout follows the physics (site tensors indexed by bond dimension)
- The schedule follows the physics (color class ordering, kick at end of cycle)
- The precision follows the physics (real float32, because PTMs are real)
- The gauge follows the physics (QR keeps computation in the real domain,
  respecting the Pauli basis; the symmetric gauge would require sqrt of
  eigenvalues that can be negative, breaking the real domain)
- The multi-GPU split follows the physics (independent states for MPF)

**CppSim is a joint AI–Human contribution** built on this philosophy.
The human brings physical intuition and judgment: which gauge to choose,
what the wavemap means, when an assumption is an assumption.
The AI brings the ability to rapidly translate those choices into working
code and to hold full simulation context across sessions.
Neither alone would have produced CppSim in this form.

---

## 5. Simulation as a measurement instrument

CppSim is fast enough — 10× over reference implementations — that the
simulation parameters themselves become explorable in real time. $\chi$,
cutoff $\delta$, gauge choice, BP frequency: their effect on observables
is measurable, interpretable, and reproducible. This transforms the simulator
from a tool that produces answers into an instrument that explains them.

The central example is the **Pauli lightcone** and its frontier $\mathcal{F}(t)$:
the set of sites that first acquire significant operator weight at cycle $t$.
This is physics — the causal boundary of operator spreading under the Heisenberg
model — but it simultaneously serves as:

**A. Validation.** The frontier velocity $v_{\rm hop}$ is $\chi$-independent.
If it changes with $\chi$ or cutoff, something is wrong. The frontier is the
canary for simulation faithfulness.

**B. Simulation improvement.** Sites outside the lightcone have $\chi=1$ exactly
— no allocation needed. The arrival time $t_{\rm nl}(v) \approx d(v)/v_{\rm hop}$
gives the per-site entry schedule, enabling lightcone-aware memory allocation
that reduces memory requirements by 3–13× depending on topology and cycle count.

**C. Space planning.** The allocation schedule is computable before the expensive
run starts, from a cheap pre-flight run at small $\chi$.

**D. Approximation boundaries.** Belief propagation is exact on trees.
The first approximation error appears when the wavefront traverses a loop of
length equal to the graph girth $g$, at cycle $t_{\rm loop} = g/(2v_{\rm hop})$.
This is predictable from graph theory and $v_{\rm hop}$ — no chi sweep needed.

**E. Performance.** Lightcone-aware allocation reduces memory, enabling
larger $\chi$ within the same GPU budget.

**F. New methodologies.** The entropy-optimal MPF with Lieb-Robinson constraint —
fitting the Pauli weight field across noise levels and extrapolating toward the
noiseless reference — emerged directly from treating the wavefront as a
measurement instrument. It would not exist without the wavemap.

The unifying principle: **the cheapest, most exact part of the simulation
carries the richest information about the expensive part.**

---

## 6. Hardware

Results have been produced on:

- **AMD MI60**: tight memory, validates pre-allocation design and float32 choice
- **AMD MI100**: primary workhorse; production chi sweeps, MPF experiments,
  wavemap measurements; 10× speedup over Julia at saturated $\chi$
- **AMD MI355X**: latest generation; 3–5.6× speedup matches independently
  reported numbers from the L-MPF paper, providing cross-validation

The portability is real: the same C++/HIP code runs across all three
generations without modification. This is a direct consequence of the
"Physics to Compute" design — there is no framework layer to adapt.

---

## 7. Papers

| Paper | arXiv | Location |
|-------|-------|----------|
| GPU-First Heisenberg-Picture TN Dynamics | [2606.30985](https://arxiv.org/abs/2606.30985) | `papers/ising_lightcone/` |
| TN Simulation on Heavy-Hex Lattices | [2607.22827](https://arxiv.org/abs/2607.22827) | `papers/heavyhex/` |
| The Pauli Lightcone Frontier | [2608.25254](https://arxiv.org/abs/2608.25254) | `papers/frontier/` |
| QIML 2026: Pauli Lightcone as Space-Time Observable | AAAI QIML 2026 | `papers/frontier/aaai/` |
| Red-Blue Hamiltonian Tomography | [2611.17555](https://arxiv.org/abs/2611.17555) | `papers/tomography/` |
| A Multi-GPU Study of 2D Operator Dynamics | [2612.27778](https://arxiv.org/abs/2612.27778) | `papers/review/` |
| Statistical Distances for Pauli Weight Maps | in review | `papers/distances/` |

---

## 8. Lightcone-aware chi maximization

The lightcone allocator enables a new approach to chi convergence that reframes
accuracy not as "use the largest chi you can afford" but as "concentrate chi
budget where it matters."

**The standard approach** (chi convergence study):
Run C(t) at increasing chi_max until it converges. The largest affordable chi
is the production chi. Outside-lightcone sites consume the same chi budget as
inside sites.

**The lightcone approach** (chi maximization via frontier calibration):

Step 1 — Reference run (expensive, once):
Run the largest chi_max you can afford at the target n_steps and cutoff.
This gives C(t) and frontier references. Both are as accurate as hardware allows.

Step 2 — Frontier calibration (cheap, iterative):
Decrease chi until the frontier measurement (max shell, v_hop_eff) matches
the reference. The minimum chi where the frontier is chi-independent is the
pre-flight chi. This is the chi convergence study for the frontier observable,
not for C(t). The frontier converges at much smaller chi than C(t) because
frontier sites have chi≈1 by construction.

Step 3 — Production run (optimized):
Use the converged frontier + lightcone allocation to run at chi_new >> chi_ref
within the same memory budget. Example: if reference chi=200 uses 35% VRAM and
lightcone saves 50%, then chi=280 with lightcone also uses 35% VRAM — a 40%
increase in chi for free.

**The key claim**: for fixed memory budget, lightcone-allocated chi_large produces
better C(t) than full-allocated chi_small, because the chi budget is concentrated
in the interior where truncation error matters. Outside sites contribute only
numerical pollution to C(t) — not accuracy.

**How to verify**: compare C(t) at chi=200 full vs chi=280 lightcone vs the
chi→∞ extrapolation. If chi=280 lightcone agrees better with the extrapolation,
the claim is proven.

**The circular dependency and its resolution**:
Small chi damps the frontier (truncated entanglement → wave cannot propagate →
v_hop underestimated → allocation too tight → results biased). The resolution:
the pre-flight chi must be large enough that v_hop is chi-independent — typically
chi=50-70 for heavy-hex, much smaller than the production chi. Two separate chi
values for two separate purposes: one for frontier calibration, one for production.

**Connection to C(t) and MPF**:
If the frontier is accurately measured and the lightcone correctly identified,
the production run achieves both:
- Accurate frontier (chi≈1 at frontier, exact regardless of production chi)
- Better interior accuracy (larger chi inside, less truncation error)
- Cleaner C(t) (no outside-lightcone numerical leakage)
- Better MPF coefficients (inner products computed on exact causal structure)

This is a new result: frontier calibration improves C(t) accuracy indirectly
by enabling larger chi inside the lightcone within the same memory budget.

## 9. What comes next

**3D cubic operator dynamics** is the active frontier. The 3D z-slab multi-GPU
split is working (5×5×15, 3×MI100, 15 Trotter steps, matched to float precision
against 1-GPU reference). The first systematic 3D cubic study at these sizes is
the stated goal — the same two analyses done in 2D, now in 3D:

- **Timing and scaling**: χ^6 gate scaling (degree-6 cubic sites) is confirmed.
  Scaling from 1 to 3 cards demonstrated on a single node.

- **Statistical distances**: n(v,t) distances (W₁, radial KS, stochastic
  resampling) need to be lifted from 2D to 3D. The 2D tooling exists in
  `scripts/map_distances.py` and `scripts/nvt_resample.py`; the 3D CDF backbone
  is in `scripts/cubic_nvt_compare.py`. The stochastic layer — effective sample
  count n_e, Bell-sampling shot budget, KS detection threshold — is the key
  result that turns "two 3D maps differ" into "a device with N shots can or
  cannot resolve the difference."

**χ×χ BP across the z-cut.** The current z-slab exchange ships χ-vectors (the
diagonal BP approximation). The full χ×χ update across the cut plane is the one
genuinely new heavy piece for 3D (the 2D k-strip already does the diagonal
version). This is a future step, not yet implemented.

**Hardware measurement.** n(v,t) is measurable on a quantum processor via
randomized Pauli measurements. The wavemap would then characterize hardware
dynamics directly — closing the loop between classical simulation and QPU
experiment.
