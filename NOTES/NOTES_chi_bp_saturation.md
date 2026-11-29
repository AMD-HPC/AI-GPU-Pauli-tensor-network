# Chi Saturation, BP Convergence, and Frontier Independence
# Written 2026-11-26 — recurring insights, do not lose

---

## 1. Max chi ≠ Saturated computation

The STEP line reports `chi = max(chi_bond over all bonds)`. This hits chi_max early
(step 3 for chi_max=60 on 11×11 center at cut boundary). But the **actual Trotter cost** is:

    cost ∝ Σ_bonds  chi_bond^4

NOT n_bonds × chi_max^4. At step 3, most bonds are still at chi=1-10 (frontier bonds),
so the actual cost is a small fraction of the saturated value.

**True saturation** = min(chi_bond) also hits chi_max. This happens when the wavefront
has spread to ALL sites AND all bonds have grown to chi_max. Only then does the step time
truly plateau.

**Evidence (Exp 2, chi_max=60, 11×11, center at cut boundary):**
```
Step  3: chi_max=60 (reported as "saturated"), but step time = 5.3s
Step 10: chi_max=60, step time = 245.9s  ← still growing!
```
The step time grows from 5s→245s even though chi_max is "saturated" at step 3.
To know when computation truly plateaus, log min(chi_bond) alongside max.

---

## 2. BP convergence dominates at late steps

Once chi is truly saturated (all bonds at chi_max), the Trotter gate cost is constant.
But **BP convergence is NOT guaranteed to saturate** and can dominate:

- For an NX×NY grid, information needs ~max(NX,NY) BP sweeps to traverse the full diameter
- For 11×11: minimum ~11 sweeps for full information propagation
- Convergence is not guaranteed — some configurations may need many more sweeps
- The Trotter BP (runs before each Trotter step, up to bp_max=100 iters) can spike:

**Evidence (step 10, 11×11):** bp1 ran 100 iterations with δ=28 (non-converged).
Step time jumped to 246s vs ~200s typical. This is a topological transition moment:
the wavefront just saturated both GPU domains simultaneously.

**Interleaved BP** plateaued at 12 iters from step 7 onwards. This is ~11 sweeps
(grid diameter) → at the minimum for full information propagation.

**Key**: For large grids or late cycles, **BP is the bottleneck**, not Trotter gates.
To reduce BP cost: chi-vector diagonal messages (O(chi) per iter instead of O(chi^2)).

---

## 3. Natural chi growth is entanglement growth

Chi is not an arbitrary number — it tracks the physical entanglement of the quantum state:

    chi(t) ≈ 20.4 × t^0.46  (valid for t ≥ 2, calibrated on 11×11 center at cut boundary)

But in the FIRST FEW STEPS it grows explosively (4 → 28 → 60+ in 3 steps).
Asymptotically, the growth slows to t^0.46.

**Physics interpretation:**
- As the wavefront spreads, wave interference + internal self-flux builds entanglement
- Once the wavefront covers ALL qubits, the state is fully entangled → chi saturates
- Chi is the **entanglement meter**; saturation = maximum entanglement for this observable

**Reference data:**
- Step 2: chi=28 (from 11×11 Exp 2 log)
- Step 40: chi≈110 (from MI355X log, confirmed by user 2026-11-26)
- MI355X ran 40 cycles at chi≈110 in ~16 hours; cutoff=1e-3

**Truncation onset** (chi_max=60): natural chi exceeds 60 at step ~3 (explosive initial growth),
so chi_max=60 is truncating from step 3 onwards. At step 40, chi=60 keeps 55% of Schmidt states.

---

## 4. The frontier is always chi=1 (chi-independent)

> **CORRECTION (2026-11-29).** This section was written without a measurement. Measured
> with the fixed code (`NOTES_20261129_chi_frontier.md`): absolute n_loc at the leading
> edge and the arrival step DO depend on χ (lower χ: less weight, later arrival; the
> small-amplitude edge is the most sensitive part). The edge is χ-insensitive only in the
> first few steps. Whether the seismic ratio L (perturbed/base at the same χ) is
> χ-independent has not been tested yet. Read the text below with that in mind.

The **frontier** (leading edge of the wavefront) has chi≈1 by construction:
- Sites at the frontier are just being activated for the first time
- The state is barely entangled at the leading edge
- Chi truncation affects the INTERIOR (fully entangled core), not the frontier

**Consequence for seismic/tomography:**
The bond detection analysis uses the frontier response δn(v,t). Since the frontier
has chi≈1 regardless of chi_max, **the detection is chi-independent**.

- chi=20 is sufficient for seismic bond detection
- chi=60 gives accurate wavefront topology for all 40 cycles
- chi=110 (MI355X) needed only for quantitative interior wavefront accuracy at late steps

This is the reason seismic experiments work well even at chi=20-40: the signal
lives at the frontier, not in the entangled interior.

---

## 5. MI355X comparison (2026-11-26)

| | Ours (2GPU, 34GB×2) | MI355X |
|---|---|---|
| chi_max | 60 (runs) / 78 (2GPU exclusive) | ~200+ |
| chi reached at step 40 | 60 (truncated) | 110 (natural, barely truncated) |
| 40-cycle time | ~2h (chi=60) | ~16h |
| Cost ratio | 1× | chi^4: (110/60)^4=11×, GPU: ~15× faster → 8× wall-clock |
| BP iters/cycle | ~12 interleaved | ~similar (user confirmed) |
| Bottleneck | BP at late steps | Chi (Trotter gates) |

The MI355X advantage is chi fidelity at late steps. The 2GPU advantage is accessibility:
same experiment in 2h vs 16h at ~55% chi accuracy for the interior wavefront.

---

## 6. What to log for diagnostics

The current STEP line logs only `chi` (max) and `t` (total cycle time).
For better diagnostics, add:
- `chi_min`: min bond chi — reveals when computation truly saturates
- `t_trotter`: time for Phase 1+2 (Trotter gates only)
- `t_bp`: time for Trotter BP + interleaved BP
- `chi_active`: number of bonds with chi > 1 (wavefront size proxy)

Add `--time-breakdown` flag to the generated binary to print these.
