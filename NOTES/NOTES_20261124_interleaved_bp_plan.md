# Interleaved Distributed BP — Implementation Plan
## 2026-11-24 (implement next session)

---

## Why this matters

Current 2-GPU BP: each GPU converges locally, exchange once at end → 15-17% residual
at rows 4,6 for C(t)/inner product (cancels in delta_lnT but not for absolute measurements).

Root cause: BP convergence is LOCAL but global convergence requires information to
propagate ACROSS the cut at every sweep — not just at the end. When the center is at
the cut, the lightcone straddles the boundary and multiple cross-cut propagations are
needed. One exchange at the end only gives 1-2 hops of cross-domain information.

---

## Solution B: Interleaved BP (chosen over GPU2 arbiter)

```
loop until max_delta < tol (or max_sweeps reached):
    GPU0: 1 sweep of bp_update_norm    } parallel (both GPUs simultaneously)
    GPU1: 1 sweep of bp_update_norm    }
    sync 22 boundary messages (bidirectional, see below)
    compute delta from message changes
```

This IS the standard synchronous distributed BP algorithm. It converges to the
EXACT global BP fixed point in O(lightcone_radius) iterations because:
- Each iteration propagates information 1 hop further across the cut
- After R iterations: information has traveled R hops across the cut
- When R ≥ lightcone_radius: fully converged to global fixed point

**vs current approach** (converge 100 sweeps → exchange once → 100 sweeps):
- Current: only 1-2 cross-cut hops → residual
- Interleaved: enough cross-cut hops → exact

---

## The 22 boundary messages

Per iteration, exchange 22 directed messages at the cut bond (boff1, row5→6):

For each col=0..10 (RECT_6X11_NX columns):
  GPU1 → GPU0: norm_bp_msg[boff1=60+col, msg_from_b]  (from row6 side toward row5)
  GPU0 → GPU1: norm_bp_msg[boff0=104+col, msg_from_a]  (from row4 side toward row5)

**Message size per sync**: 22 messages × chi² × 4B
  - chi=20:  22 × 400 × 4B  =   35 KB
  - chi=60:  22 × 3600 × 4B =  316 KB  ← trivial on P2P link
  - chi=100: 22 × 10000 × 4B = 880 KB

**P2P bandwidth GPU0↔GPU1 (xGMI/NVLink on ROCm)**: ~100-300 GB/s
Sync latency: 316 KB / 100 GB/s = 3 μs ← negligible vs 35 ms per sweep.

---

## Performance estimates at chi=60

Each GPU's sweep:
- ~66 sites, ~115 bonds, 230 bond-direction updates
- Dominant: 4-leg interior sites, PSI = 60^4 × D × 4B = 207 MB per site
- Total PSI reads per sweep: ~41.5 GB per GPU
- MI100 HBM2 bandwidth 1.2 TB/s → ~35 ms per sweep per GPU

| Scenario | Interleaved B | GPU2 arbiter A |
|----------|--------------|----------------|
| Cold start (100 sweeps) | ~3.5 s | ~7 s |
| Warm start (5-10 sweeps) | ~175-350 ms | ~350-700 ms |
| Communication overhead | ~3 μs/iter | PSI assembly ~17 GB |

Solution B is ~2× faster because both GPUs compute in parallel.
Communication overhead is completely negligible (<0.01% of sweep time).

---

## Implementation steps

### 1. New function: `bp_interleaved_converge()`
Add to `measures.hpp` (or implement in main as a lambda):

```cpp
// Run one sweep of bp_update_norm on GPU, then sync boundary messages.
// Called in a loop until convergence.
// Returns: max delta of boundary messages (for convergence check).
float bp_interleaved_sweep(
    int gpu0, int gpu1,
    Measures& meas0, Measures& meas1,
    Grid& grid0, Grid& grid1,
    const std::vector<Scalar*>& psi0,
    const std::vector<Scalar*>& psi1,
    int STUB0_BASE, int STUB1_BASE)
```

Steps per call:
1. GPU0: `meas0.bp_update_norm(grid0, psi0, norm_bp_msg0)` with stubs chi_alloc=1
2. GPU1: `meas1.bp_update_norm(grid1, psi1, norm_bp_msg1)` with stubs chi_alloc=1
   (Steps 1 and 2 run in PARALLEL using std::thread)
3. Sync boundary messages (22 messages, bidirectional, D2H → H2D or hipMemcpyPeer)
4. Inject into each GPU's norm_bp_msg via set_norm_bp_msg()
5. Compute delta (max change in boundary messages since last sync)
6. Return delta

### 2. Loop in main measurement section

```cpp
// Replace current exchange protocol with:
const float bp_tol = 1e-5f;
const int   bp_max_sweeps = 200;

// Initialize: local convergence first (warm start for interleaved)
meas0->bp_converge_norm(*grid0, state0->psi, 20);  // 20 sweeps warm-up
meas1->bp_converge_norm(*grid1, state1->psi, 20);  // set stubs chi_alloc=1 during

// Interleaved loop
int n_interleaved = 0;
float delta = 1e30f;
while (n_interleaved < bp_max_sweeps && delta > bp_tol) {
    delta = bp_interleaved_sweep(0, 1, *meas0, *meas1, ...);
    n_interleaved++;
}
printf("[bp_interleaved] sweeps=%d  delta=%.2e\n", n_interleaved, delta);

// Measure: skip bp_converge_norm (already converged)
meas0->compute_pauli_profile(..., skip_bp_converge=true);
meas1->compute_pauli_profile(..., skip_bp_converge=true);
```

### 3. Changes to measures.hpp

Expose `bp_update_norm` as a PUBLIC method (currently may be private):
```cpp
// One sweep of Frobenius-norm BP update (already added as bp_norm_sweep_once)
float bp_norm_sweep_once(const Grid& grid, const std::vector<Scalar*>& psi) {
    return bp_update_norm(grid, psi, norm_bp_msg);
}
```
Already done (2026-11-24). ✓

Add convenience: `norm_bp_msg_chi(bond_id, dir)` → returns chi of the allocated message
(for checking if reallocation needed during sync).

### 4. Stubs during interleaved sweeps

CRITICAL: set stub chi_alloc=1 for BOTH GPUs BEFORE the interleaved loop.
This ensures:
- bp_update_norm outer loop SKIPS stubs (preserves injected boundary messages)
- Inner env loop USES stubs as environment (chi=chi_cut_stored from bond.chi) ✓

```cpp
// Before interleaved loop:
for (int col=0; col<RECT_6X11_NX; col++) {
    grid0->bonds[STUB0_BASE+col].chi_alloc = 1;
    grid1->bonds[STUB1_BASE+col].chi_alloc = 1;
}
// After loop, restore:
for (int col=0; col<RECT_6X11_NX; col++) {
    grid0->bonds[STUB0_BASE+col].chi_alloc = chi_max;
    grid1->bonds[STUB1_BASE+col].chi_alloc = chi_max;
}
```

---

## Expected convergence behavior

| Step | Lightcone radius | Expected sweeps | Expected time (chi=60) |
|------|-----------------|-----------------|------------------------|
| 1 | ~3 rows | ~5-10 | ~175-350 ms |
| 2 | ~5 rows | ~15-20 | ~525-700 ms |
| 3 | ~7 rows | ~30-50 | ~1-1.75 s |

After convergence: **all 15-17% residuals should vanish** — both rows 4 and 6 match
1-GPU, center is exact, C(t) and inner products are correct.

---

## Validation plan

After implementing:
1. Run step 1 and compare 5×5 patch with 1-GPU reference
2. Check: rows 4,6 should now match (not just row 5) — target <1% error
3. Run step 2: same check
4. Time the interleaved sweeps vs current exchange protocol
5. Verify delta_lnT unchanged (it was already correct — this is a sanity check)

---

## Key physics reminder

- **Gate computation** (Trotter): permeable boundary, Lambda injection via stubs ← unchanged
- **BP measurement** (interleaved): 22-message sync per sweep, converges to global BP ← new
- **Four legs = site** in Vidal gauge: messages encode the site, PSI not needed for exchange
- **Finite-graph correction** (~15-17%): completely eliminated by interleaved BP
- **Communication cost**: 316 KB per sync at chi=60 ← negligible

---

## Why this is the right solution

GridBP paper (Grimm & Lindsey 2611.17655v2) validates: boundary `|μ_{M+1}⟩ = |φ⟩`
(fixed boundary vector) is sufficient for exact measurement IF the boundary encodes
the full cross-domain information. For our finite grid with center at the cut, the
one-shot exchange carries only 1-2 hops. The interleaved approach provides unlimited
hops → converges to the exact global BP fixed point.

Complexity: O(N_sweeps × N_bonds × chi⁴ × D) — same as global BP but split between
two parallel GPUs with negligible communication overhead.
