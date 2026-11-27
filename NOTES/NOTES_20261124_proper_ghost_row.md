# Proper Ghost Row Architecture — Plan
## 2026-11-24 (implement next session)

---

## The Insight (from tonight's discussion)

**Color 3 fires LAST** (sequence: 0→1→2→3). The cut bond is Color 3 (row5→6).
→ The wavefront crosses the cut only 1 hop per step (Color 3 = last gate).
→ One BP exchange round per iteration is SUFFICIENT for the boundary.
→ The ghost row naturally has chi=1 from the BP perspective BEFORE it fires.

**Ghost rows must be "emptiness" for BP**:
- Ghost PSI = product state after each Color 3 gate → w_XYZ(ghost)=0, w_I(ghost)≈product state
- No extra total_w inflation → no normalization residual
- Lambda_cut preserved in bond messages → boundary condition injected via set_norm_bp_msg

This is the proper fix for the 15-17% residual:
- Stub bonds (current): 4-leg PSI at row5 → inflates total_w → 15-17% residual
- Proper ghost (proposed): 3-leg ghost PSI = product state → no inflation → exact measurement

---

## Architecture

### Grid 0 (rows 0-5)
- Real sites: rows 0-5 (66 sites)
- Ghost row 6: 3-legged (H_l, H_r, boff1_cut), PSI = product state
- boff1 (cut bond) lives in Grid 0 as the 3rd leg of ghost row 6

### Grid 1 (rows 6-10 + ghost row 5)
- Ghost row 5: 3-legged (H_l, H_r, boff0_via_ghost), PSI = product state
- Real sites: rows 6-10 (55 sites, excluding ghost row 5)

### Color 3 gate
- Fires on boff1 (row5↔row6): uses GPU0 real row5 + GPU0 ghost row6
  OR: fires on GPU1 (ghost row5 ↔ real row6) — same as current
- After gate: Lambda_cut from SVD preserved, ghost PSI reset to product state

### For Color 2 gate on GPU0 (boff0 = row4↔row5)
- absorb_env for row5 must include Lambda_cut (3rd leg from ghost row6)
- Since boff1 IS in row5's bond_id (via ghost row6), absorb_env AUTOMATICALLY absorbs Lambda_cut ✓
- No stub bonds needed! The ghost row6 provides the 4th leg naturally

---

## Implementation Steps

### Step 1: Remove stub bonds
Remove STUB0_BASE, STUB1_BASE logic from:
- Grid construction (no more dummy sites, no more chi_max stub alloc)
- inject_lambda_cut, inject_lambda_boff0 (replace with ghost row PSI reset)
- Forward/reverse sync (no more stub chi injection)
- BP measurement (no more set_norm_bp_msg for stubs)
- chi_alloc=1 for stubs

### Step 2: Add ghost row 6 to Grid 0
Currently GPU1 has ghost row 5 (the existing code). Add symmetric ghost row 6 to GPU0:
- After constructing Grid 0 (FlatRect6x11Grid): add row 6 as ghost (3-legged)
- Ghost row 6 bonds: H bonds (11 sites × 2 H bonds = 10 bonds), boff1 (11 bonds)
- These bonds exist in GPU1's grid; we're mirroring them on GPU0
- Chi for ghost row 6 bonds: synced from GPU1 after each Color 3

### Step 3: Reset ghost PSI after Color 3
After Phase 2 (Color 3) on each GPU:
```cpp
// GPU0: reset ghost row 6 PSI to product state
for (int col=0; col<RECT_6X11_NX; col++) {
    int ghost_site = 6*RECT_6X11_NX + col;
    // Set PSI[ghost_site] to product state (all zeros except first element)
    size_t sz = chi_sz(*grid0, ghost_site) * sizeof(Scalar);
    HIP_CHECK(hipMemset(state0->psi[ghost_site], 0, sz));
    // Set PSI[0,0,...,0,sigma] = 1/sqrt(D) (product state)
    Scalar init = 1.0f / std::sqrt((float)D);
    HIP_CHECK(hipMemcpy(state0->psi[ghost_site], &init, sizeof(Scalar), hipMemcpyHostToDevice));
}
// Similarly for GPU1 ghost row 5
```

### Step 4: Lambda injection becomes ghost PSI encoding
Instead of injecting Lambda_cut into stub messages, encode it in ghost PSI:
- After Color 3 gate: get Lambda_cut from SVD (already in bond messages)
- Set ghost PSI[ghost_site][i_boff1] = Lambda_cut[i_boff1] for the boff1 dimension
- bp_update_norm from ghost side gives Lambda_cut^2 ← CORRECT boundary message

```cpp
// For each ghost row 6 column on GPU0:
// PSI[ghost][i_boff1, sigma=0] = Lambda_cut[i_boff1] / norm
// PSI[ghost][i_boff1, sigma>0] = 0
```

### Step 5: BP measurement
- Ghost rows have chi_alloc=1 (outer loop skips) OR chi_alloc=chi_max (included but PSI=product state)
- Ghost's vertex_scalar: w_XYZ=0, w_I ≈ 0 (Lambda-encoded PSI is normalized to give small w_I)
- Interleaved BP exchange at boff1 boundary: same as current ✓
- set_norm_bp_msg: not needed (ghost PSI encodes the boundary directly)

---

## Key benefit over stub bonds

Stub bonds (current):
- 4-leg PSI at row5 → chi_boff1 × chi_boff0 × D dimensions
- Inflates total_w by O(chi_boff1) → 15-17% residual
- Dummy site gives wrong norm_bp_msg from ghost side

Proper ghost row (proposed):
- Ghost PSI = product state (or Lambda-encoded state) → degree-1 from BP view
- No extra chi dimensions in real row5's PSI → no inflation
- Ghost PSI directly encodes Lambda_cut^2 → correct boundary message

---

## Why one hop is enough (Color 3 reasoning)

Color 3 fires LAST in the step (after 0,1,2). The cut bond (row5→6) is Color 3.
Before Color 3 fires: row6 is in product state (chi=1) for step 1.
After Color 3 fires: only 1 hop of entanglement crosses the cut per step.

For BP exchange:
- 1 hop at the cut → 1 exchange round propagates the full boundary information
- Interleaved BP: 1 sweep + 1 sync = 1 hop propagation ← correct for step 1
- Steps 2+: boundary chi grows → more hops → more exchange rounds (but still manageable)

---

## Current code state

All current stub bond code is in main_pauli_sweep_2gpu_rect11x11.cpp.
The global BP test code (added tonight) should be REMOVED before implementing this.
rect_11x11.hpp is available for reference but not needed for this approach.

Revert: global BP test code, the chi_alloc=1 ghost attempts.
Keep: interleaved BP exchange, set_norm_bp_msg, norm_bp_msg_ptr, bp_norm_sweep_once.

---

## Validation plan

After implementing:
1. Step 1: show 7×7 diamond, compare with 1-GPU → expect exact match for all sites
2. Step 2: show 11×11 grid n(v,2), compare → expect much better than current
3. Check r4c5 step 1: should be EXACTLY 1.0× (no 15% residual)
4. Check r6c5 step 1: should be EXACTLY 1.0× (no 17% residual)

If validation passes → this IS the correct architecture for 2-GPU with exact BP.
