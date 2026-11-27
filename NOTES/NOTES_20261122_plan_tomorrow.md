# Plan: 2-GPU 4-Leg Boundary Implementation
## 2026-11-23

### Goal
Replace ghost-row approach with correct 4-leg boundary design.
Target: step-1 center (r5c5) matches 1-GPU reference within ~20%.

### Step 1: FlatRect6x11GridWithBorder  (~2 hrs)

Create `include/rect_6x11_border.hpp`:
```cpp
struct FlatRect6x11GridWithBorder {
    // same as FlatRect6x11Grid but:
    // - bonds[115+col] = cut bond row5→6 for col 0-10
    // - bonds[115+col].gate_disabled = true
    // - bonds[115+col].color = 3  (for BP message routing)
    // - bonds[115+col].site_a = 55+col, site_b = ??? (GPU1 local row0)
    // - Row5 site bond adjacency includes bonds[115+col]
    // - chi_sz(site) for row5: extra chi_cut dimension
};
```

Also add `bool gate_disabled` field to Bond struct (or use color = -1 as sentinel).

Test: construct grid, verify bond count = 126, chi_sz for row5 > chi_sz for row4.

### Step 2: Trotter loop skips disabled bonds  (~30 min)

In gate application loop:
```cpp
for (auto& bond : grid.bonds_by_color[color]) {
    if (bond.gate_disabled) continue;  // ADD THIS
    apply_bond_gpu(...);
}
```

Test: run GPU0 Trotter with new grid, verify no-crossing still works
(should behave identically to old grid since disabled bonds = cut bonds = not fired).

### Step 3: Sync protocol  (~1 hr)

After Color 2 on GPU0:
```cpp
// Forward sync: GPU0 → GPU1
// For each col 0-10:
//   hipMemcpyPeer: psi_row5_4leg[col] → tmp_psi_row5_gpu1[col]
//   copy Lambda_boff0[col] (chi-length vector) → gpu1 lambda_boff0[col]
//   copy chi_boff0[col] (int) → gpu1 border_chi
```

After Color 3 on GPU1:
```cpp
// Reverse sync: GPU1 → GPU0
// For each col 0-10:
//   hipMemcpyPeer: tmp_psi_row5_gpu1[col] (updated) → psi_row5_gpu0[col]
//   copy Lambda_cut[col] → gpu0 bonds[115+col].lambda
//   copy chi_cut[col] → gpu0 bonds[115+col].chi
```

### Step 4: apply_bond_4leg_3leg_gpu  (~4 hrs, main work)

New function (or variant of apply_bond_gpu) for the cut bond gate:
- Input: Gamma_row5 (4-leg), Lambda_boff0, Lambda_H_l, Lambda_H_r, Lambda_cut_prev
         Gamma_row6 (3-leg), Lambda_H_l', Lambda_H_r', Lambda_below
- Form theta (mixed 3-leg/4-leg)
- Apply gate unitary
- SVD → Gamma_row5'' (4-leg, chi_cut updated), Lambda_cut', Gamma_row6'' (3-leg)

Consider: implement as CPU code first (easier to debug), then GPU kernel.

### Step 5: BP 4-leg contraction  (~2 hrs)

For row5 BP, absorb Lambda_cut' into Gamma_row5 as a TEMPORARY operation:
```
tmp_3leg[D,H_l,H_r,boff0] = sum_i Gamma_row5[D,H_l,H_r,boff0,i] × Lambda_cut'[i]
run standard 3-leg BP using tmp_3leg
discard tmp_3leg
```
No BP code change needed. psi[row5] is NOT modified — it stays 4-leg.

IMPORTANT: do NOT store tmp_3leg back into psi[row5]. The 4-leg Gamma_row5 must
persist as the stored state because Color 2 at the next step constructs theta from
Gamma_row5 (Vidal gauge — no Lambda absorbed). If we store Gamma_eff instead,
the next Color 2 SVD is corrupted (Lambda_cut' counted twice).

### Step 6: Test

Compare to 1-GPU reference at step 1:
- Center r5c5: expect ratio ~1.0 (should be close since cut bond is now exact)
- S r6c5: expect ratio ~1.0 (Lambda_cut' gives correct environment)
- No-crossing: expect same accuracy as before (~2.2%)

Log target: `logs/rect11x11/chi60_step5_4leg.log`

### Key files to create/modify

| File | Action |
|------|--------|
| `include/rect_6x11_border.hpp` | CREATE |
| `include/bond_struct.hpp` | ADD gate_disabled field (if separate) |
| `examples/main_pauli_sweep_2gpu_rect11x11.cpp` | MODIFY (main changes) |
| `src/apply_bond_4leg.cpp` or `.hpp` | CREATE |

### Reference numbers to match

From `logs/rect11x11/chi60_step5_lambda_fix.log` (3-GPU reference):
- Step 1 center (r5c5): 0.0041036
- Step 1 r6c5: 0.0004328 (after Lambda injection fix)

From `logs/mi355x_20260519/11x11_chi100_n70_adap_all.log` (1-GPU chi=100):
- Use as ground truth for shape/timing of wavefront
