# 4-Leg Boundary Design for 2-GPU 11×11
## 2026-11-22

### Core insight: row5 is a 4-legged site

The boundary site (row5, any col) has 4 bonds:
- H_left, H_right (horizontal)
- V_up: boff0 (row4→5, Color 2, owned by GPU0)
- V_down: cut bond (row5→6, Color 3, owned by GPU1)

Both 2-GPU and 3-GPU approaches fail when they force this 4-legged site
into a 3-legged tensor slot. The ghost-row approach picks V_down and throws
away V_up. The reverse PSI copy sends V_down data to a slot GPU0 reads as V_up.

### Why Color 0,1,2 on GPU0 are also incomplete

BP message on boff0 (V_up at row5) = contract(Gamma_row5, msg_H_l, msg_H_r, msg_cut_down)

GPU0 doesn't have msg_cut_down. Its BP at row5 converges to the wrong Lambda_boff0,
which then propagates errors into all rows 0-4. This is why BP diverges at steps 2-3
when the wavefront reaches the boundary: the row5 environment is structurally incomplete.

### Lambda_cut' IS the BP message

After the Color 3 (cut bond) SVD, Lambda_cut' = singular values at the cut bond.
This IS the optimal rank-chi summary of everything on GPU1's side — it's exactly
the BP message for that bond. No cross-boundary BP iteration needed.
GPU0 injects Lambda_cut' as a FIXED boundary condition → local BP solves correctly.
GPU1 has Lambda_cut' naturally in boff1 slot from the SVD.

### Correct Trotter ordering (Option 2)

```
Phase 1:  Colors 0,1       — GPU0 || GPU1 (parallel)
Phase 2:  Color 2          — GPU0 || GPU1 (parallel)
          GPU0→GPU1 sync:  4-leg psi[row5] + Lambda_boff0 (11 col × tensor)
Phase 3:  Color 3          — GPU0: fires row1→2, row3→4 (its non-cut bonds)
                             GPU1: fires row5→6 (cut) + row7→8 + row9→10 (all parallel)
          GPU1→GPU0 sync:  4-leg psi[row5]'' + Lambda_cut' (11 × chi vectors)
          GPU0: update psi[row5], inject Lambda_cut' as fixed boundary msg
Phase 4:  BP (GPU0 local, GPU1 local — no cross-GPU iteration)
Phase 5:  Measure
```

Option 1 (GPU1 fires partial Color 3, then sync, then cut) breaks Trotter ordering
because cut bond would fire after other Color 3 bonds instead of simultaneously.

### New grid: FlatRect6x11GridWithBorder

GPU0 uses a modified 6×11 grid:
- 66 sites (rows 0-5), same as before
- 115 bonds (60 H + 55 V), same as before
- + 11 "stub" bonds (index 115-125): row5→6 cut bonds, `gate_disabled = true`
- Row5 sites (55-65): adjacency includes stub bond → 4-leg tensor
- chi_sz(site) for row5: D × chi_H_l × chi_H_r × chi_boff0 × chi_cut

Trotter loop change: `if (bond.gate_disabled) continue;`

GPU1 uses FlatRect5x11Grid (rows 6-10, no ghost row). It receives 4-leg psi[row5]
in a temporary device buffer for the cut bond gate only.

### New gate function: apply_bond_4leg_3leg_gpu

For Color 3 cut bond on GPU1:
```
Theta = [Lambda_boff0 × Lambda_H_l × Lambda_H_r × Lambda_cut_prev] × Gamma_row5(4-leg)
         × Lambda_cut × Gamma_row6(3-leg) × [Lambda_H_l' × Lambda_H_r' × Lambda_below']
```
SVD output:
- Gamma_row5''(4-leg): chi_boff0 unchanged, chi_cut = chi_cut_new
- Lambda_cut_new (1D vector, length chi_cut_new)
- Gamma_row6''(3-leg): chi_cut_new V_up leg

### BP 4-leg contraction for row5

GPU0 BP message update at row5 for boff0:
```
msg_boff0 = contract(Gamma_row5, msg_H_l, msg_H_r, msg_cut=Lambda_cut'_injected)
```
The injected Lambda_cut' is treated as FIXED (not updated by GPU0 BP).
GPU0 runs local BP until convergence; GPU1 runs local BP until convergence.
No cross-GPU iteration.

### Implementation stages

1. FlatRect6x11GridWithBorder + chi_sz override + disabled bond flag  (~50 lines)
2. Sync protocol: forward 4-leg psi[row5] + Lambda_boff0, reverse psi[row5]'' + Lambda_cut'
3. apply_bond_4leg_3leg_gpu kernel (main new code)
4. BP 4-leg contraction for row5

### Code state at end of session 2026-11-22

- main_pauli_sweep_2gpu_rect11x11.cpp: 3-GPU code, working but ghost row approach
- 1-GPU code (main_pauli_sweep.cpp): CLEAN, untouched
- New 4-leg approach: not yet implemented — this is tomorrow's work
