# 2-GPU Boundary Fix: Lambda_cut Trick
## 2026-11-23

### Core insight

In 1-GPU, the Color 2 theta for (row4, row5) already includes Lambda_cut_prev
as an open leg on row5's other side:

  Theta_row5_side = Gamma_row5 × Lambda_H_l × Lambda_H_r × Lambda_cut_prev

After Color 2 SVD, 1-GPU discards the chi_cut dimension from Gamma_row5 (reshapes
to 3-leg). That reshape/discard IS the approximation. In 2-GPU we can avoid it
by storing Lambda_cut on GPU0 explicitly and using it in the theta.

This makes 2-GPU computation IDENTICAL to 1-GPU — both Color 2 and Color 3 see
the full environment (both vertical Lambdas) on row5. No approximation at the boundary.

### Symmetric picture: both GPUs have one missing leg for row5

GPU0's view of row5:
  UP=boff0 ✓ (local)   LEFT ✓   RIGHT ✓   DOWN=boff1 ✗ ← inject Lambda_cut from GPU1

GPU1's view of row5 for Color 3 gate:
  UP=boff0 ✗   LEFT ✗   RIGHT ✗   DOWN=boff1 ✓ (local, cut bond)
  Inject Lambda_boff0 + Lambda_H_l + Lambda_H_r from GPU0

The "summary" (all 4 Lambdas) for row5 is the SAME from both perspectives.
GPU0 owns 3 of them (boff0, H_l, H_r). GPU1 owns 1 (boff1 from gate SVD).
Each injects its known Lambdas to the other → both see the full environment.

### New data: add boff1 to GPU0's grid for row5 sites

The key insight from reading gate.hpp: `absorb_env` ALREADY loops over ALL
bond_id[] entries except cut_dir and absorbs sqrt(Lambda) for each.
No new gate code needed — just add boff1 to row5's bond_id[DOWN] on GPU0.

```cpp
// After constructing grid0 (FlatRect6x11Grid), for each col 0-10:
//   Add bond to grid0.bonds: {id=115+col, site_a=row5*11+col, site_b=-1(virtual),
//                              color=3, chi=1}
//   grid0.sites[row5*11+col].bond_id[DOWN] = 115+col
//   grid0.sites[row5*11+col].bond_local[DOWN] = 3  (4th position)
//   grid0.sites[row5*11+col].degree = 4
//
// Initialize messages for bonds 115-125 on GPU0:
//   state0->messages[bond.msg_from_a()] = {1.0}  (chi=1 diagonal)
//   state0->messages[bond.msg_from_b()] = {1.0}
```

row5 psi buffers automatically become 4-leg via chi_sz (uses bond_id list).
Allocate with chi_max^4 × D for row5 sites.

Similarly, GPU1 needs a temporary 4-leg site descriptor for row5 during Color 3.

### Full step protocol

```
START of step N:
  GPU0: inject Lambda_cut_{N-1} into state0->messages[boff1_col.msg_from_a()]
        (must happen BEFORE frozen_chi is captured, so absorb_env uses correct chi)
        Update grid0->bonds[115+col].chi = chi_cut_{N-1}

Phase 1: Colors 0,1 — GPU0 || GPU1 parallel (H bonds, unchanged)

Phase 2: Color 2 — GPU0 || GPU1 parallel
  GPU0 Color 2 on boff0[col] (row4→5):
    absorb_env for row5 (cut_dir=UP=boff0):
      loops over DOWN=boff1, LEFT, RIGHT
      → automatically absorbs Lambda_cut_{N-1}, Lambda_H_l, Lambda_H_r  ← FREE
    SVD → Gamma_row5' (4-leg: boff0_new × boff1_{N-1} × H_l × H_r × D)
           Lambda_boff0_new, Gamma_row4'
    deabsorb_env for row5 → Gamma_row5' in Vidal gauge (4-leg)
    boff1 chi and lambda UNCHANGED by Color 2

  GPU0 → GPU1 forward sync (after Phase 2):
    Gamma_row5'          (4-leg tensor, chi_boff0_new × chi_cut_{N-1} × chi_H × chi_H × D)
    Lambda_boff0_new[col] (chi_boff0_new vector)        chi_boff0_new int
    Lambda_H_l_row5[col]  (chi_H vector, 10 bonds)
    Lambda_H_r_row5[col]  (chi_H vector, 10 bonds)
    (Lambda data is tiny — chi-length vectors, negligible vs tensor transfer)

Phase 3: Color 3 — GPU0 || GPU1 parallel
  GPU0: fires row1→2, row3→4 (its non-cut Color 3 bonds) — unchanged

  GPU1 Color 3 on boff1[col] (cut bond, row5→6):
    Build temporary 4-leg site descriptor for row5:
      bond_id[UP]=boff0_tmp, bond_id[DOWN]=boff1, bond_id[LEFT]=H_l_tmp, bond_id[RIGHT]=H_r_tmp
      Set tmp bond chis from received Lambda metadata
    absorb_env for row5 (cut_dir=DOWN=boff1):
      absorbs Lambda_boff0_new (injected), Lambda_H_l (injected), Lambda_H_r (injected)
    absorb_env for row6 (cut_dir=UP=boff1):
      absorbs Lambda_row6→7, Lambda_H_l_row6, Lambda_H_r_row6  ← GPU1 local
    SVD → Gamma_row5'' (4-leg), Lambda_cut_new, Gamma_row6''
    deabsorb both sides → Vidal gauge

  GPU1 → GPU0 reverse sync (after Phase 3):
    Gamma_row5''         (4-leg tensor)
    Lambda_cut_new[col]  (chi_cut_new vector)   chi_cut_new int

  GPU0 update:
    psi0[row5*11+col]                    = Gamma_row5''  (4-leg)
    state0->messages[boff1.msg_from_a()] = Lambda_cut_new (ready for next step injection)
    grid0->bonds[115+col].chi            = chi_cut_new    (but NOT injected yet — happens
                                                            at START of next step, after
                                                            frozen_chi is recaptured)

Phase 4: BP
  GPU0: inject Lambda_cut_new FIRST (before BP frozen_chi capture)
        boff1 bonds in GPU0 are READ-ONLY during BP (skip update, keep Lambda_cut_new fixed)
        row5 BP automatically uses all 4 Lambdas via bond_id[DOWN]=boff1 ✓
  GPU1: Lambda_cut_new already in boff1 slot ✓

Phase 5: Measure
  GPU0: rows 0-5. row5 Theta auto-includes Lambda_cut via bond_id[DOWN] ✓
  GPU1: rows 6-10
```

### Why frozen_chi timing matters

absorb_env checks: `if (chi_tens == chi_msg)` → only absorbs when they match.
Both `chi_tens` (from grid.bonds[boff1].chi) and `chi_msg` (from frozen_chi[boff1.id])
must equal chi_cut_{N-1} at the start of Color 2.
→ Inject Lambda_cut_{N-1} AND update grid0->bonds[115+col].chi BEFORE frozen_chi capture.

### What changes in the code

1. After grid0 construction: add 11 stub bonds (115-125) to bond list;
   set row5 bond_id[DOWN], bond_local[DOWN], degree=4.
   Allocate larger psi buffers for row5 (4-leg: chi_max^4 × D).
   Initialize stub bond messages to {1.0}, chi=1.

2. Trotter loop: boff1 stubs not in any color list on GPU0 → no gate fires. No change.

3. Forward sync: add Lambda_boff0_new + Lambda_H_l_row5 + Lambda_H_r_row5 transfer.
   Gamma_row5' is now 4-leg — transfer size increases by factor chi_cut/chi_max.

4. GPU1 Color 3: build temporary site descriptor for row5 with injected Lambdas.
   Gate code unchanged; just needs correct bond_id and messages for row5.

5. Reverse sync: Gamma_row5'' (4-leg) + Lambda_cut_new. Update GPU0 boff1 for next step.

6. BP: mark boff1 bonds as read-only on GPU0 (skip in update loop).
   Inject Lambda_cut_new before BP starts (so BP sees correct chi).

7. No new kernels. absorb_env/deabsorb_env handle degree-4 sites natively (MAX_DEGREE=4).

### Confirmed from gate.hpp

- absorb_env: loops `for d in 0..MAX_DEGREE: if bond_id[d]>=0 && d!=cut_dir: scale by sqrt(lambda)`
  → automatically handles degree-4 row5 once boff1 is in bond_id[DOWN]
- MAX_DEGREE=4 (types.hpp line 88) — interior sites already use 4 bonds
- chi_sz uses bond_id list directly → 4-leg size is automatic
- frozen_chi check `chi_tens == chi_msg` → injection timing is critical (must precede capture)

### What does NOT change

- All other sites: standard 3-leg treatment unchanged
- GPU1 Color 3 on row7→8, row9→10: unchanged
- GPU0 Color 3 on row1→2, row3→4: unchanged
- 1-GPU code: untouched

### Key numbers

boff0 = 60 + 4*11 = 104  (GPU0, row4→5, Color 2)
boff1 = 60 + 0*11 = 60   (GPU1 ghost, cut bond, Color 3)
Row5 sites on GPU0: sites 55-65 (global indices = local indices for GPU0)
11 cut bond columns: col 0-10

### Expected accuracy improvement

Step 1: center (r5,c5) ratio should improve from ~0.68 toward ~1.0
        S (r6,c5) ratio should improve from ~6.45 toward ~1.0
Step 2+: BP should converge (no more delta=4.19 or delta=129 divergence)
         because Lambda_cut is now correctly propagated

### Open question for implementation

In apply_bond_gpu for Color 2 (boff0):
  How is the theta formed? Does it currently include Lambda_cut as environment?
  CHECK: does the existing code absorb ALL adjacent Lambdas or only the bond's Lambdas?
  If it already absorbs Lambda_cut_prev (from boff1 messages), the fix may be minimal —
  just ensure GPU0 has the correct Lambda_cut in its boff1 message slot for row5.

This would reduce the fix to: inject lambda_cut_stored into GPU0's BP message slot
for boff1 (row5 side) BEFORE Color 2 fires, in addition to after (for measurement).
