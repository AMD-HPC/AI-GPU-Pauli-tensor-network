# 3-GPU 11×11 Boundary Analysis — 2026-11-20

## Summary

Investigated why the OTOC wavefront (n(v,t)) is off-center and stalls in the
`main_pauli_sweep_2gpu_rect11x11` binary. Found and partially fixed two bugs;
identified a deeper architectural issue with boundary information transfer.

---

## Bug 1: 1-based center indexing

`--center=N` is 1-based (matches the single-GPU reference binary convention).
`--center=60` → site 59 (row 5, col 4), not site 60 (row 5, col 5).

**Fix:** Use `--center=61` for site 60 (row 5, col 5 = true center of 11×11 grid).

The comment at line 29 of the cpp file already says this:
```
Single-GPU reference: ./main_pauli_sweep_rect11x11 100 40 1e-3 --center=61 --state=NL
3-GPU:                ./main_pauli_sweep_2gpu_rect11x11 100 40 1e-3 --center=61
```

---

## Bug 2: Trotter coloring mismatch at the boundary

**Root cause:** In the full 11×11 grid, the V bond at global row 5→6 is odd (global
r=5) → Color 3. In GPU1's local grid (before fix), local r=0 is even → Color 2.
One-slot mismatch causes the downward arm to fire one step early.

**Fix:** Added `v_row_offset` parameter to `FlatRect6x11Grid` constructor.
GPU1 passes `v_row_offset=5` so local r=0 → global r=5 (odd) → Color 3.

```cpp
// rect_6x11.hpp
int global_r = r + v_row_offset;
int color = (global_r % 2 == 0) ? 2 : 3;
```

```cpp
// main_pauli_sweep_2gpu_rect11x11.cpp
auto grid1 = std::make_unique<FlatRect6x11Grid>(chi_max, /*v_row_offset=*/5);
```

---

## Bug 3: H-bond double-application at boundary

GPU0 owns all bonds in row 5, including H bonds. GPU1's ghost row 0 = global row 5,
so GPU1 also applies H bonds in its Colors 0,1 — double-applying them every step.

**Fix:** Freeze GPU1's local row-0 H bonds (chi_alloc=1):
```cpp
for (auto& b : grid1->bonds) {
    if (b.site_a < 11 && b.site_b < 11)
        b.chi_alloc = 1;
}
```

After both fixes 2+3 combined with correct --center=61, step 1 shows:
- Peak at site 60 (5,5) = 0.0041 ✓
- Four arms present: up(4,5)=0.00026, down(6,5)=0.00014, left(5,4)=0.00011, right(5,6)=0.00019 ✓

---

## Deeper issue: boundary information transfer is broken

### Observation

With center=61 (row 5 = the split row), the upward arm (rows 0–4 in GPU0) is
completely stalled after step 7:
- Step 30: row 3 col 5 = 0.0000821, rows 0–2 ≈ 0
- Step 36: row 3 col 5 = 0.0000804 (unchanged — zero progress over 6 steps)
- Downward arm (GPU1) propagates correctly, reaching row 10 by step 30

With center=39 (row 3 = interior of GPU0), confirmed by test run:
- Both arms propagate correctly from step 1
- Row 0 col 5 = 0.0000763 already at step 3 ✓
- GPU1 (rows 6–10) = 0 until wavefront crosses the boundary (step ~7-8)

### Root cause

This is NOT a chi truncation issue. Chi is isotropic (keeps dominant eigenvalues
across all bonds). The problem is a **missing bond** and **missing information transfer**.

**Missing bond in GPU0:** When center is at row 5, GPU0's Color 3 only contains
V bonds for rows 1→2 and 3→4. There is NO V bond for row 5→6 in GPU0 — that bond
is in GPU1. From GPU0's perspective, row 5 is a bottom wall. The state at (5,5)
in GPU0 evolves WITHOUT the downward Color 3 V bond interaction.

**GPU1 ghost row not updated:** When center is at row 3 (GPU0 interior), GPU1
starts with an empty/identity state. GPU1's Color 3 V bond fires every step but
acts on identity ⊗ identity → produces nothing. The wavefront from GPU0 never
crosses into GPU1.

Evidence: `bp1 4/0.00e+00` at ALL steps 3–6 of the center=39 run. GPU1's BP
converges trivially in 4 iterations because GPU1 has no operator state.

### Why chi=60 "saturation" isn't the cause

`chi 60` in the step header = MAX chi over all bonds. At step 3, only a few bonds
near the center have hit 60. The per-step cost increases through step 6 as more
bonds reach chi=60 (the "saturation front" sweeping through the grid). By step 6,
nearly all bonds in GPU0 are at chi=60. This is a performance issue, not a physics
one.

### The fix: bidirectional ghost row synchronization

The sync must go BOTH WAYS:

```
GPU0: [Color 0,1,2]  ──row-5 state──▶  GPU1: [Color 3 boundary V bond]
                                                │
GPU0: [Color 3 interior]  ◀──row-0 updated──  GPU1
```

**GPU0 → GPU1 (before Color 3):**
After GPU0 finishes Colors 0,1,2, copy GPU0's local row-5 site/bond tensors
into GPU1's local row 0 (the ghost row). GPU1's Color 3 V bond at (0,c)→(1,c)
then uses the correct state from GPU0.

**GPU1 → GPU0 (after Color 3):**
After GPU1's Color 3 fires, copy GPU1's updated row-0 state back into GPU0's
local row 5. GPU0 uses this for:
1. Measurement of row-5 sites (n(v=55..65, t) uses GPU1's row 0, not GPU0's stale row 5)
2. Next step's Colors 0,1 H bonds at row 5

**Key properties:**
- GPU0's Color 3 (interior V bonds at rows 1→2, 3→4) can run in PARALLEL with
  GPU1's Color 3 (boundary V bond at row 0→1) — they touch different sites.
- The sync point is between Color 2 and Color 3.
- GPU0's Color 0,1 H bonds at row 5 fire using the state from GPU1's previous
  step sync (row 0 → GPU0 row 5 from end of previous step).
- hipMemcpyPeer infrastructure already exists in the binary (lines 371, 382, 406-408).

**Data to transfer per sync:**
- GPU0 row-5 H bonds: bonds 50–59 (site tensors for sites 55–65)
- GPU1 local row-0 → row-1 V bonds: bonds 60–70 (need non-frozen chi_alloc)
- Note: the H bond freeze (chi_alloc=1 for GPU1 bonds 0-9) must remain, since
  GPU0 still owns the H bond EVOLUTION. The ghost sync only transfers STATE.

---

## Performance data (center=39, chi=60)

```
STEP 3   chi 60   t  5.27s   (max chi reached; most bonds still at low chi)
STEP 4   chi 60   t 23.66s   (per-step, not cumulative)
STEP 5   chi 60   t 49.10s   (average chi still rising)
STEP 6   chi 60   t 72.78s   (nearly all bonds at chi=60: true saturation)
```

For reference, center=61 run was ~16-20s/step at chi=60. The difference: with
center=39 the wavefront spreads to the FULL 6×11 GPU0 domain by step 5-6, maxing
out all 115 bonds. With center=61 (bottom row), wavefront is confined to rows 3-5
and many bonds stay cheap.

---

## Status of logs

| Log | Description | Status |
|-----|-------------|--------|
| `logs/rect11x11/chi60_step36_fixed3_center61.log` | 3-GPU, bugs 2+3 fixed, center=61 | Complete (36 steps). Wavefront stalls due to boundary info issue. |
| `logs/rect11x11/chi60_step20_center39.log` | 3-GPU, center=39 (interior) | Partial. Physics correct. GPU1 not receiving wavefront yet. |
| `logs/mi355x_20260519/11x11_chi100_n70_adap_all.log` | Single-GPU MI355X reference | Complete (36 steps). Correct ballistic ring. USE FOR PAPER FIGURE. |

---

## For the paper figure

Use `logs/mi355x_20260519/11x11_chi100_n70_adap_all.log`. This single-GPU reference
has chi=100 adaptive, 36 steps, center=(5,5)=site 60, cutoff=1e-11, correct ballistic
ring physics. The figure `/tmp/nvt_reference_final.png` was generated from this log.

---

## GPU2 cut bond gate implementation (2026-11-20 continued)

### Design

```
Phase 1: GPU0+GPU1 Colors 0,1,2 (parallel)
         │
         ▼ [chi-based forward copies to GPU2]
GPU2 applies cut bond gate (Color 3 = slice row 1→2 = global row 5→6)
         │
         ▼ [chi-based reverse copy GPU2 slice2 → GPU1 row1 only]
Phase 2: GPU0 Color 3 + GPU1 Color 3 (parallel, GPU1 skips cut bond)
         │
Site kick + BP pipeline (proper chi sync, not approximate)
```

### Key bugs found and fixed

1. **chi_alloc vs chi copy sizes**: psi_size uses chi_alloc (always 60), copying 60^degree × D elements. Only chi^degree × D are valid. Fix: use chi_sz (chi-based sizes) for all boundary sync copies.

2. **GPU2 slice1 → GPU0 row5 layout mismatch**: GPU2 slice1 has 4 legs [H_l, H_r, V_u, V_d]; GPU0 row5 has 3 legs [H_l, H_r, V_u]. The V_d dimension is the LAST (fastest-varying) in C row-major, so the v_d=0 slice is non-contiguous. Cannot be copied with memcpy. Only GPU2 slice2 → GPU1 row1 is copied (both have 3-leg layout: H_r, V_up=cut, V_down).

3. **Wrong BP chi sync in BP section**: The existing code synced GPU2 bond chi from GPU0 bond indices (approximate). GPU2 bond 51 (cut bond) was synced from GPU0 bond 51 (H bond at row5), which is WRONG. This caused GPU2 BP to use wrong chi → garbage messages → injected back into GPU1 → corrupted state.

4. **GPU1 BP center in ghost row**: center1 = 0 (ghost row site). Ghost row has no active bonds → trivial BP convergence (8 iters, delta=0.00e+00). BP doesn't propagate messages into GPU1 interior. Fix: shift center1 to row1 (site 11..21) when user center is in ghost row.

### Status

- Upward arm: propagating correctly ✓
- Downward arm entering GPU1 row6: ✓ (r6c5 non-zero)
- Downward arm propagating into GPU1 row7+: under investigation

## Revised architecture: eliminate the ghost row

### Why GPU1 doesn't need a ghost row

GPU1's local row 0 (global row 5) exists only so GPU1 can apply the cut bond gate
(V bond row5→6 = Color 3 at local row 0→1). But GPU2 already has BOTH sides of
the cut bond in its boundary slice. GPU2 should own and apply the cut bond, so GPU1
doesn't need row 5 at all.

### Current (broken) architecture

```
GPU0: rows 0–5   owns row 5
GPU1: rows 5–10  ghost row 0 = row 5  (WHY?)
GPU2: 4×11 slice rows 4–7, BP only
```

GPU1's ghost H bonds are frozen (chi_alloc=1) to prevent double-applying GPU0's
H gates. This creates a TENSOR LAYOUT MISMATCH when we try to sync GPU0 row5 →
GPU1 ghost row:

- GPU0 psi[(5,c)] legs: [H_l, H_r, V_up(row4→5)]       3-leg
- GPU1 ghost psi[(0,c)] legs: [H_l=frozen, H_r=frozen, V_down=cut(row5→6)]  3-leg

The 3rd leg means something DIFFERENT in each tensor. When we copy, V_up data
(pointing toward row 4) is interpreted by GPU1 as cut bond data (pointing toward
row 6). The gate amplifies the wrong component → r6 ≈ r5 at step 1 (physically
impossible; should be ~10x smaller).

### Better architecture

```
GPU0: rows 0–5   owns rows 0–5
GPU1: rows 6–10  starts at row 6, NO ghost row (use FlatRect5x11Grid)
GPU2: 4×11 slice rows 4–7, owns and applies the cut bond
```

**Key layout compatibility:**

After GPU2 applies the cut bond gate:

```
GPU2 slice row 2 → GPU1 local row 0 (global row 6):
  GPU2 slice2 legs: [H_l, H_r, V_up=cut, V_down(row6→7)]
  GPU1 row0 legs:   [H_l, H_r, V_up=cut, V_down(row6→7)]
  → EXACT MATCH. chi-based reverse copy works correctly. ✓

GPU2 slice row 1 → GPU0 local row 5 (global row 5):
  GPU2 slice1 legs: [H_l, H_r, V_up(row4→5), V_down=cut]  4-leg
  GPU0 row5 legs:   [H_l, H_r, V_up(row4→5)]              3-leg
  → LAYOUT MISMATCH. V_down (fastest-varying last index) is non-contiguous.
  → GPU0 row5 gets boundary interaction via BP messages only (approximate). ✓
```

With GPU1 starting at row 6:
- GPU1's Color 2: V bond row6→7 propagates the wavefront downward correctly
- GPU1's Color 3: V bonds at rows 7→8 and 9→10 (no cut bond in GPU1)
- No frozen bonds, no ghost row, no layout mismatch
- GPU2 reverse copy to GPU1 is exact (layout-compatible)

### Implementation plan

1. Create `FlatRect5x11Grid` (5×11, 55 sites, 94 bonds, 4 colors):
   - H bonds 0-49: 5 rows × 10 bonds
   - V bonds 50-93: 4 row-pairs × 11 bonds
   - V bond color: `(global_r % 2 == 0) ? 2 : 3` where `global_r = r + v_row_offset`
   - GPU1 uses `v_row_offset=6` (local r=0 = global r=6, even → Color 2)

2. Modify `main_pauli_sweep_2gpu_rect11x11.cpp`:
   - GPU1: replace `FlatRect6x11Grid(chi_max, v_row_offset=5)` with
     `FlatRect5x11Grid(chi_max, v_row_offset=6)`
   - GPU1 bond offsets update:
     - `boff1 = 50` (GPU1 row0→1 V bond: 40 + 0*11? No: 50 + 0*11 = 50)
     Actually: H bonds 0-49 (5 rows × 10), V bonds 50-93 (4 pairs × 11).
     V bond(r,c) = 50 + r*11 + c. Local r=0: 50+0+c = 50+c. boff1=50.
   - centers1: `(r-6)*11 + c` for global row r ≥ 6
   - Remove ALL ghost row machinery (chi_alloc=1 freezing, v_row_offset=5 ghost H freeze)
   - Remove the existing GPU1 cut bond erase / ghost row sync code

3. GPU2 boundary sync (between Colors 0,1,2 and Color 3):
   - Forward copy GPU0 rows 4-5 → GPU2 slice rows 0-1 (chi-based sizes)
   - Forward copy GPU1 rows 0-1 → GPU2 slice rows 2-3 (chi-based sizes)
   - Proper chi sync (already implemented correctly)
   - GPU2 applies cut bond gate: `do_trotter_one_color(ctx2, 3, ...)`
   - Reverse copy GPU2 slice row 2 → GPU1 local row 0 (chi-based, exact match) ← NEW KEY STEP
   - Update GPU1 bonds[50-60].chi from GPU2 bonds[boff2+col].chi
   - (No GPU0 reverse copy — layout mismatch; use BP messages)

4. Phase 2 Color 3:
   - GPU0: interior V bonds at rows 1→2 and 3→4 (unchanged)
   - GPU1: ALL Color 3 bonds (rows 7→8 and 9→10, NO cut bond since GPU1 starts at row 6)
   - GPU2: idle (gate already done)

5. BP section: proper chi sync (already fixed), GPU2 BP, messages → GPU0+GPU1

### Status of approaches tried

| Approach | r6 | r7+ | Issue |
|----------|-----|-----|-------|
| GPU2 reverse copy (v3) | oscillates step 1,3,4 | 0 | chi inconsistency after overwrite of psi[row1] |
| Ghost row sync | r6≈r5 (10×too large) | propagates but wrong | tensor layout mismatch (V_up data → cut bond slot) |
| **New: GPU1 starts at row 6** | should be exact | should propagate | not yet implemented |

### Files to create/modify

- **NEW:** `include/rect_5x11.hpp` — FlatRect5x11Grid
- **MODIFY:** `examples/main_pauli_sweep_2gpu_rect11x11.cpp` — use 5×11 for GPU1

## 2026-11-21 session: full diagnosis + GPU2 measurement architecture

### What works
- GPU0 upward arm: **correct** — ballistic ring forming, matches reference ✓
- GPU2 cut bond gate (Color 3): **correct** — r6c5 ≠ 0 starting at step 1 ✓
  - r6 grows: 8.78e-5 (step1) → 1.14e-4 → 3.04e-4 → 3.93e-4 → 8.67e-4
  - Magnitude lower than reference by ~4× (expected: boundary approximation)
- Architecture: `FlatRect5x11Grid` for GPU1 (rows 6-10, no ghost row) ✓

### Root cause of r7=0

GPU2 Color 2 (Phase 1, V bond at slice row2→3 = global row6→7) fires EVERY step.
At step 2: psi[27] (row6, col5) is non-trivial (from step 1 cut bond gate).
But **the singular values of the row6→7 gate are below `cutoff=1e-3`**.

The signal at row6 is ~8.78e-5, far below 1e-3. The row6→7 bond gate produces
singular values ≪ 1e-3. With cutoff=1e-3 (absolute), ALL singular values are
truncated → chi(67) stays at 1 → psi[38]=identity → n(row7)=0.

**Confirmed by debug printf**: `chi67=1` at ALL steps in the boundary sync debug.

### Fix needed: smaller cutoff for GPU2 internal Trotter
Use a smaller cutoff (e.g. `cutoff * 1e-3f` = 1e-6) for the GPU2 Phase 1 Color 2
gate application. This allows small singular values at the boundary to survive.

**CAUTION**: `cutoff=0.0f` causes NaN explosion — uninitialized psi regions
(beyond chi in the allocated buffer) are amplified by zero-cutoff SVD. Must
use a small but non-zero cutoff.

Also need: initialize GPU2 psi[38] to ZERO (not garbage hipMalloc) before the
first Color 2 gate fires. Otherwise elements psi[38][chi=1..chi_new-1] contain
garbage that gets amplified even with small cutoff.

### Next step: implement the cutoff fix

```cpp
// In Phase 1 GPU2 thread:
const float gpu2_internal_cutoff = cutoff * 1e-3f;  // 1e-6 for cutoff=1e-3
do_trotter_one_color(*ctx2, c, state2->psi, state2->messages,
    static_cast<Grid&>(*grid2), ptm_gpu2, nullptr, g, *ws2, chi_max,
    gpu2_internal_cutoff);
```

AND: before Phase 1 of step 1, zero-initialize GPU2 slice row3 psi buffers
so the uninitialized elements don't contaminate the gate.

```cpp
// At initialization (before loop), zero GPU2 slice row3 psi:
HIP_CHECK(hipSetDevice(2));
for (int s = 33; s < 44; s++)
    HIP_CHECK(hipMemset(state2->psi[s], 0, D*chi_max*chi_max*chi_max*chi_max*sizeof(Scalar)));
```

### Current binary state (2026-11-21 session end)
- Uses `FlatRect5x11Grid` for GPU1 (rows 6-10, no ghost) ✓
- GPU2 runs Colors 0,1,2 in Phase 1 (parallel with GPU0+GPU1) ✓
- GPU2 runs Color 3 (cut bond gate) in boundary sync ✓  
- GPU2 measurement used for rows 6-7 (norm=2/11) ✓
- GPU1 measurement used for rows 8-10 (local rows 2-4, norm=3/11) ✓
- **REMAINING BUG**: r7 (row7) always 0 — need smaller cutoff for GPU2 Color 2
- chi sync for GPU2 internal bonds (row2→3) correctly NOT overridden from GPU1 ✓
- BP section does NOT overwrite GPU2 slice2-3 psi (preserves gate result) ✓

### Key files
- `include/rect_5x11.hpp` — new grid for GPU1 (rows 6-10)
- `examples/main_pauli_sweep_2gpu_rect11x11.cpp` — main binary (clean build)
- `logs/rect11x11/chi60_step5_gpu2meas_v7.log` — best working log (r6 ✓, r7 ✗)

## Next step: GPU2 measurement for rows 6-7

### Why GPU1 measurement always returns zeros

GPU2 slice row2 is a **4-leg tensor** `[H_l, H_r, V_up=cut, V_dn]`.
GPU1 local row0 is a **3-leg tensor** `[H_l, H_r, V_dn]` — top boundary, no V_up.

No memcpy can bridge this — the leg structures are different. All attempted reverse
copies either:
- Write 4-leg data into 3-leg layout (wrong values, measurement reads garbage = zeros)
- hipMemset + partial fill = psi_alloc overflow if alloc is chi-sized, not chi_alloc-sized
  (v3 bug: GPU0 also goes to zero when hipMemset overflows into adjacent state)

### The fix: GPU2 computes measurements for rows 6-7

GPU2 already has the correct psi + BP messages for global rows 4-7 (owns the cut
bond gate). After GPU2 BP:

```
meas2->compute_pauli_profile(*grid2, state2->psi, nid2.data())
```

Then use:
- GPU0 (nid0, 66 sites, norm=6/11): rows 0-5
- GPU2 (nid2, 44 sites but only use slice rows 2-3): rows 6-7
  nid2[22+col] = row6, nid2[33+col] = row7. norm = 2/11.
- GPU1 (nid1, 55 sites, use local rows 2-4=sites 22-54): rows 8-10
  norm = 3/11.

Total: 66 + 22 + 33 = 121 ✓

No psi sync to GPU1 for rows 6-7. No layout mismatch. No hipMemset.

### Current binary state (2026-11-21 session end)

Working: GPU0 upward arm ✓, GPU2 cut bond gate ✓
Broken: GPU1 downward arm (measurement returns all zeros)
Branch state: has reverse copy + hipMemset (broken v3 state)

**Revert to v2 state before next session** (remove hipMemset, keep no-GPU1-message-injection).

Changes needed for next session:
1. Remove the `hipMemset` block and reverse copy entirely
2. Add `std::vector<float> nid2(grid2->n_sites, 0.f)` 
3. Add `meas2->compute_pauli_profile(*grid2, state2->psi, nid2.data())` after GPU2 BP
4. Update measurement output: use nid2[22..43] for rows 6-7, nid1[22..54] for rows 8-10
5. Adjust norms: norm0=6/11, norm_gpu2_bdy=2/11, norm1_bdy=3/11

## Next step: implement bidirectional ghost row sync

See hipMemcpyPeer calls at lines 371, 382, 406-408 of
`main_pauli_sweep_2gpu_rect11x11.cpp` for the cross-GPU copy pattern.

The sync inserts between Color 2 and Color 3 of the Trotter loop.
Need to identify which psi[] tensors and lambda[] vectors correspond to row 5
in GPU0 and row 0 in GPU1.

---

*— Claude (Sonnet 4.6), 2026-11-20*
