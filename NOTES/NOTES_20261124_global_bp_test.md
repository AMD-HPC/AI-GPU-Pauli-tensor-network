# Global BP Test — Plan
## 2026-11-24 (implement in ~1 hr)

## Purpose

Decouple Trotter gate error from BP measurement error.

**The question**: After 2-GPU Trotter, do the PSIs at all 11×11 sites match 1-GPU?
Or is there an approximation in the gates themselves?

**Test protocol**:
1. Run 2-GPU Trotter as usual (Colors 0-3, PSI sync, Lambda injection)
2. Assemble all 121 PSIs onto one GPU (GPU0: rows 0-5, GPU1: rows 6-10)
3. Run FULL GLOBAL bp_converge_norm on the 11×11 grid (no domain split)
4. Measure n(v,t) for all sites

If result matches 1-GPU exactly → Trotter is correct, all previous errors were BP.
If result still differs → Trotter PSIs differ from 1-GPU (gate approximation exists).

---

## Expected outcome

The Trotter gates are identical to 1-GPU by construction:
- Color 0,1: H bonds, fully independent on each GPU ← exact ✓
- Color 2: boff0 on GPU0, same gate with same environment ← exact ✓
- Color 3: boff1 on GPU1, using Lambda_boff0 from GPU0 (inject_lambda_boff0)
  → For step 1, boff0 Lambda IS the same as 1-GPU's boff0 Lambda ← exact ✓

So the global BP test should confirm: **global BP = exact 1-GPU result**.

The remaining step 2 errors (r5c5=15 vs 9, r6c5=2 vs 6) would then be entirely from
the interleaved BP approximation, not from the Trotter gates.

---

## Implementation

### Step 1: Allocate 1-GPU grid and measures on GPU0

We need an 11×11 grid covering all rows. This already exists in the 1-GPU code.
Options:
  A) Include rect_11x11.hpp (if it exists) or build one programmatically
  B) Use the two 6×11 grids and remap bond indices to global indices
  C) Simplest: allocate a FlatRect11x11Grid on GPU0 (create this new class)

Actually: the full 11×11 grid = rows 0-5 (GPU0's bonds) + rows 6-10 (GPU1's bonds)
mapped to global indices. This is what main_pauli_sweep_rect11x11 uses. We can
reuse that grid class if it's already compiled.

**Simplest approach** (no new grid class needed):
- Use grid0 (6×11, rows 0-5) for GPU0's PSIs → already correct
- Use a temporary 11×11 Measures object initialized with the GLOBAL grid
- Create the global grid by combining grid0's bonds with grid1's bonds (remapped)

Actually even simpler: since main_pauli_sweep_rect11x11 already works, we can:
1. Add `--global-bp` flag to main_pauli_sweep_2gpu_rect11x11
2. When flag is set: after Trotter, run the global BP measurement pass

### Step 2: Assemble PSIs

```cpp
// Global PSI vector: 121 sites
std::vector<Scalar*> global_psi(global_grid->n_sites, nullptr);

// GPU0's PSIs (rows 0-5, sites 0-65): already on GPU0
for (int s = 0; s < 66; s++)
    global_psi[s] = state0->psi[s];  // device pointer, GPU0

// GPU1's PSIs (rows 6-10, local sites 11-65 = global sites 66-120):
for (int r = 1; r <= 5; r++) {           // GPU1 local rows 1-5
    for (int c = 0; c < RECT_6X11_NX; c++) {
        int local_site = r*RECT_6X11_NX + c;        // GPU1 local
        int global_site = (r+5)*RECT_6X11_NX + c;   // 11×11 global (rows 6-10)
        // Copy PSI from GPU1 to GPU0
        size_t sz = chi_sz(*grid1, local_site) * sizeof(Scalar);
        Scalar* buf; HIP_CHECK(hipMalloc(&buf, sz));  // allocate on GPU0
        HIP_CHECK(hipMemcpyPeer(buf, 0, state1->psi[local_site], 1, sz));
        global_psi[global_site] = buf;
    }
}
```

Memory at chi=20: ~212 MB total (mostly 4-leg interior sites at 2.56 MB each).
Fits easily on MI100 (32 GB). ✓

### Step 3: Global BP + measure

```cpp
// Use the 11×11 grid (from rect_6x11_combined or the existing reference grid)
// and a fresh Measures object on GPU0
Measures global_meas(handle0, *ws0_global);
global_meas.bp_converge_norm(*global_grid, global_psi, 100);
std::vector<float> nid_global(global_grid->n_sites, 0.f);
global_meas.compute_pauli_profile(*global_grid, global_psi, nid_global.data(), true);
// Output: same 121-value PAULI_NL format as 1-GPU reference
```

### Step 4: What global_grid looks like

The 11×11 grid (rect_11x11):
- 121 sites, 220 bonds
- H bonds: 11 rows × 10 bonds = 110 bonds (same coloring as individual grids)
- V bonds: 10 row-pairs × 11 bonds = 110 bonds

GPU0's bonds 0-114 → global bonds 0-114 (rows 0-5) ← same indices ✓
GPU1's bonds 0-114 (local) → global bonds 115-229 (rows 5-10) ← need remapping

The bond index remapping is the main complexity. Alternative: build the global grid
using FlatRect11x11Grid if that class exists, or extend FlatRect6x11Grid.

**Actually simplest**: reuse the main_pauli_sweep_rect11x11 binary's grid setup code.
Add the following to the 2-GPU binary:
```cpp
// After Trotter, for --global-bp mode:
#include "rect_11x11.hpp"  // if it exists, or construct from scratch
auto global_grid = std::make_unique<FlatRect11x11Grid>(chi_max);
// ... assemble PSIs, run BP, measure ...
```

---

## Expected output format

Same as n(v,t) from main_pauli_sweep_rect11x11:
```
PAULI_NL_GLOBAL <step> <v0> <v1> ... <v120>
```

Compare side by side with 1-GPU reference log.

---

## What this tells us

If global BP matches 1-GPU:
- Trotter gates are EXACT ← the 2-GPU split is correct for physics
- All step-2 errors (r5c5=15 vs 9) are from the interleaved BP approximation
- For seismic (delta_lnT): all errors cancel anyway ✓
- For C(t) papers: use global BP pass = exact ← confirms this is the fix

If global BP still differs:
- Trotter has an approximation (Lambda injection not exact for finite chi)
- Need to investigate which gate is causing it (likely boff1 Color 3 on step 2+)

---

## Notes on grid construction

rect_11x11.hpp probably doesn't exist yet. Options:
1. Create it (similar to rect_6x11.hpp but NY=11, NX=11, 121 sites, 220 bonds)
2. OR: combine the two 6×11 grids programmatically:
   - Start with grid0 (bonds 0-114, sites 0-65)
   - Add grid1's bonds 60-114 (V bonds rows 5-10) with remapped site indices
   - Add grid1's H bonds 0-59 (rows 5-10) with remapped site indices
   
Option 2 avoids creating a new header file and can be done inline.

For the bond index remapping: GPU1 local site r*11+c (r=0..5, c=0..10) →
global site (r+5)*11+c (r=0..5, so global rows 5-10).

---

## Why "last test" (per user)

After this test:
- If confirmed: Trotter is correct, interleaved BP is the measurement approximation
- Production path is clear: 2-GPU Trotter + global BP pass (MI100 at chi=60, MI3++ at chi=100)
- Or: accept interleaved BP errors (cancel in delta_lnT for seismic)
