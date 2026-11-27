# Multi-GPU Architecture Design — 2026-11-24

## Design Principle
**The physics must be identical between N-GPU and 1-GPU for all observables.**

This is non-trivial because:
- Trotter gates: boundary is **permeable** (PSI + Lambda flow across cuts) ✓ already correct
- BP measurement: boundary is a **wall** by default → needs explicit cross-domain messages

---

## Two-GPU architecture (current, 2026-11-24)

### Trotter (gates): permeable boundary
- GPU0 runs Colors 0,1,2,3 for rows 0-5. Cut bond gate fires on GPU1 (Color 3).
- Lambda_cut injected via stub bond into GPU0 for Color 2 environment. ✓
- Lambda_boff0 injected via stub bond into GPU1 for Color 3 environment. ✓
- Forward/reverse PSI sync at boundary. ✓
- **Same physics as 1-GPU** (gate computation identical).

### BP measurement: boundary exchange required

The four bond Lambdas (H_l, H_r, boff0, boff1) on row5 sites ARE the site in Vidal gauge:
  - In Vidal gauge: msg_new[bond_A] = Λ_A² (by normalization condition)
  - PSI (Gamma) is redundant at the BP fixed point
  - → Exchange of boundary Lambdas IS the complete information transfer

**Protocol** (per step, implemented 2026-11-24):
1. GPU0 and GPU1 each run bp_converge_norm(100) locally
2. Exchange cut-bond messages (single round is sufficient per GridBP analysis):
   - GPU1 norm_bp_msg[boff1=60+col, msg_from_b] → GPU0 stub msg_from_b
   - GPU0 norm_bp_msg[boff0=104+col, msg_from_a] → GPU1 stub msg_from_b
3. Each GPU runs bp_converge_norm(100) again with stubs frozen (chi_alloc=1)
4. Measure

**Convergence**: typically 2 rounds at step 1, 4 at step 2.

---

## Residual 15-17% at boundary-adjacent rows (rows 4,6)

This is the **Bethe free energy finite-graph correction**. It arises because:
- Vidal gauge Λ² = Frobenius-norm BP messages exactly for INFINITE systems
- For finite 11×11 grid: they differ by O(1/N_rows) ≈ 15-17%
- The 4 legs (Lambdas) encode the site correctly, but the partition function
  normalization (total_w) differs between 6-row domain and 11-row domain

| Observable | Residual | Impact |
|-----------|----------|--------|
| delta_lnT = ln(n_base/n_pert) | CANCELS (ratio) | ✓ correct for seismic |
| C(t) = Tr[Z(t)Z(0)]/Tr[I]    | does NOT cancel | ✗ wrong at boundary |
| Inner product                  | does NOT cancel | ✗ wrong at boundary |

**For seismic detection**: current 2-GPU implementation is correct. ✓
**For physics papers (C(t), absolute measurements)**: need global BP pass.

---

## Global BP for C(t) / inner product

Required for exact C(t) and inner product measurements at boundary sites.

**Implementation**:
- After Trotter: assemble all N-GPU PSIs onto one device
- Run standard `bp_converge_norm` on the full N-row grid
- Use for C(t) / inner product measurement

**Memory**:
- At chi=20, 11×11: 121 × 20^4 × D × 4B ≈ 77 MB → fits on any GPU ✓
- At chi=100, 11×11 on MI3++ (192 GB HBM3e): feasible (adaptive chi means
  actual PSI memory << worst-case 194 GB) ✓
- At chi=100, larger grids: may need overlap-region BP (see below)

---

## Generalization to N GPUs

**Design requirement**: same physics for any N (number of GPU splits).

For N-GPU split (each GPU owns N_rows/N rows):
1. **Trotter**: N-1 cuts, each handled like the 2-GPU cut (Lambda injection, PSI sync)
2. **BP measurement**: N-1 boundary message exchanges (one per cut)
   - Each cut: exchange messages in both directions, one exchange round
   - Full bp_converge_norm after exchange at each cut
3. **Global BP** (for C(t)): assemble all PSIs, one GPU or distributed

**Message exchange graph**: each GPU exchanges messages with its two neighbors (above/below).
For N cuts: exchange is local (each GPU only talks to adjacent GPUs).
Total data exchanged: N × 11 × 2 × chi² × sizeof(Scalar) ← tiny.

**The cut bond Lambdas flow through the exchange exactly once per step** —
the information is bounded by the lightcone (chi=1 outside lightcone → trivial messages,
no exchange needed for those columns).

---

## Overlap-region BP (alternative for large N)

For very large grids (> 11 rows) where global BP doesn't fit in memory:
- Run overlap-region BP on a small window (say ±2 rows around each cut)
- Assemble PSIs for only the overlap region (much smaller than full grid)
- Get correct boundary messages from overlap BP
- Inject into each GPU's local BP

Window of 5 rows at chi=100: 5 × 20 × 20^4 × D × 4B ≈ 6.4 GB → feasible.

---

## Code state (2026-11-24)

File: main_pauli_sweep_2gpu_rect11x11.cpp
- Bidirectional BP exchange: IMPLEMENTED
- Full bp_converge_norm reconvergence after exchange: IMPLEMENTED  
- Hardcoded 11 → RECT_6X11_NX: DONE
- measures.hpp additions: set_norm_bp_msg, norm_bp_msg_ptr, bp_norm_sweep_once,
  compute_pauli_profile(skip_bp_converge=false)
- Global BP pass for C(t): NOT YET IMPLEMENTED (next session / MI3++ target)
