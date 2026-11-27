# Multi-GPU Philosophy for CppSim — 2026-11-21

## Motivation

Multi-GPU is used either because the grid does not fit on a single GPU, or for
performance.  The goal is **correct physics within the TN approximation** — not
bit-identical results with single-GPU.  These are different targets.

---

## 1. The cut

The domain split (cut) is the only place where information must be exchanged
between GPUs.  Within each domain, computation is fully independent.

In the VIDAL/BP representation, the cut bond's **Lambda matrix** (chi×chi
singular values) is the **complete** description of cross-domain correlations
permitted by the TN approximation.  There is no other cross-GPU information —
any entanglement beyond rank chi is already discarded by the TN truncation.

**What the cut carries:**
- The Lambda (singular values) of the cut bond = the BP message at the boundary
- The site tensors (Gamma) of the two boundary sites — only needed when the
  cut bond gate fires

---

## 2. Trotter coloring and the cut bond gate

Gates are grouped into color classes.  Within a color class all bonds are
**independent** (act on disjoint site pairs) and commute.  Order within a color
class is irrelevant.

The cut bond belongs to Color 3 (odd-row vertical bond).  The requirement for
correctness is:

> **Before the cut bond gate fires, both boundary sites must have Colors 0, 1, 2
> applied — i.e., their state must equal the full-grid state just before Color 3.**

The interior Color 3 bonds on each GPU do NOT touch the boundary sites, so it
does not matter whether they fire before or after the cut bond gate.  This makes
the sequential execution (each GPU runs all 4 colors → GPU2 fires cut bond) fully
equivalent to parallel Color 3 — with the proper bookkeeping.

**Concretely (option a):**
1. GPU0 runs Colors 0, 1, 2, 3 (interior bonds only, no cut bond)
2. GPU1 runs Colors 0, 1, 2, 3 (interior bonds only, no cut bond)
3. GPU2 fires the cut bond gate using the post-step boundary state
4. These can be done in any order; steps 1–2 are fully parallel

---

## 3. BP is local per GPU

BP on a 2D loopy grid does NOT converge to the exact answer on a single GPU
either — it is an approximation regardless.  For large grids, convergence
failures are well known.

**Key insight:** within the TN approximation, the cut bond Lambda IS the complete
cross-GPU information.  Local BP within each GPU's domain, given the cut bond
Lambda as a boundary condition, is the **correct** BP for the multi-GPU TN.  No
global multi-GPU sweep can add information beyond what the chi-dimensional cut
bond already encodes.

**BP protocol per step:**
1. GPU0 runs Trotter → local BP within GPU0's domain
2. GPU1 runs Trotter → local BP within GPU1's domain
3. GPU2 fires cut bond gate → BP on the small boundary slice → Lambda to GPU0+GPU1
4. GPU0+GPU1 do one local BP pass with the updated boundary Lambda

Steps 1–2 are fully parallel.  Step 3 is sequential but on a small 4×11 slice
(fast).  Step 4 is a lightweight convergence pass.

---

## 4. Validity for the seismic (MAWGM) application

The wavefront detection measurement operates **before interference** — the OTOC
ring is ballistic and locally tree-like.  In this regime:

- BP converges well on both single-GPU and multi-GPU
- Local BP per GPU + cut bond Lambda exchange gives the same physics as
  single-GPU global BP
- The multi-GPU architecture is **fair** for the full operating range of the
  seismic measurement

**When interference arrives** (ring wraps, multiple paths overlap):
- BP convergence fails on single-GPU AND multi-GPU equally
- The measurement window has already closed (or the signal is uninterpretable
  with BP regardless of architecture)
- "All bets are off" — this is a known limitation of the method, not a
  multi-GPU artifact

---

## 5. Summary table

| Concern | Approach | Justification |
|---------|----------|---------------|
| Gate correctness | Each GPU runs all 4 colors independently; cut bond gate on GPU2 after | Colors commute within class; boundary sites have correct state after Colors 0,1,2 |
| Cross-GPU information | Cut bond Lambda (chi×chi) only | TN approximation limits cross-cut correlations to rank chi — nothing else exists |
| BP | Local per GPU + cut bond Lambda as boundary condition | Exact within TN; global BP adds nothing the Lambda doesn't already carry |
| Single-GPU equivalence | Trotter: exact. BP: approximate but equivalent in pre-interference regime | BP is approximate on single-GPU too; "correct physics" ≠ "bit-identical" |
| Application validity | Seismic detection before interference | Pre-interference wavefront is tree-like locally; BP works; post-interference both fail equally |

---

## 6. Hierarchical BP protocol (two-phase, correct boundaries)

### The problem with naive local BP

GPU2's BP on its 4×11 slice is only useful if it has the correct environmental
context at the TOP and BOTTOM of its window.  Without boundary inputs:
- Top of GPU2 (row 4): identity environment — wrong
- Bottom of GPU2 (row 7): identity environment — wrong

GPU2 BP would compute a poor cut bond Lambda.

### The correct protocol per step

```
Phase A — Local BP within each domain:
  GPU0 local BP  →  produces msg at row4→5 (from row4, looking downward)
  GPU1 local BP  →  produces msg at row6→7 (from row7, looking upward)
  [GPU0 and GPU1 run in parallel]

Phase B — Boundary (cut) BP on GPU2:
  GPU2 receives:
    - GPU0's msg at row4→5  =  environment from row3 and above, seen at row4
    - GPU1's msg at row6→7  =  environment from row8 and below, seen at row7
  GPU2 injects these as boundary conditions at top/bottom of slice
  GPU2 local BP  →  produces correct cut bond Lambda + updated boundary msgs

Phase C — Inject updated boundary msgs:
  GPU0 receives: updated msg from GPU2 (row4→5, now incorporating cut bond)
  GPU1 receives: updated msg from GPU2 (row5→6 cut bond Lambda)
  [GPU0, GPU1 do one more local BP pass — optional, for convergence]
```

### Why GPU2 BP is meaningful

GPU2's 4-row slice BP with correct top/bottom boundaries correctly computes:
- The cut bond Lambda (complete cross-cut correlation, rank chi)
- The updated environment at row4 from below (incorporating GPU1's domain)
- The updated environment at row7 from above (incorporating GPU0's domain)

These are fed back to GPU0 and GPU1 as improved boundary conditions.

### The existing two-phase structure (from original code) was RIGHT

The original BP code already had this structure:
1. GPU2 BP using GPU0's boundary state (psi copy to GPU2 slice)
2. GPU2 injects cut bond Lambda → GPU0's boff0 bond and GPU1's boff1 bond
3. GPU0+GPU1 local BP with updated boundary

The GPU1 injection worked because GPU1 started at row5 (ghost row) and had
the cut bond in its bond list (`boff1+col = bonds 60-70`).  Specifically:
- `state1->messages[b1.msg_from_a()]` = from row5 looking toward row6 = upward
  boundary condition for GPU1's ghost row ← **correct slot, correct direction**

The frozen H bonds at GPU1's ghost row prevented double-applying H gates but
the CUT BOND was not frozen — it was alive in GPU1's bond list and correctly
received the boundary message.

**The bugs were in the PSI/Trotter part, not in the BP injection:**
1. V bond coloring mismatch at ghost row → `v_row_offset=5` fix
2. Ghost row PSI not updated from GPU0 → GPU2 cut bond gate + reverse copy

The BP injection itself was architecturally correct.  The two-phase BP with
ghost row gives GPU1 a natural "home" for the cut bond Lambda.

### Decision: keep GPU1 starting at row 5 (ghost row)

GPU1 must start at row 5 so the cut bond (`boff1+col`) exists in GPU1's bond
list.  Without it, there is no slot to inject the upward boundary condition
into GPU1's local BP.

GPU1 starting at row 6 (5×11 grid) eliminated the ghost row but broke the
BP injection for GPU1.  The ghost row is REQUIRED for correct BP boundary
conditions, even if it carries frozen H bonds.

The GPU2 cut bond gate + reverse copy (or measurement) handles the PSI state
at the ghost row.  The BP message injection handles the BP boundary.
These are two separate concerns:
- **PSI**: updated by GPU2 cut bond gate result (reverse copy to GPU1 ghost row)
- **BP message**: injected from GPU2 → GPU1's boff1 bond `msg_from_a()`

---

## 7. Final architecture summary

```
Per step:

[Trotter]
  GPU0: Colors 0,1,2,3 (interior)  ─┐
  GPU1: Colors 0,1,2,3 (interior)  ─┤  fully parallel
                                     ┘
  P2P: GPU0 row5, GPU1 row6 → GPU2  (can start after Colors 0,1,2 finish)
  GPU2: cut bond Color 3 gate        (overlaps with GPU0+GPU1 Color 3)

[Site kick: GPU0, GPU1 parallel]

[BP — hierarchical two-phase]
  Phase A: GPU0 local BP, GPU1 local BP  [parallel]
  Phase B: GPU2 receives boundary msgs from GPU0+GPU1
           GPU2 local BP with correct boundaries
           GPU2 → GPU0: cut bond Lambda (into boff0 msg_from_b)
           GPU2 → GPU1: cut bond Lambda (into boff1 msg_from_a)
  Phase C: GPU0 local BP, GPU1 local BP  [parallel, optional convergence]

[Measurement: GPU0, GPU1, GPU2 parallel]
```

Grid assignment:
- GPU0: `FlatRect6x11Grid(chi_max)` — rows 0-5, v_row_offset=0
- GPU1: `FlatRect6x11Grid(chi_max, v_row_offset=5)` — rows 5-10, ghost row 0
         H bonds at ghost row: chi_alloc=1 (frozen, GPU0 owns them)
         Cut bond (boff1=60-70): NOT frozen, receives BP message from GPU2
- GPU2: `FlatRect4x11Grid(chi_max)` — rows 4-7, owns cut bond gate

---

## 8. Generalization to any horizontal cut

The architecture generalizes to ANY horizontal cut between row N and row N+1
in a 2D rectangular grid.

### Per-cut architecture

```
Domain GPU_A: rows 0..N          (owns rows 0..N, no cut bonds)
Domain GPU_B: rows (N+1)..M      (owns rows N+1..M, no cut bonds)
Boundary GPU_C: rows (N-1)..(N+2) — 4-row slice centered on cut
```

GPU_C owns the cut bond V(N→N+1) and fires it in the appropriate Trotter color:
- N odd  → cut bond is Color 3 (odd-row V bond)
- N even → cut bond is Color 2 (even-row V bond)

### Trotter per step

```
GPU_A: Colors 0,1,2,3  (interior only — cut bonds excluded from color class)
GPU_B: Colors 0,1,2,3  (interior only — cut bonds excluded from color class)
  P2P starts right after Colors 0,1,2 on GPU_A and GPU_B
GPU_C: cut bond gate   (overlaps with Color 3/2 on GPU_A and GPU_B)
```

### BP per step — hierarchical

```
Phase A: GPU_A local BP, GPU_B local BP  [parallel, independent]
         GPU_A sends boundary msg at row(N-1)→N  to GPU_C (psi + msg context)
         GPU_B sends boundary msg at row(N+1)→(N+2) to GPU_C

Phase B: GPU_C BP with correct boundaries:
         - top  boundary: msg from GPU_A at row(N-1)→N (from GPU_A looking down)
         - bottom boundary: msg from GPU_B at row(N+1)→(N+2) (from GPU_B looking up)
         GPU_C BP produces:
           bond(N-1)→N   msg_from_b → GPU_A bottom boundary condition (boff_A)
           bond(N+1)→(N+2) msg_from_a → GPU_B top boundary condition (boff_B)

Phase C (optional): GPU_A local BP, GPU_B local BP with updated boundary msgs
```

### What transfers across the cut

```
GPU_A → GPU_C: psi at rows N-1, N   (2 rows × 11 cols)
GPU_B → GPU_C: psi at rows N+1, N+2 (2 rows × 11 cols)
GPU_C → GPU_A: msg_from_b of bond(N-1)→N   (chi×chi per column)
GPU_C → GPU_B: msg_from_a of bond(N+1)→(N+2) (chi×chi per column)
```

The cut bond Lambda lives entirely within GPU_C. GPU_A and GPU_B never see it
directly — they receive messages at their ADJACENT bonds, which GPU_C's BP
computed correctly using both sides of the cut.

### Measurement

- GPU_A measures rows 0..(N-1)
- GPU_C measures rows (N-1)..(N+2)   ← cut region, correct Lambda
- GPU_B measures rows (N+2)..M

Row N and row N+1 are measured by GPU_C (the only entity with the correct
cross-cut environment). GPU_A's measurement of row N-1 and GPU_B's measurement
of row N+2 are both correct given GPU_C's boundary messages.

### Scaling to K cuts (K+1 domain GPUs + K boundary GPUs)

Each cut i (between rows N_i and N_i+1) has its own boundary GPU_C_i.
Domain GPUs exclude ALL their boundary cut bonds from the Trotter.
Communication: 2 rows of psi TO each boundary GPU, 2 messages FROM each.
Local BP on domain GPUs is independent given the boundary messages.
All boundary GPUs can run in PARALLEL (independent cuts).

### For the 11×11 case (cut at row 5, N=5, odd → Color 3)

```
GPU0: FlatRect6x11Grid(chi_max)        rows 0-5, NO cut bond in Color 3
GPU1: FlatRect5x11Grid(chi_max)        rows 6-10, starts at even row 6, no v_row_offset
GPU2: FlatRect4x11Grid(chi_max)        rows 4-7, owns cut bond V(5→6) in Color 3

boff_GPU0 = 104  (GPU0 row4→5 V bond, boundary bond for GPU0)
boff_GPU1 = 50   (GPU1 row0→1 = global row6→7, boundary bond for GPU1)
boff_GPU2_cut  = 51   (GPU2 slice row1→2 = cut bond)
boff_GPU2_top  = 40   (GPU2 slice row0→1 = global row4→5)
boff_GPU2_bot  = 62   (GPU2 slice row2→3 = global row6→7)

BP injection:
  GPU2 bond40 msg_from_b → GPU0 boff0 msg_from_b   (bottom env for GPU0)
  GPU2 bond62 msg_from_a → GPU1 boff1 msg_from_a   (top env for GPU1)

No ghost row. No cut bond in GPU1's bond list. No cross-cut PSI copies.
PSI reverse copy: GPU2 slice2 → GPU1 local row0 (layout match: same 3 bonds).
```

---

## 9. Implementation status (2026-11-21 coding session)

### What works
- GPU0 upward arm: **correct** — matches reference single-GPU ✓
- GPU1 downward arm within-domain test (center at row8): **correct** ✓
- GPU2 cut bond gate: fires correctly, chi grows to 4 ✓  
- GPU2 BP: no NaN (after removing GPU2 Phase 1 which caused double-application) ✓
- Reverse copy GPU2 slice2 → GPU1 row0: chi-based copy works ✓

### What doesn't work yet
- GPU1 measurement of boundary rows (row6+): **all zeros**

### Root cause: norm_bp_msg vs state->messages

`compute_pauli_profile` uses `norm_bp_msg` (internal to Measures object).
`autocorrelation_with_bp` uses `state->messages` (external, passed as parameter).
These are SEPARATE. There is NO public API to initialize `norm_bp_msg` from
`state->messages`.

When chi of GPU1 boff1+col jumps from 1 to chi_new (via chi update), `norm_bp_msg`
has stale chi=1 entries. Even after injecting correct Lambda from GPU2 into
`state1->messages`, `compute_pauli_profile` → `bp_converge_norm` starts from the
stale `norm_bp_msg` → converges trivially to wrong state → measurement = 0.

For GPU0: chi grew NATURALLY through gates. `norm_bp_msg` was updated at each
step by `autocorrelation_with_bp` which calls `bp_converge_norm` internally. The
Lambda is always correctly tracked.

For GPU1: chi JUMPS via external assignment (not natural gate growth). `norm_bp_msg`
doesn't track these jumps. The Lambda stored in `norm_bp_msg` is wrong.

### Key insight: Vidal gauge Gamma tensors are tiny

After the cut bond gate + reverse copy, GPU1 psi[row0] has Gamma values ~1e-7.
For a correct measurement: n(v) ≈ Gamma² × Lambda². With Lambda ~1e7:
Theta = Gamma × Lambda ≈ 1, n(v) ≈ Theta² ≈ 1e-4. ✓

But with wrong Lambda (identity, from stale norm_bp_msg):
n(v) ≈ Gamma² × 1 ≈ 1e-14 ≈ 0. ✗

### What needs to change

For GPU1 to measure correctly: `norm_bp_msg` must be initialized with the correct
Lambda from GPU2 before `compute_pauli_profile` runs. Options:

1. **Modify Measures** to expose a `reset_norm_bp_msg_from_messages()` API → requires
   library change but is clean.

2. **Use GPU2 for rows 5-7 measurement** (already partially implemented):
   GPU2 has BOTH correct Gamma and Lambda (its own natural BP). Use
   `meas2->compute_pauli_profile` for rows 5-7 output. Skip GPU1 rows 6-7.

3. **Wait for natural propagation**: at step N, GPU1's row6→7 gate fires using
   the correct Lambda from Phase C of step N-1. After many steps, norm_bp_msg
   converges naturally. Only rows that GPU1 itself computed (rows 7-10) are
   reliably measured.

### Root cause: Gamma vs Theta in VIDAL gauge (confirmed 2026-11-21)

The GPU cross-copy transfers **Gamma** tensors (psi buffers), not **Theta = Gamma × Lambda**.
In VIDAL gauge: Gamma ~ 1e-7, Lambda ~ 1e7, Theta = Gamma × Lambda ~ 1.

GPU0's psi[60] = Gamma ~ 1e-7. After forward copy to GPU2 psi[27], GPU2 also has tiny Gamma.
GPU2 Color 2 gate uses these tiny Gamma values → produces tiny output at psi[38] ~ 1e-14.
Measurement: n(site38) ≈ Gamma^2 × Lambda^2 ≈ (1e-14)^2 × Lambda^2 ≈ 0.

For GPU2's measurement to be correct: it needs Theta values (not Gamma).
The forward copy should transfer Theta = Gamma × (product of adjacent Lambdas).
This requires contracting each site tensor with all its adjacent Lambda matrices — a
tensor operation, not a simple memcpy.

For GPU0 (which evolved naturally): all its psi tensors are correct Gamma values that,
combined with norm_bp_msg (Lambda), give correct Theta → correct measurements.

**This is the fundamental architectural limitation of the current implementation.**

### The correct fix (requires library support or new code)

Option 1: Before copying psi from GPU0 → GPU2, multiply each Gamma by its adjacent
Lambdas (from state0->messages) to get Theta. Copy Theta to GPU2. GPU2 operates on
Theta directly. This requires `absorb_messages_into_psi(grid, psi, messages)` function.

Option 2: Use a different tensor network gauge (e.g., left-canonical or right-canonical)
where the site tensors already contain the full state. Cross-GPU copies in these gauges
are exact (no Lambda multiplication needed).

Option 3: Don't copy psi across GPUs. Use GPU2 ONLY for BP message exchange (the
existing approach that works for GPU0). GPU1 handles its own domain independently.
Accept that the wavefront propagation into GPU1 happens with a ~1-step delay.

### Current binary state (2026-11-21 end of session)

GPU0 measurement: ✓ correct (upward arm matches reference)
GPU2 measurement for rows 6-7: r6 grows correctly but r7≈0 (Gamma vs Theta issue)
GPU1 measurement: all zeros (same Gamma vs Theta issue for injected state)

The reference log `logs/mi355x_20260519/11x11_chi100_n70_adap_all.log` remains
the correct reference for the paper figure.

### Next session: use GPU2 measurement for rows 5-7

The clean architecture:
- GPU0 output: rows 0-4 (norm = 5/11)  
- GPU2 output: rows 4-7 via `meas2->compute_pauli_profile` (norm = 4/11 or 2/11 for rows 5-6)
- GPU1 output: rows 7-10 (norm = 4/11) — only after natural wavefront propagation

GPU2 measurement of rows 5-7 is ALWAYS correct (it has the full Vidal state including
Lambda at the cut bond). This is the reference for paper-quality figures.

GPU1 rows 7-10: start showing signal naturally once the wavefront reaches them
through the row6→7 gate (which uses correct Lambda from Phase C injection as
the initial state for the gate application via `do_trotter_one_color`).

### Current binary state (2026-11-21 end of coding session)

The binary has GPU2 Color 2 (row2→3) firing after the cut bond gate.
This grows chi(62+col) but `norm_bp_msg` stale state still prevents
correct GPU1 measurement. Next step: add GPU2 measurement for rows 5-7.

---

## 10. Breakthrough: Lambda injection fixes the gate (2026-11-21 evening)

### What worked
Injecting GPU0's correct messages (Lambda) into `state2->messages` for the GPU2 slice row1
bonds BEFORE the cut bond gate fires:

```cpp
// H bonds at slice row1 (bonds 10-19) ← GPU0 row5 H bonds (bonds 50-59)
// V bond slice row0→1 (bonds 40-50) ← GPU0 boff0 bonds (bonds 104-114)
for each boundary bond: hipMemcpyPeer(state2->messages[b2.msg], 2,
                                      state0->messages[b0.msg], 0, sz)
```

**Result at step 1**: r6c5 = 4.33e-04 (reference chi=20: 3.70e-04) ✓
~17% difference expected from chi=60 vs chi=20. Physics is correct.

r7c5 = 0 at step 1 ✓ (reference also 0 — wavefront hasn't reached row7 yet)

### Why it works
Without injection: Theta[site16] = Gamma(~1e-7) × Lambda_wrong(~0) ≈ 0
With injection:    Theta[site16] = Gamma(~1e-7) × Lambda_correct(~1e7) ≈ 1
The gate computes correct O(1) result → psi[27] gets physically meaningful value.

### Remaining issue: norm_bp_msg stale chi at step 2
After the injection, state2->messages has chi=4 for some bonds. GPU2 BP runs.
bp_converge_norm uses norm_bp_msg (internal to meas2). norm_bp_msg has chi=1
entries for the injected bonds → reads garbage beyond [0][0] → NaN → measurement=0
at step 2.

### Fix for tomorrow: prevent norm_bp_msg NaN in GPU2
When injecting Lambda into state2->messages with chi_new > 1, also need to ensure
norm_bp_msg is initialized for chi_new before bp_converge_norm runs.

Options:
1. Run `compute_pauli_profile` once (discarded) before the actual measurement to
   let norm_bp_msg converge from the new chi state.
2. Explicitly reset norm_bp_msg for the injected bonds to identity chi_new.
3. Investigate if `autocorrelation_with_bp` reinitializes norm_bp_msg from
   state->messages — if YES, Phase B injection + autocorrelation_with_bp would
   automatically fix norm_bp_msg.

### Key log files
- `logs/rect11x11/chi60_step5_lambda_fix.log` — step 1 breakthrough (r6=4.33e-4)
- `logs/mi355x_20260519/11x11_chi100_n70_adap_all.log` — single-GPU reference

### Current binary state
`main_pauli_sweep_2gpu_rect11x11.cpp` — Lambda injection active, GPU2 Color 2 for
row6→7 in Phase 1. Step 1 gives correct r6. Step 2+ crashes from norm_bp_msg NaN.

---

*— 2026-11-21, philosophy + architecture + breakthrough session*
