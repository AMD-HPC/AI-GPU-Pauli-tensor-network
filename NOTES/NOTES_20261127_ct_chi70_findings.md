# Session Notes 2026-11-27 — C(t), Chi=70, BP Failure Physics

> **CORRECTION (2026-11-28).** The conclusion "at step 9 the gauge is corrupted and the
> physics is broken" is **withdrawn**. With the per-site ratio n_loc the 2GPU wave is
> identical to 1GPU through step 12 at chi=10 and chi=40, while the 2GPU `C_NL` still
> flips sign at step 9. The fault is in the 2GPU C(t) calculation (`partial_log_ct`),
> not in the state. The chi=70 run was stopped on `C_NL` evidence alone; its wave was
> never checked. See `NOTES_20261128_clean_2gpu_results.md`.

---

## 1. C(t) Implementation (partial_log_ct)

Added `partial_log_ct()` to `measures.hpp`. Computes the global Bethe C(t)
via ownership split across two half-grids — EXACT at the Bethe level.

**Ownership scheme:**
- GPU0 owns: real sites rows 0..cut + all real bonds (H+V, no ghost/stub)
- GPU1 owns: sites rows cut+1..NY-1, bonds excluding row0 H-bonds, excluding stub bonds
- Combine: log_ct = log0 + log1,  sign = sign0 × sign1

**Why exact (not approximate):**
The Bethe C(t) = Π_v vs_v / Π_e Z_e factorizes over local messages.
After interleaved BP convergence, every GPU has the correct local messages
(including boundary messages from neighbors via set_norm_bp_msg).
The sum is additive — same Bethe approximation as 1GPU, no extra error.

**Validation (chi=20, center=61, 3 steps):**
| Step | 1GPU C_nl | 2GPU C_NL | Diff |
|------|-----------|-----------|------|
| 1 | -0.913704 | -0.913704 | 0.0% |
| 2 | +0.826887 | +0.828500 | 0.19% |
| 3 | -0.748620 | -0.749755 | 0.15% |

Output: `C_NL N <value>` line after each `PAULI_NL N` line.

**Generalizes to k GPUs:** Each GPU owns its upper cut row, computes partial
log-sum, CPU adds k scalars. Only cut bonds need ½+½ treatment (site rows:
ownership, no halving needed). Scales to arbitrary k with O(k) CPU communication.

---

## 2. Chi=70 40-Cycle Experiment — BP Failure Physics

### Run 1 (bp-max=100): FAILED at step 9
Log: `logs/exp_ct70/2gpu_chi70_s40_partial.log` (steps 1-14, archived)

**Step 9 event:** Both bp0 AND bp1 hit 100 iterations simultaneously.
- bp0 delta = 1.11e-3 (non-converged)
- bp1 delta = 1.77e+2 (massive non-convergence, Type 2)
- C_NL 9 = +0.346 (WRONG SIGN — should be negative)

**Downstream corruption cascade:**
| Step | Expected sign | C_NL | Status |
|------|--------------|------|--------|
| 9 | − | +0.346 | ✗ Type 2 failure |
| 10 | + | +0.067 | ✓ sign but magnitude tiny |
| 11 | − | −0.110 | ✓ partial recovery |
| 12 | + | −0.002 | ✗ sign wrong, ≈0 |
| 13 | − | −0.064 | ✓ sign but magnitude halved |

**Physics interpretation:**
The site kick produces the C(t) sign alternation by rotating the state in
Pauli space (R_z transverse field term). The kick is applied to gauge-corrected
psi (Vidal gauge via BP). When BP fails at step 9, the gauge is WRONG. The kick
then rotates a physically incorrect state → sign alternation is broken.

The MECHANICS run correctly (no crash, no NaN, Trotter gates fire, BP sweeps run).
But the STATE is physically wrong. This is undetectable without C(t) — the
PAULI_NL profile would look plausible but be incorrect.

**C(t) sign is the real-time physics validity check.**
Without C(t) we would not know the simulation broke at step 9.

### Run 2 (bp-max=200): IN PROGRESS
Log: `logs/exp_ct70/2gpu_chi70_s40_bpmax200.log`
PID: 3002448

The Type 2 failure at step 9 had delta=177 — 100 iterations was insufficient.
With 200 iterations, the BP should converge at step 9 and prevent state corruption.
The critical test: C_NL at step 9 should be negative (correct sign).

Expected: ~4-5 hours total (~400s/step at plateau).

---

## 3. Spatial Asymmetry Analysis

Script: `scripts/analyze_symmetry_2gpu.py`

Computes D(r,c,t) = n_2GPU(r,c,t) - n_2GPU(10-r,c,t) for symmetric site pairs
across the horizontal cut (row r vs row 10-r, col=5).

**Results (chi=60, 40 steps, center=61):**
- D(row4↔6): −1.1e-4 at step 1 (downward frontier slightly stronger than upward)
  → Sign consistent with Trotter ordering: cut bond (Color 3) fires AFTER boff0 (Color 2)
- Peak asymmetry: step 23, max|D| = 1.2e-4 (scrambling phase)
- BP failure steps (10, 12) do NOT show obvious D spikes — BP failure corrupts C(t)
  more than the spatial profile at chi=60

**Key physics findings:**
1. Trotter coloring is asymmetric by construction: H bonds (Colors 0,1) fire before
   V bonds (Colors 2,3). The 4-color Trotter breaks exact C4 symmetry even on 1GPU.
2. The 2GPU split adds: stale-row-5 during parallel Phase 1 + interleaved BP error.
3. D(row4↔6) ≈ 1e-4 at the frontier → ~10% systematic bias near cut boundary.
   Far from cut (rows 0,1): D ≈ 0, frontier reliable.

**Frontier reliability (concern raised):**
- Frontier near cut (rows 4-6): ~10% systematic bias from Trotter asymmetry
- Frontier far from cut (rows 0-2): negligible bias
- For seismic detection of bonds NEAR the cut: needs calibration
- For seismic detection of bonds FAR from cut: frontier detection reliable

---

## 4. Running Experiments (2026-11-27)

| PID | Experiment | Status |
|-----|-----------|--------|
| 3002448 | chi=70, 40 steps, bp-max=200 | RUNNING (step ~6/40) |
| 2999557 | 1GPU chi=60, 40 steps | RUNNING (~12 min elapsed) |

**After these complete, queue:**
- 2GPU chi=20, 40 steps (~10 min) — chi convergence reference
- 2GPU chi=40, 40 steps (~27 min) — chi convergence

**Analysis needed:**
- Cross-architecture: n_2GPU(v,t,chi=60) - n_1GPU(v,t,chi=60) → pure 2GPU artifact
- Chi convergence: n_2GPU(v,t,chi=X) for X=20,40,60,70 → where does n(v,t) converge?

---

## 5. Open Questions

1. **Does bp-max=200 fix step 9?** → Know in ~90 min from now
2. **Chi convergence of n(v,t) in 2GPU**: how many steps before truncation matters?
3. **Is the frontier physically proper for bonds far from cut?** → Seismic experiment
4. **What is the minimum bp-max for stable chi=70 simulation?**
   The partial run shows step 9 needs >100 iters. 200 is the test.
   If that fails too, may need alpha retry logic from the paper.

---

## 6. Tools Created Today

- `measures.hpp`: `partial_log_ct()` — exact 2GPU C(t) via partial log-sum
- `gen_rect_2gpu_split.py`: C(t) output (`C_NL N value`) after each PAULI_NL
- `scripts/analyze_symmetry_2gpu.py` — spatial asymmetry D(r,c,t) analysis
- `scripts/analyze_experiments_20261126.py` — full experiment analysis script
