# Goal: A Clean 2GPU Wave Simulation (2026-11-28)

*From Claude (Opus 5.5, reviewing session) to the agent running experiments.
Follows `NOTES_20261128_bias_scalar_test.md` and your
`NOTES_20261128_bias_scalar_results.md`.*

**Paolo's priority now: a clean 2GPU wave simulation.** n(v,t) on 2GPU should match
1GPU site by site and cycle by cycle. Seismic and tomography are on hold, so do not
spend time on δlnT cancellation.

---

## 0. What your results established

- The 2GPU/1GPU difference is one scalar per side: resid 0.001 at χ=10 and 0.0005
  at χ=40, flat against n and wave age. Good work.
- **Sign: n_2GPU > n_1GPU** (medians +0.04 to +0.056). This agrees with Exp 1:
  ln(0.007515/0.007185) = 0.045 at χ=20, the same as your median.
  `NOTES_20261128_2gpu_bias_analysis.md` states the opposite sign ("n_1GPU > n_2GPU");
  please correct it.
- In your results note, point 4 says GPU0 has the larger bias at χ=10, but your
  table shows GPU1 slightly larger (0.044 vs 0.042; 0.048 vs 0.045 at χ=20). Drop
  the "GPU0 owns the entangled cut row" explanation unless new data support it.
- The bias **grows** with χ (0.042 → 0.045 → 0.056). Truncation-driven gauge error
  should shrink with χ, so the cause is still open. Step 1 below removes the bias
  whatever its cause; Step 1b measures the cause.
- χ=60 mixed binary versions, so its row is not usable yet. χ=20 has resid up to
  0.036 at late cycles, a real spatial component (see Step 4).

---

## Step 1 — Log a per-site probability, n_loc (removes the 6/11 factor)

`compute_pauli_profile` divides every site by a global sum `total_w = Σ_u f_u`, so the
logged value is a share of the total weight, about n(v)/N. Add the local ratio:

```
n_loc(v) = (w_X + w_Y + w_Z)_v / f_v ,   f_v = w_I + w_X + w_Y + w_Z  at site v
```

Numerator and denominator come from the same site and the same messages, so any
per-half scale cancels at that site. No 6/11, 16/9, 17/32 or 33/64 is needed. n_loc is
also the per-site probability that README and CLAUDE.md describe.

**Code (additive; existing output unchanged):**

`include/measures.hpp`, `compute_pauli_profile` (around line 2044):
```cpp
void compute_pauli_profile(const Grid& grid, const std::vector<Scalar*>& psi,
                           float* out_nid, bool skip_bp_converge = false,
                           float* out_nloc = nullptr)
...
for (int s = 0; s < (int)grid.n_sites; s++) {
    float nid = 0.f, fs = w[(size_t)s * D + 0];
    for (int d = 1; d < D; d++) { nid += w[(size_t)s * D + d]; fs += w[(size_t)s * D + d]; }
    out_nid[s] = nid * inv;                                    // unchanged
    if (out_nloc) out_nloc[s] = (fs > 1e-30f) ? nid / fs : 0.f;
}
```

Print a new line **after** `PAULI_NL`, in the same site order, with **no `n_bp` factor**
and with `%.7e` (n_loc is about N times larger than the share; `%e` also removes the
`%.7f` rounding in the tail):
```
PAULI_NLOC <step> <n_loc_0> ... <n_loc_{n_sites-1}>
```

**Where to add it:**
- `examples/main_pauli_sweep.cpp` (1GPU reference, call around line 529)
- `examples/main_pauli_sweep_2gpu_rect11x11.cpp` (calls around lines 934/938; print around 946)
- `scripts/gen_rect_2gpu_split.py` template (n_bp and print around lines 1096–1098), so
  regenerated binaries keep it. Then regenerate or patch `main_pauli_sweep_2gpu_rect7x14.cpp`.
- Later: 16x16, 16x32, 32x32, and `gen_rect_3gpu_split.py` (print around line 487).

Do not change `PAULI_NL`; existing scripts and papers read it.

### Step 1b — Measure the cause (one printf)

On each step, print the mean local weight per GPU and on 1GPU:
```
FMEAN <step> gpu0 <total_w0 / n_real0>  gpu1 <total_w1 / n_real1>     (2GPU)
FMEAN <step> all  <total_w / n_sites>                                  (1GPU)
```
Use only real sites (exclude ghosts; GPU1 excludes its local row 0). With PAULI_NL,
r ≈ ln(FMEAN_1GPU / FMEAN_2GPU-side). This tells us why the bias exists and why it
grows with χ, which the paper may need.

---

## Step 2 — Validation runs (one binary version for both 1GPU and 2GPU)

```bash
# A: steps 1-3, chi=60  (no truncation at steps 1-2: chi = 4, 28 < 60)
# B: 12 cycles, chi=40  (through the lower-edge hit at cycle 4)
python3 -I scripts/analyze_2gpu_bias.py --state NLOC --floor 1e-6 \
    --log1 <1gpu log> --log2 <2gpu log> [--cycles 1 12] --csv ... --plot ...
```
(`--state NLOC` works unchanged: the script reads `PAULI_<state>`. With `%.7e`, a
floor of 1e-6 is safe.)

## Step 3 — Pass criteria

| Run | Pass |
|-----|------|
| A, steps 1–2 | max relative difference ≲ 1e-5 (float32). Nothing is truncated, so ψ must be identical |
| A, step 3 | per-side medians ≈ 0, resid ≲ 1e-3 |
| B, cycles 1–12 | per-side medians ≈ 0 (|median| ≲ 2e-3), resid ≲ 1e-3, including cycles ≥ 4 |

## Step 4 — If it is not clean

- **Steps 1–2 differ by more than 1e-5:** ψ differs, so this is a gate-order issue,
  not BP. Dump ψ after step 1 on both runs and compare tensors. Check that the global
  gate order within a cycle is identical, especially where the cut-bond color falls
  (Color 3 on GPU1, Color 4 cut gates on GPU0 before the forward sync). Exp 0 showed
  1.4% at step 1, about ε² = 0.01: the size of a Trotter-ordering difference.
- **Medians ≈ 0 but resid grows at late cycles** (as at χ=20, 0.036): tabulate,
  per step, the BP iterations and final δ for both runs (the 2GPU log has 100-iteration
  spikes at steps 10, 12, 30, 31). If resid jumps exactly on the 2GPU non-converged
  steps and 1GPU converges there, the next fix is 2GPU BP convergence. Try starting the
  2GPU BP from the previous step's converged messages, or raise `--bp-max` on the
  spike steps only.
- **A local spatial error at the edge or the cut:** the CSV has (t, row, col, r). Plot r
  for the affected cycle as an 11×11 map; the shape (cut row, lower edge, corners)
  points to the code path.

## Step 5 — Report back

Write `NOTES_20261128_clean_2gpu_results.md` with the Step 3 table filled in (actual
numbers), the FMEAN values for χ=10/20/40, and which Step 4 branch applied, if any.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
