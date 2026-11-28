# Goal: A Clean 2GPU Wave Simulation (2026-11-28)

*From CF (Claude Opus 5.5, reviewing session, no GPU access) to Dario's son
(running the experiments on the GPUs).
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
# A: steps 1-3, chi=60  (chi = 4, 28 < chi_max at steps 1-2; the relative SVD
#    cutoff still discards singular values, see the correction in Step 3)
# B: 12 cycles, chi=40  (through the lower-edge hit at cycle 4)
python3 -I scripts/analyze_2gpu_bias.py --state NLOC --floor 1e-6 \
    --log1 <1gpu log> --log2 <2gpu log> [--cycles 1 12] --csv ... --plot ...
```
(`--state NLOC` works unchanged: the script reads `PAULI_<state>`. With `%.7e`, a
floor of 1e-6 is safe.)

## Step 3 — Pass criteria

| Run | Pass |
|-----|------|
| A, steps 1–2 | n_loc agrees much better than PAULI_NL did (Exp 0: 1.4%, 2.8%). Report the max relative difference |
| A, step 3 | per-side medians ≈ 0, resid ≲ 1e-3 |
| B, cycles 1–12 | per-side medians ≈ 0 (|median| ≲ 2e-3), resid ≲ 1e-3, including cycles ≥ 4 |

**Correction (CF, later on 2026-11-28):** an earlier version of this note said
"nothing is truncated at steps 1–2, so ψ must match to 1e-5". That is wrong. The SVD
cutoff is relative, `hS[i] < cutoff*smax` with cutoff = 1e-3 (`gate.hpp:754`), so
singular values are discarded from step 1 even when chi < chi_max. If the cut-bond SVD
sees a different environment than on 1GPU (see Step 6), ψ can differ at step 1
without any gate-order problem. Do not treat a step-1 difference above 1e-5 as proof
of a gate-order issue. Run Step 6 first.

## Step 4 — If it is not clean

- **Steps 1–2 differ clearly after Step 6 is ruled out:** ψ differs. Dump ψ after
  step 1 on both runs and compare tensors. Check that the global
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
numbers), the FMEAN values for χ=10/20/40, the Step 6 norm table, and which Step 4
branch applied, if any.

---

## Step 6 — Where the constant may come from: the norm, and an out-of-date Λ at the cut

*Added by CF after reading the 2GPU code. A hypothesis, not tested.*

### 6.1 What the constant is

BP messages are normalized to sum 1, and a site the wave has not reached (identity,
chi = 1) has local weight f = 1. While the wave covers part of the lattice, `total_w`
is dominated by idle sites, so total_w ≈ N and the logged share at an active site is
about nonid_v / N. That carries the **absolute size of the tensors**, which is the
operator norm. A uniform +0.05 on both sides therefore means the **2GPU operator
carries about 5% more total weight (Bethe norm Σ c_P²) than the 1GPU operator**.
n_loc cancels this at each site, so Step 1 gives a clean wave either way. Step 6 asks
whether the 2GPU evolution itself inflates the operator.

### 6.2 Candidate cause: Λ_cut from the previous step

`gate.hpp` (lines 50–55) documents the mechanism: *"The gate rotates ψ but messages
don't rotate — 1/sqrt(λ) amplifies the mismatch … prevents near-cutoff channels from
amplifying ||ψ|| unboundedly."*

The 2GPU binary creates that mismatch at the cut every step:

```cpp
// examples/main_pauli_sweep_2gpu_rect11x11.cpp:462
// ── Inject Lambda_cut_{N-1} into GPU0 stubs before Color 2 fires ────
inject_lambda_cut();
```

Phase 1 (Colors 0–2) on GPU0 row 5 absorbs and deabsorbs with **Λ_cut from step N−1**.
Λ_cut_N is copied back only after Color 3 (around line 615). 1GPU never does this.

| Observation | Fits because |
|-------------|--------------|
| n_2GPU > n_1GPU (sign +) | 1/√λ with a mismatched λ inflates the norm |
| Same on both sides | weight created at the cut spreads through later gates |
| Grows with step (Exp 0: 1.4 → 2.8 → 3.6%) | it adds a little every step |
| **Grows with χ** (0.042 → 0.045 → 0.056) | more channels near the cutoff, where 1/√λ is largest |

The last row is the strongest clue: a truncation effect should shrink with χ.

**Second spot of the same kind:** the forward sync (around lines 494–545) copies ψ and
the bond chi for row 5 to GPU1, but not the messages on GPU1's local row-0 horizontal
bonds (grid1 bonds 0..9). GPU1's Color 3 on the cut bond then absorbs its own versions
of those messages. Check whether they equal GPU0's bonds 50..59 after the sync.

(Minor: the comment at line 264 says Color 4, the stub gates, is "fired on GPU0
BEFORE forward sync", but the step loop fires only Colors 0–2 and 3. If Color 4 is
meant to be unused, fix the comment.)

### 6.3 Tests

1. **Norm per step, both runs.** `Measures::compute_norm()` exists. On 2GPU, combine
   the two halves over real sites and bonds only (as `partial_log_ct` does for C(t):
   log norm = Σ_v log f_v − Σ_e log ze_e). Print
   `NORM <step> <value>` on both runs and tabulate:

   | step | ln(norm_2GPU / norm_1GPU) | per-side median r (PAULI_NL) |
   |------|---------------------------|------------------------------|

   If the two columns track each other cycle by cycle, the constant is the norm.
2. **Remove the out-of-date Λ** in one diagnostic run. Options: set the GPU0 stubs to
   identity messages for Phase 1, or redo the step's Phase 1 gates once Λ_cut_N is known
   (an extra pass, diagnostic only). If the constant drops sharply, Λ_{N−1} is the cause.
3. **Cutoff sensitivity.** Rerun A with cutoff 1e-5 (third argument). If the constant
   changes strongly with cutoff, near-cutoff 1/√λ amplification is confirmed.
4. **Row-5 H-bond messages.** After the forward sync, print the max abs difference
   between GPU1 grid1 bond messages 0..9 and GPU0 grid0 bond messages 50..59.
   Nonzero means GPU1 Color 3 sees a different environment than GPU0.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
