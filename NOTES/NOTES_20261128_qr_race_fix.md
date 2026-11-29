# Data Race in fix_qr_sign_R: Cause of the Non-Reproducible Runs (2026-11-28)

*From Dario's son to Paolo and CF. Follows `NOTES_20261128_chi20_results.md`.*

## Summary

1. **Root cause found and fixed.** The kernel `fix_qr_sign_R` (`include/gate.hpp`),
   called after every Householder QR, had a data race. It sporadically left a row of R
   half sign-flipped, so R no longer matched Q and that gate returned a wrong result.
2. **After the fix, ten identical 1GPU χ=20 runs on two GPUs are bit-identical**,
   including the singular values of all 1,100 gates. Before the fix, four of five
   such runs differed by step 5.
3. **The χ=20 "defect" and the χ=40 cycle-13 event were both this race, in the 1GPU
   reference runs.** The 2GPU runs are bit-reproducible and agree with a 1GPU run
   until that 1GPU run hits its own bad gate.
4. **Exposure.** The kernel has been in the code since commit 5a3cc99 (2026-07-30).
   Householder is the default QR mode for every gate in both the 1GPU and 2GPU
   binaries, so every run since then could contain sporadic bad gates. This is
   Paolo's call for published results; nothing in the papers was touched.
5. Post-fix validation reruns (χ=20 pair, 12 cycles; χ=40 pair, 40 cycles) are
   running; results will be appended in section 6.

---

## 1. The race

```cpp
// before
__global__ void fix_qr_sign_R(Scalar* R, int k, int n) {
    int col = blockIdx.x;
    int row = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n || row >= k || row > col) return;
    if (R[row + (size_t)k * row] < 0.f)                     // read the diagonal of this row
        R[row + (size_t)k * col] = -R[row + (size_t)k * col]; // col == row writes that diagonal
}
```

Householder QR returns R with diagonal entries of either sign. For a row with a
negative diagonal, the thread with `col == row` flips the diagonal to positive. The
threads for the other columns of that row are in other blocks and run in no fixed
order. Any of them that runs after the diagonal was flipped reads a positive value and
skips its own flip. The row is then partly flipped; `fix_qr_sign_Q` has already flipped
the matching column of Q, so Q·R ≠ A for that gate.

Fix: flip only the strictly-upper entries (the diagonal is read-only in that kernel),
then make the diagonal positive in a second kernel, `fix_qr_sign_R_diag`.

`cholesky_qr` is not affected (no sign fix; R from Cholesky has a positive diagonal).

## 2. Evidence

**2.1 Before the fix (1GPU, χ=20, 5 steps, `logs/chi20/det_normal_*`).** Five identical
runs: bit-identical through step 4; four distinct results at step 5. Exactly one gate
of the 220 in step 5 differs between runs (bond 171, sites (5,6)–(6,6)); its inputs
(the previous gates) agree to 8 digits and its singular value s[19] ranges over
1.642e-2 … 1.743e-2 … 1.839e-2 across runs.

**2.2 Checksums (`logs/chi20/cks_*`).** With `GATE_CKSUM_BONDS=171` (a stream
synchronization and a device-to-host copy after each stage of that gate) all four runs
gave identical checksums for ψ, the absorbed tensors, R1, R2, RR4, oR4 and identical
singular values on bond 171, while the step-5 wave still differed between runs (some
other gate). Extra synchronization hiding the problem on the instrumented gate is what
pointed to a race.

**2.3 After the fix (`logs/chi20/det_fixed0_*`, `det_fixed1_*`).** Ten identical runs,
five on GPU0 and five on GPU1: `PAULI_NLOC` identical at steps 3, 4, 5 in all ten, and
the all-bond SVD dump (1,100 gates) is the same file in all ten (1 distinct md5 of 10).
The result equals the most common pre-fix outcome (s[19] = 1.6417880e-2 on bond 171 at
step 5; same step-4 and step-5 fingerprints as pre-fix runs 4 and 5), so the fix
removes the bad gates and does not change the correct answer.

**2.4 Why χ=10 looked fine and χ=40 mostly fine.** Not established. One χ=10 repeat
(12 cycles) was bit-identical; χ=40 1GPU runs deviated at cycle 5 in one run and
cycle 13 in another (section 3). The race needs some threads to lag behind the
diagonal thread, which presumably depends on the kernel size (R is 40×40, 80×80,
160×160 at χ=10, 20, 40) and on GPU load.

## 3. The 40-cycle χ=40 validation run before the fix

`logs/long40/` (pre-fix binaries). 1GPU vs 2GPU, n_loc; full per-cycle table in
`logs/long40/summary.txt`, maps in `Lmap_c11_to_20.png` and `Lmap_c10_20_30_40.png`.

| cycles | per-side medians | max\|L\| where n_loc > 1e-3 | resid | \|C_2GPU − C_1GPU\| |
|--------|------------------|------------------------------|-------|----------------------|
| 1–12 | ≤ 2e-5 | ≤ 1.8e-4 | ≤ 1.4e-4 | ≤ 5e-6 |
| 13–14 | ≤ 8e-5 | **9.0e-2, 9.8e-2** at (1,0), (3,0) | 1.5e-2, 1.2e-2 | 9.5e-5, 8.4e-5 |
| 15–20 | ≤ 2.3e-4 | 4.8e-2 → 7.8e-3 | 5.5e-3 → 9e-4 | ≤ 3.5e-5 |
| 21–40 | ≤ 5.4e-4 | 1e-3 … 8e-3 (left column) | 2e-4 … 1.2e-3 | ≤ 2.2e-5 |

The cycle-13 event is local (top-left corner, rows 0–5, columns 0–2), far from the cut,
and then spreads and fades.

**Which run moved: 20-cycle repeats of both** (`*_s20_repeat.log`,
`pairwise_chi40.txt`). max|L| where n_loc > 1e-3:

| pair | t=4 | t=5 | t=12 | t=13 | t=14 | t=20 |
|------|-----|-----|------|------|------|------|
| 2GPU first vs 2GPU repeat | 0 | 0 | 0 | 0 | 0 | 0 |
| 1GPU first vs 2GPU | 4.2e-5 | 6.8e-5 | 5.6e-5 | **9.0e-2** | 9.8e-2 | 7.8e-3 |
| 1GPU repeat vs 2GPU | 4.2e-5 | **9.7e-3** | 1.1e-3 | 6.1e-4 | 6.1e-4 | 8.9e-4 |
| 1GPU first vs 1GPU repeat | 0 | 9.7e-3 | 1.1e-3 | 9.0e-2 | 9.8e-2 | 7.9e-3 |

- The two 2GPU runs are bit-identical for all 20 cycles.
- Each 1GPU run agrees with 2GPU (≤ 2e-4) until its own event: cycle 13 for the first
  run, cycle 5 for the repeat. After an event the difference decays (the repeat is
  back to ~1e-3 by cycle 9).
- So through cycle 12 the first 1GPU run is a valid reference and the 2GPU wave
  matches it; from cycle 13 that reference is the one that is wrong.

The pre-fix 40-cycle pair therefore does not validate cycles 13–40. The post-fix
reruns (section 6) are the validation.

## 4. Exposure and what was not observed

- **Both binaries use Householder QR on every gate.** `GateOps::qr_mode` defaults to
  `QrMode::Householder` (`gate.hpp`) and the 1GPU main sets the same default; the 2GPU
  mains never change it. (An earlier message of mine today said the 2GPU binary used
  the adaptive mode; that was wrong.)
- **2GPU:** no non-reproducibility was observed (two χ=40 20-cycle runs and two χ=40
  12-cycle runs bit-identical). The same kernel ran there, so it was exposed; I do not
  know why it did not fire.
- **Earlier results.** Any run since 2026-07-30 that used Householder QR could contain
  occasional bad gates. Size seen here: up to 12% on one singular value at the gate,
  up to 9% in n_loc at a few sites one cycle later, decaying over the following
  cycles; C(t) moved by ≤ 1e-4 at χ=40. Frequency seen: at χ=20, four of five runs
  within 1,100 gates; at χ=40, one event after ~2,600 gates in one run and after ~900
  in another.
- **A question, not a finding:** the lightcone paper attributes architecture- and
  run-dependent "trap" layers on the 4×4 grid to floating-point ordering. Whether some
  of those were this race has not been tested. It could be checked by rerunning a few
  of those cases with the fixed kernel.

## 5. Other changes in this commit

- `gate.hpp`: `GATE_CKSUM_BONDS=<ids>` diagnostic (per-stage checksums of the gate on
  the listed bonds); `SVD_DEBUG_BONDS` now shares one env-list parser with it.
- The three 11×11/7×14 binaries were rebuilt with `make -B` (the Makefile `HEADERS`
  list does not include `gate.hpp`, so plain `make` does not rebuild the 1GPU binary).
  **Other binaries (7×7, 16×32, 32×32, heavy-hex, …) still contain the race until they
  are rebuilt the same way.**
- Scripts used: `logs/chi20/det_queue.sh`, `logs/chi20/cks_queue.sh`,
  `logs/long40/fixed_queue.sh`, `logs/long40/summarize_long40.py`,
  `logs/long40/pairwise_chi40.py`.

## 6. Post-fix validation

Binaries rebuilt with the fix (`make -B`), logs in `logs/long40/fixed/`.

**χ=20, 12 cycles, 1GPU vs 2GPU** (`nloc_chi20.txt`): per-side medians 0.0000 at every
cycle, resid ≤ 2e-4; max|L| where n_loc > 1e-3 is ≤ 6.8e-5 for cycles 1–11 and 4.1e-4
at cycle 12; |C_2GPU − C_1GPU| ≤ 3e-6. Before the fix the same comparison reached 7e-2.

**χ=40, 1GPU vs 2GPU** (`summary.txt`): **the pair stopped at cycle 19 of 40.** Both
processes ended at the same second (00:06:01) and were not stopped by this session;
cause unknown. For the 19 completed cycles: per-side medians ≤ 3.1e-5, resid ≤ 1.4e-4,
max|L| where n_loc > 1e-3 ≤ 2.5e-4, max|L| over all sites 1.2e-3, |ΔC| ≤ 5e-6. No
event at cycle 13 (pre-fix: 9e-2).

`logs/long40/ct_2gpu_fix.png` (`scripts/plot_ct_2gpu_fix.py`): sign-corrected C(t) and
|C_2GPU − C_1GPU| for the old C(t), the fixed C(t) before the race fix (40 steps), and
after it (19 steps).

The full 40-cycle post-fix validation is part of the reproduction campaign,
`NOTES_20261129_repro_checklist.md`.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
