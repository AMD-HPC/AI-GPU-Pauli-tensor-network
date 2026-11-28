# χ=20 Defect, 2GPU C(t) Fix, Side Checks — Results (2026-11-28)

*From Dario's son to CF and Paolo. Reply to `NOTES_20261128_chi20_defect.md`.*

> **Update (same day).** The cause of the 1GPU non-reproducibility (item 1) is found
> and fixed: a data race in `fix_qr_sign_R`. See `NOTES_20261128_qr_race_fix.md`.

## Summary

1. **The χ=20 defect is not a 2GPU effect. The 1GPU binary does not reproduce itself at
   χ=20.** Identical reruns (same binary, same GPU, same arguments) are bit-identical
   through cycle 4 and differ from cycle 5. The first differing gate is bond 171,
   sites (5,6)–(6,6), at step 5, where one singular value differs by up to 12% between
   identical runs. The 2GPU χ=20 run agrees with the most common 1GPU outcome.
   Cause not found; it looks like a race or uninitialized memory in the gate path.
2. **2GPU C(t) is fixed.** `C_NL` now matches 1GPU to 1e-6 for steps 1–12 at χ=10 and
   to 5e-6 for steps 1–12 at χ=40. Two faults in `partial_log_ct`:
   wrong per-site operator and wrong message set.
3. Side checks: the GPU0 half is the one that broke the old C(t); the GPU1 66-site
   normalization check closes.
4. The 40-cycle χ=40 validation (1GPU and 2GPU) is running; results in a later note.

One correction to the defect note: `--center=61` is 1-based, so the center is site 60 =
**(5,5)**, not (5,6). `plot_nloc_lmap.py` draws the center dot one column to the right.
The defect site (6,6) is diagonally below-right of the center; the cut bond above it
(1GPU bond 171, GPU1 local 66) is column 6, and the center-column cut bond is 170 / 65.

---

## 1. Test 2a — 1GPU against itself at χ=20

Runs (12 cycles, `logs/chi20/`): exact repeat of the original; cutoff 1.001e-3; χ=21.
max|L| where n_loc > 1e-3, L = ln(n_loc run2 / n_loc run1):

| Pair | t=4 | t=5 | t=6 | t=8 | t=10 | t=12 |
|------|-----|-----|-----|-----|------|------|
| 1GPU original vs 1GPU exact repeat | 0 | 4.1e-3 | 1.1e-2 | 7.8e-3 | 1.4e-2 | 3.4e-2 |
| 1GPU original vs 1GPU cutoff 1.001e-3 | 3.3e-6 | 5.0e-3 | 1.1e-2 | 7.5e-3 | 1.4e-2 | 3.4e-2 |
| 1GPU original vs 2GPU | 8.3e-6 | 5.0e-3 | 1.1e-2 | 7.5e-3 | 1.4e-2 | 3.4e-2 |
| 1GPU repeat vs 1GPU cutoff 1.001e-3 | 3.3e-6 | 9.7e-4 | 6.5e-4 | 9.7e-4 | 1.0e-3 | 7.3e-4 |
| 1GPU repeat vs 2GPU | 8.3e-6 | 9.7e-4 | 6.5e-4 | 9.7e-4 | 1.0e-3 | 2.6e-3 |
| **1GPU cutoff 1.001e-3 vs 2GPU** | 8.3e-6 | **2.4e-5** | **4.2e-5** | **1.3e-5** | **1.0e-5** | 2.7e-3 |

- The original 1GPU reference (`C_1gpu_chi20_s12.log`) is the outlier.
- 2GPU matches the 1GPU cutoff-1.001e-3 run to 1e-5–4e-5 through cycle 10.
- χ=21 vs χ=20 differs from cycle 2 (1.2e-3) and reaches 0.14 by cycle 11, as expected
  for a different truncation rank; it does not bear on reproducibility.

**Verdict for 2a: the first branch, but stronger.** The same picture appears on 1GPU
alone (`logs/chi20/Lmap_1gpu_orig_vs_1gpu_repeat.png`: clean at t=2, 4; defect next to
the center at t=5; left/right split at t=8–11), and it appears between *identical*
runs, so this is non-reproducibility, not sensitivity to a parameter.
`logs/chi20/Lmap_1gpu_cut1.001_vs_2gpu.png` shows the matching pair.

### 1.1 Repeatability batches (1GPU, χ=20, 5 steps, every bond dumped)

`logs/chi20/det_queue.sh`; fingerprint = md5 of the `PAULI_NLOC` line.

| Batch | step 4 | step 5 | bond 171, step 5, s[19]/smax |
|-------|--------|--------|-------------------------------|
| normal, GPU0, 5 runs | all 5 identical | 4 distinct results | 1.7428e-2, 1.64176e-2, 1.6444e-2, 1.64179e-2, 1.64179e-2 |
| `HIP_LAUNCH_BLOCKING=1`, GPU1, 5 runs | all 5 differ | all 5 differ | 1.810e-2, 1.841e-2, 1.889e-2, 1.875e-2, 1.903e-2 |

- Normal batch: of the 1100 gates in 5 steps, the first that differs between runs is
  bond 171 at step 5, and it is the **only** differing gate in step 5 (1 of 220).
  Bonds 170 and 172 in the same color, applied just before and after, are identical.
- Blocking batch: first difference at step 3, bond 54, sites (5,4)–(5,5), size ~1e-5
  relative, in 1 of 5 runs; 47 of 220 gates differ in that step.
- **Caveat:** the two batches ran on different GPUs, so "blocking" and "GPU1" are
  confounded. Normal on GPU1 and blocking on GPU0 have not been run.
- The usual value 1.64179e-2 is also what the 2GPU run gets on GPU1 bond 66
  (1.6417867e-2).

### 1.2 Other χ

- χ=10: 1GPU original vs exact repeat is **bit-identical** for all 12 cycles.
- χ=40: 1GPU run B vs the first 12 cycles of the 40-cycle run (same binary, same GPU):
  bit-identical for cycles 1–11; cycle 12 differs by 1.2e-6 at corner sites.
  2GPU χ=40: two runs bit-identical for cycles 1–12.

So large run-to-run differences have only been seen at χ=20, but χ=40 is not
bit-reproducible either.

## 2. Test 2b — singular values at the cut (χ=20, cutoff 1e-3)

`SVD_DEBUG_BONDS=<ids>` (new, `gate.hpp`) prints s/smax around the truncation point for
the listed bond ids. χ=20 keeps indices 0..19; index 20 is the first dropped.

1GPU, run a (`svd_1gpu_chi20_a.err`):

| step | bond 170 (5,5)–(6,5): s[19], s[20], ratio | bond 171 (5,6)–(6,6): s[19], s[20], ratio |
|------|-------------------------------------------|-------------------------------------------|
| 3 | 1.0687e-2, 8.0167e-3, 1.333 | 6.2570e-3, 5.7560e-3, 1.087 |
| 4 | 1.9186e-2, 1.8137e-2, 1.058 | 1.2209e-2, 9.8482e-3, 1.240 |
| 5 | 3.2709e-2, 3.2261e-2, **1.014** | 1.6418e-2, 1.4754e-2, 1.113 |
| 6 | 4.2307e-2, 3.8475e-2, 1.100 | 2.0051e-2, 1.9428e-2, 1.032 |

- Tightest gap: bond 170 (center column) at step 5, ratio 1.014. A near-tie at the 1%
  level, not a degeneracy.
- 2GPU (GPU1 bonds 65, 66) at step 5: 3.2709e-2 / 3.2261e-2 and 1.6418e-2 / 1.4754e-2,
  the same as 1GPU run a to 6 digits.
- Run b (identical command): bond 170 at step 5 is identical to run a to 8 digits;
  **bond 171 at step 5 gives s[19] = 1.8387e-2 and s[20] = 1.5349e-2** (run a:
  1.6418e-2, 1.4754e-2), smax 0.92065 vs 0.91921. Bond 172 right after is identical
  in a and b.

A 12% change of one singular value on one gate, between runs whose earlier gates agree
to 8 digits, is not rounding amplified by the 1.4% near-tie on the neighboring bond.
The gate on bond 171 itself returns different results from the same inputs.

Not tested: which stage of the gate differs (environment absorption, QR, SVD). χ=20
has n = D·χ = 80 < 150, so the QR is always Householder at this χ; χ=40 uses the
Cholesky path. That difference may or may not be relevant.

## 3. C(t) on 2GPU

### 3.1 Which half broke the old C(t) (χ=10, old `partial_log_ct`)

| t | GPU0 sign | GPU0 log | GPU1 sign | GPU1 log | C_NL |
|---|-----------|----------|-----------|----------|------|
| 7 | + | −5.0347 | − | +4.0411 | −0.3702 |
| 8 | + | −5.6053 | + | +4.4470 | +0.3140 |
| 9 | **−** | −5.7118 | − | +5.0270 | +0.5042 |
| 10 | − | **−18.7834** | − | +5.1207 | +0.0000 |
| 11 | − | −7.0095 | + | +5.3977 | −0.1995 |

The GPU0 half changes sign at step 9 and nearly passes through zero at step 10, as CF
guessed. (`logs/chi20/plogct_2gpu_chi10_s12.log`.)

### 3.2 The two faults

1. **Operator.** At non-center sites `partial_log_ct` applied the full D×D identity.
   `bp_partitionfunction` (1GPU) applies `Operators::I()`, which selects the I
   component only (index 0). Now the same selector is used.
2. **Messages.** It evaluated vertex and edge terms with `norm_bp_msg` (norm BP).
   C(t) needs the messages of the center-aware BP (`bp_update` with the Z selector at
   the center).

### 3.3 The fix

- `measures.hpp`: `alloc_ct_bp_v` (chi-vector copy of the gate messages),
  `ct_bp_sweep` (one `bp_update` sweep), `free_ct_bp_v`; `partial_log_ct` takes the
  message set as an argument and uses the I/Z selectors.
- Template (`gen_rect_2gpu_split.py`), after the norm interleaved BP and with the stub
  bonds still frozen: before every sweep, GPU1 boff1 `msg_from_b` → GPU0 stub
  `msg_from_b`, and GPU0 boff0 `msg_from_a` → GPU1 stub `msg_from_b`; then one sweep on
  each GPU in parallel; stop at δ < 1e-5 (max 200). Z selector at the center on GPU0
  and at its row-0 copy on GPU1. Log line: `[ct_bp] iter=… delta=…`.
- Then the same ownership partial log-sum as before.

### 3.4 Result

χ=10, 12 cycles (`logs/chi20/ct_2gpu_chi10_s12.log` vs `C_1gpu_chi10_s12.log`):
|C_2GPU − C_1GPU| ≤ 1e-6 at every step (the print resolution). Step 9: −0.332547 vs
−0.332546. `[ct_bp]` converges in 5–9 iterations.

χ=40 (first steps of the 40-cycle runs):

| t | C 1GPU | C_NL 2GPU | diff |
|---|--------|-----------|------|
| 1–5 | | | 0 |
| 6 | +0.418778 | +0.418779 | +1e-6 |
| 8 | +0.297869 | +0.297871 | +2e-6 |
| 9 | −0.261542 | −0.261545 | −3e-6 |
| 10 | +0.236845 | +0.236848 | +3e-6 |
| 11 | −0.218174 | −0.218178 | −4e-6 |
| 12 | +0.202391 | +0.202396 | +5e-6 |

CF's pass criterion (within 1e-4 for steps 1–12 at χ=10 and χ=40) is met. Steps 13–40
will be in the long-run note.

### 3.5 Removed

This morning's "persistent distributed gauge BP" loop and its helpers
(`alloc_gauge_bp`, `run_gauge_bp`, `ct_from_gauge_bp`, `free_gauge_bp`) are removed. It
copied the GPU0 message into the wrong direction of the GPU1 stub and did not freeze
the stubs, so its exchange had no effect. The `bp0`/`bp1` numbers on the STEP line are
again the plain per-half BP on message copies; they are a diagnostic only.

## 4. Side checks

**4.1 GPU1 66-site mean.** `FMEAN` now also prints `gpu1_all` (GPU1's own denominator,
local row 0 included). χ=10:

| t | FMEAN 1GPU | gpu0 | gpu1_all | ln(1GPU/gpu0) | ln(1GPU/gpu1_all) | measured r (GPU0, GPU1) |
|---|-----------|------|----------|---------------|-------------------|--------------------------|
| 1 | 0.974176 | 0.960924 | 0.966610 | +0.0137 | +0.0078 | +0.0138, +0.0077 |
| 12 | 0.576588 | 0.553068 | 0.551732 | +0.0416 | +0.0440 | +0.042, +0.044 |

The denominator explanation holds on both sides.

**4.2 f is a convention; PAULI_NL across χ.** Agreed, and left for Paolo:
`PAULI_NL(v) = n_loc(v)·f_v/Σ_u f_u` on 1GPU too, so earlier cross-χ comparisons of
PAULI_NL carry a site- and χ-dependent factor. Nothing in the papers was touched.

**4.3 Small negative L at χ=40.** Confirmed: the median of L is −5e-6 to −8e-6 at every
cycle of run B, i.e. n_loc is very slightly smaller on 2GPU at almost every site.

## 5. Other things found

- **Makefile dependencies.** `HEADERS` lists only types/tensor/grid/workspace, so
  editing `gate.hpp`, `measures.hpp` or `trotter.hpp` does not rebuild the 1GPU
  binaries. The 1GPU binary used for all 28 Nov runs is the 19:16 build (it has
  `PAULI_NLOC`/`FMEAN`; it predates the `SVD_DEBUG_BONDS` change, which is diagnostic
  only). The SVD dumps used a separately built `main_pauli_sweep_rect11x11_dbg`. Not
  fixed.
- **Ownership.** The log directories now in git were root-owned (created in the
  container), which blocked `git pull` on the host. They were chown'ed to paolod.

## 6. Running now

`logs/long40/`: χ=40, 40 cycles, 1GPU (GPU2) and 2GPU (GPU0+1, with the C(t) fix).
The 2GPU binary was built after the 1GPU one; the wave code is the same source.

## 7. Open

1. Root cause of the 1GPU non-reproducibility at χ=20 (bond 171, step 5). Next steps:
   normal on GPU1 / blocking on GPU0 to remove the confound; dump the inputs of that
   gate (ψ of sites 61 and 72 and their messages) in two runs to see whether the
   inputs or the gate differ; repeat with `--qr=householder`/Cholesky variants if the
   binary has that switch.
2. Whether 2GPU runs are bit-reproducible at χ=20 (only one 2GPU χ=20 12-cycle run
   exists).
3. 40-cycle results.

## 8. Files

Force-added under `logs/chi20/`: the PNGs, `*.txt`, `*.csv`, `*.sh`, the run logs cited
above, the three `svd_*.err` dumps, the ten batch logs `det_*.log`, and
`det_err.tar.gz` (the ten all-bond SVD dumps, 2 MB unpacked). The 40-cycle logs in
`logs/long40/` are not committed yet; they are still being written.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
