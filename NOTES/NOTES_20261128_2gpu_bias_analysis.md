# 2GPU Bias Analysis — 2026-11-28

> **CORRECTION (2026-11-28, later the same day).** Two things in this note were wrong:
>
> 1. **Sign.** The plots use `RdBu_r`, where red is *positive* ln(n_2GPU/n_1GPU). The
>    logged share is **larger on 2GPU** (n_2GPU > n_1GPU, +4% to +6%), not smaller.
>    The lines below have been corrected.
> 2. **Cause.** The section "Source of the bias" blamed independent split-domain
>    truncation. That is superseded: the difference is a per-half normalization factor
>    in `compute_pauli_profile` (each half divides by its own `total_w`, then ×6/11).
>    With the per-site ratio `n_loc` the difference disappears. See
>    `NOTES_20261128_bias_scalar_results.md` and `NOTES_20261128_clean_2gpu_results.md`.
>    The "α < 1, signal reduced" estimates further down follow from the wrong sign and
>    wrong cause; ignore them.

## What we found

### C(t) vs n(v,t) behavior at chi=10

| Observable | At step 9 (failure) | Assessment |
|-----------|--------------------|-|
| C(t) | WRONG sign (+0.504 vs expected -) | Gauge failure |
| n(v,t) KL vs 1GPU | 2.4×10⁻⁶ | Essentially identical |
| n(v,t) spatial ratio | Uniform +4% to +6% (2GPU larger) | Systematic offset in the logged share |

### Spatial plot ln(n_2GPU / n_1GPU) for cycles 6-9

**RED = n_2GPU > n_1GPU throughout the wavefront (uniform).** (`RdBu_r`: red is positive.)

The 2GPU logged share is systematically larger than 1GPU everywhere at chi=10:
- Not localized to the cut boundary
- Not localized to the frontier
- Present across all 4 cycles (6,7,8,9) equally
- Magnitude: ln-ratio ≈ +0.04 to +0.06
- C(t) failure at step 9 adds NO additional spatial signature

---

## Is 2GPU biased?

**Yes, at chi=10 — systematically, not randomly.**

### Source of the bias  — SUPERSEDED, see the correction at the top

The 2GPU truncates each 6×11 half-domain INDEPENDENTLY at chi=10.
The 1GPU truncates the full 11×11 state at chi=10.

These are DIFFERENT truncation strategies:
- 1GPU: optimal Schmidt basis for the GLOBAL 11×11 state
- 2GPU: optimal Schmidt basis for each HALF separately

At chi=10 (severely truncated), the split-domain optimal basis loses cross-domain
correlations. These correlations contribute to n(v,t) weight across the grid. When
lost, the total weight is reduced → 2GPU shows lower n(v,t) than 1GPU everywhere.

This is NOT a measurement BP issue or a Trotter ordering issue — it's the fundamental
consequence of independent domain truncation. The magnitude scales with how much
cross-domain entanglement exists at the given chi and time step.

### Why it's uniform (not localized)

The cross-domain entanglement at the cut is not purely localized to the boundary
sites. After the wavefront spreads across both domains (cycles 6+), the entanglement
is distributed throughout. The truncation loss affects all sites approximately equally.

### Does it cancel in the seismic differential?

For seismic/tomography: δn = n_pert - n_base.

If the bias is **multiplicative** (n_2GPU ≈ α × n_1GPU with α < 1):
- Base: n_base_2GPU = α × n_base_1GPU
- Perturbed: n_pert_2GPU = α × n_pert_1GPU
- Differential: δn_2GPU = α × δn_1GPU → signal reduced by factor α, but RATIO preserved

If the bias is **additive** (n_2GPU = n_1GPU - β):
- Differential: δn_2GPU = δn_1GPU → cancels exactly

The spatial plot suggests mostly **multiplicative** bias (uniform fractional offset),
so the detection SIGNAL is reduced but not eliminated. The SNR for seismic detection
is α × (1GPU SNR). At chi=10, α ≈ 0.9 (10% reduction). At chi=40+, α ≈ 0.99.

**For calibration: if both base and perturbed runs use the SAME 2GPU setup,
the multiplicative bias cancels in the RATIO n_pert/n_base and in normalized δlnT.**

---

## Idea 2 (persistent distributed BP) results

| Strategy | Steps 1-8 | Step 9 |
|---------|-----------|--------|
| Default bp=100 | C(t) drifts from cycle 7 | Type 2 failure (δ=24) |
| Idea 1 (bp=50000) | Worse (overcompensates) | Barely fixes sign |
| Idea 2 (persistent) | C(t) tracks 1GPU well | Type 1 trap (δ<1e-5, wrong sign) |
| Idea 2 + bp=500 | Identical to idea 2 | Still trapped |

**Idea 2 key result:** The persistent distributed gauge BP correctly synchronizes
the gauge between the two half-grids for steps 1-8. Step 7-8 accuracy improves
dramatically (step 8 error: 36% → 13%). Step 9 is a genuine fixed-point trap —
iterations cannot help.

**Step 9 at chi=10:** The BP converges to a spurious fixed point (Type 1) due to
the 2GPU Trotter asymmetry breaking C4 symmetry numerically. At chi=40+, the same
step 9 converges correctly (bp=9 iters, correct sign not verified without idea 2).

---

## Open questions

1. **Is the chi=10 step 9 trap also present at chi=40 without idea 2?**
   We know chi=40 step 9 had bp=9 (converged), but we didn't have C(t) output then.
   The chi=40 idea 2 run showed C_NL 9 = +0.369 (wrong sign with converged BP) →
   yes, same Type 1 trap. The 2GPU C4 asymmetry enables traps at any chi.

2. **Is the n(v,t) bias multiplicative or additive?**
   If multiplicative: seismic δlnT is unaffected (cancels in ratio).
   If additive: signal reduced but detection threshold shifts accordingly.
   Need to verify at chi=40 (smaller bias, cleaner test).

3. **Does the step 9 C(t) trap affect n(v,t)?**
   The spatial plots confirm: NO. The KL divergence is flat across cycles 6-10.
   The gauge failure in C(t) leaves no spatial signature in n(v,t).

4. **Fix for step 9 Type 1 trap:**
   Alpha-damped BP retry (paper §6.3): when C(t) sign flips, retry with α=0.5.
   Need to implement C(t) sign check + alpha retry in the distributed BP loop.

---

## Next steps

1. Test idea 2 at chi=40 with C(t) sign-check → verify step 9 behavior
2. Repeat spatial ratio plot at chi=40 (expect much smaller bias ~1%)
3. Implement alpha retry: when C(t) has wrong sign, retry outer iteration with α=0.5
4. Run seismic experiment with 2GPU to verify δlnT is unaffected by the systematic bias
