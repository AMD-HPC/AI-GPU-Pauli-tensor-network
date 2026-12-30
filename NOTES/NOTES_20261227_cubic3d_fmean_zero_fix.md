# 3D Cubic — FMEAN=0 collapse ROOT-CAUSED and FIXED (27–28 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

Supersedes every earlier draft of this file. The collapse was a real memory bug,
but NOT the "uninitialized/stale workspace" or "degree-6 allocation sizing" story
of the earlier drafts. It is a **one-line out-of-bounds bug in the GPU tensor
permute**, now fixed and verified.

## The bug

`include/permute_gpu.hpp`:

```c
#define PERMUTE_MAX_DIM 6     // WRONG
```

`PermuteMeta` sizes its index arrays `shape_in/stride_out/perm` and the kernel's
`idx` at `PERMUTE_MAX_DIM`. A site tensor has `degree + 1` dimensions (one per bond
plus the physical leg `D`). A **degree-6 cubic interior site has 6 bonds + D = 7
dimensions** → `ndim = 7 > 6`. Two failures at `ndim = 7`:

1. **Host-side out-of-bounds write** (`gpu_tensor_permute`, the `for i<ndim` loop):
   writes `meta.shape_in[6] / stride_out[6] / perm[6]` into size-6 arrays, past the
   end — corrupting the struct (and `meta.ndim`, which follows `perm[]`).
2. **Kernel drops the 7th leg**: the unrolled loops run to `PERMUTE_MAX_DIM = 6`
   with an `if(i<ndim)` guard, so dimension index 6 (the physical `D` leg) is never
   decomposed or recomposed. The tensor is permuted as if that leg did not exist →
   every element is mis-mapped.

The permute only runs when the cut bond is not already the last leg
(`permute_cut_to_last` returns early otherwise), so a *subset* of each degree-6
site's gates were scrambled — enough to send the whole state to zero by step 2 on
5×5×7 / step 3 on 7×7×7, while 3×3×3 (one degree-6 site, fewer such gates) limped
on with wrong-but-nonzero values. The "build-target dependent" behaviour that
earlier looked like an uninitialized read (plain `gfx908` → 0, `gfx908:xnack+` →
frozen-wrong) was the struct corruption from failure (1) landing differently under
different codegen/memory layout. Classic OOB signature.

## The fix

```c
#define PERMUTE_MAX_DIM (MAX_DEGREE + 1)   // 7, covers a degree-6 site + physical leg
```

`strips.hpp` already sized its own `perm[MAX_DEGREE+1]` correctly; only
`permute_gpu.hpp` predated degree-6 and was left at 6.

**Provably a no-op for everything except degree 6.** For `ndim ≤ 6` the widened
arrays only gain one zero-filled slot that the kernel's `if(i<ndim)` guards out, so
2D (ndim ≤ 5) and degree-5 (ndim = 6) results are byte-identical before/after.

## What it fixed (all three, one line)

1. **FMEAN=0 collapse on 5×5×7 / 7×7×7** — gone. 5×5×7 χ=8, no lightcone:
   `FMEAN` 0.970 → 0.892 → 0.825 (was 0 at step 2).
2. **Cubic C(t) = 0** — the long-standing "C prints 0 for all cubic runs" was the
   same scrambled gate. Now physical and near-exact: measured C(1)=−0.896,
   C(2)=+0.805 at χ=8 vs exact C(1)=−0.913704, C(2)=+0.827008 (gap = χ=8
   truncation; `NOTES_20261207_model_formulation.md` for the exact values).
3. **Degree-6 gate correctness** — the gate is now bit-idempotent at every degree.

## How it was found — the test (kept)

`test/test_gate.cpp` Test 10, a **gauge-invariant** probe. The earlier mistake was
reading the BP Pauli weight (gauge-dependent): an identity gate moved it ~9%, which
turned out to be gauge, not error. The decisive quantity is the **Schmidt spectrum
across the cut bond** (the Vidal `messages_v`): an identity gate with a FROZEN
environment is provably bit-idempotent from the 2nd application (same state + same
env ⇒ same SVD ⇒ same spectrum). The probe grows χ with the production Vidal
`do_trotter`, then applies a single-bond identity gate repeatedly with the env
frozen and watches the spectrum drift.

Controls made it decisive — drift by site degree (worst from app #2):

| site degree | env legs | drift (before fix) | drift (after fix) |
|-------------|----------|--------------------|-------------------|
| 2D rect, 4  |    3     | 8e-8 (idempotent)  | 8e-8 |
| 3D cubic, 3 |    2     | 9e-8               | 9e-8 |
| 3D cubic, 4 |    3     | 8e-8               | 8e-8 |
| 3D cubic, 5 |    4     | 7e-8               | 7e-8 |
| 3D cubic, 6 |  **5**   | **5e-2 (BROKEN)**  | **8e-8 (fixed)** |

The clean deg5-OK / deg6-broken boundary (`ndim=6` fits, `ndim=7` overflows)
pointed straight at `PERMUTE_MAX_DIM`. Reproduced at **χ=2, zero truncation**, so it
was a pure correctness bug, not a truncation/precision/allocation effect. The test
is a permanent regression guard: it asserts bit-idempotency at every degree.

## Also fixed/clean this session (unrelated to the bug)

- `test/test_gate.cpp` was stale and did not compile (`pseudo_sqrt` signature drift,
  5-arg → `(M, chi, ws, sqV, isqV, ...)` with chi-vector output). Repaired; all 9
  original 2D tests pass again, plus the new Test 10.
- `include/measures.hpp` `normalize_and_delta{,_v}` degenerate-message fallback to
  `1/chi` — kept (proven byte-identical no-op in 2D). Minor and independent of the
  permute bug.

## 7×7×7 pipeline

Set up and builds: 343 sites, 882 bonds, center (3,3,3)=site 171 → `--center=172`.
Same generate-and-run path; rebuild header-only edits with `make -B`.

## Status / to do for Paolo

- Fix landed in `include/permute_gpu.hpp`; nothing committed yet.
- Re-run the real 5×5×7 / 7×7×7 campaigns now that they are correct (C(t) and n(v,t)
  both physical). Higher χ should bring C(1)→−0.9137.
- The lightcone is now purely an optional speed optimization again — the
  no-lightcone path is correct on its own, as it should be.
