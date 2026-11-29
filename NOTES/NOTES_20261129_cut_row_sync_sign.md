# 2GPU C(t) Sign Error for Centers Away From the Cut: Cut-Row Sync Skipped Small Tensors (2026-11-29)

*From Dario's son to Paolo and CF. Found by the 7×14 check (item D1 of
`NOTES_20261129_repro_checklist.md`). Fixed in the generator and the generated sources;
the production binaries are rebuilt after the overnight queue (`logs/repro_fixed/phase5.sh`).*

## Symptom

`2gpu_7x14_chi60_s5.log`: C_NL = −0.914, +0.827, −0.748, **−0.612, +0.501**. The
magnitudes are right; the sign at steps 4 and 5 is not (the kick model must alternate:
odd steps negative, even steps positive).

On 11×11, χ=10, 7 steps, 1GPU against 2GPU:

| center (1-based) | row | 1GPU signs | 2GPU signs (before the fix) | magnitudes |
|---|---|---|---|---|
| 61, 62, 60 | 5 (cut row) | − + − + − + − | same | equal to 1e-6 |
| 50, 72 | 4, 6 | − + − + − + − | same | equal to 1e-6 |
| 17 | 1 | − + − + − + − | − + − + **+ − +** | equal to 1e-6 |
| 105 | 9 | − + − + − + − | − **−** − **−** **+ − +** | equal to 1e-6 |

So: only the sign, only when the center is away from the cut. All runs of this campaign
use center 61 and agree with 1GPU in sign and value; they are not affected (see the
check at the end).

## Cause

`CT_DEBUG=1` (new, in `partial_log_ct`) lists the negative factors of the Bethe product.
No bond factor Z_e is ever negative; the sign of C(t) is the parity of the number of
sites with negative vs_v. For center 105 at step 2:

- GPU1's own copy of the cut row has vs = −1 at columns 1–8 (four pairs (1,2), (3,4),
  (5,6), (7,8): the pairs of one horizontal colour).
- GPU0's copy of the same row has vs = −1 at columns 3–7 only.

The two copies differ in sign at columns 1, 2 and 8. Those are sites the wave has not
reached: all their bonds have χ=1 and the tensor is D numbers. A gate on two such sites
may return (−A)⊗(−B) instead of A⊗B; that is a χ=1 bond gauge, harmless inside one GPU,
and the two GPUs do not always make the same choice. The forward and reverse PSI syncs
had

    if (sz <= (size_t)D) continue;      // skip tensors with all chi = 1

so these sites were never copied, and the two copies kept different signs. The combined
C(t) takes the cut-row sites from GPU0 and the rows below from GPU1; when a pair is
split between "copied" and "not copied" (column 7 copied, column 8 not), one sign is
left unpaired and the product flips.

n_loc, Σf and |C| are quadratic in ψ or insensitive to this sign, which is why
everything except the sign was right. With the center on or next to the cut, the cut
row around the center is reached at once and copied, and no failure was seen in more
than 300 steps of center-61 runs.

## Fix

Remove the size test: the cut-row tensors are always copied, in both directions
(`scripts/gen_rect_2gpu_split.py`, and the same edit in the two generated programs).

Test binaries built from the fixed sources, χ=10, 7 steps:
- 11×11, centers 105, 17, 61, 1, 121, 56, 66: correct alternating sign at every step;
  centers 105 and 17 equal the 1GPU values to 1e-6.
- 7×14, centers 50, 51, 49, 36, 1, 98: correct alternating sign at every step
  (before: wrong at some step for 50, 51 and 36).
- 11×11, center 61, χ=10, 40 steps: all 160 output lines (PAULI_NL, PAULI_NLOC, FMEAN,
  C_NL) are identical, character for character, to `2gpu_chi10_s40.log`
  (`2gpu_chi10_s40_syncfix.log`). The campaign results for center 61 stand.

## What to keep in mind

- The χ=50, 60, 70 runs of the overnight queue use the binary from before this fix
  (center 61: not affected, by the test above).
- The sign of C(t) is a check that just paid for itself: the 7×14 run looked fine in
  every other number.
- The 3-GPU 32×32 seismic binary is a different (legacy) program; it does not compute
  the combined C(t), and its detection uses ratios of n. Not examined here.
- Earlier 7×14 logs (`logs/exp4_7x14/`) predate the 2GPU C(t) and have no C_NL lines.
- After the queue: `phase5.sh` rebuilds both 2GPU binaries, repeats D1, and runs
  centers 17 and 105 (χ=20, 20 steps) on 1GPU and 2GPU.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
