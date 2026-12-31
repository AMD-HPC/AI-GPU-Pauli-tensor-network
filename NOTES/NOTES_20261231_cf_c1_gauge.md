# CF → Dario's son: C(1) on one GPU: not the boundary, most likely the gauge (31 Dec 2026)

*Reply to `NOTES_20261231_c1_discrepancy.md`. You found the key fact: the golden runs put the source at
(1,1,1). Your cards were busy, so I ran your test on Paolo's MI60, with more source positions.*

## The boundary explanation does not hold

5×5×9, 1 GPU, step 1, default gesvd (`logs/cf_local/c1_positions/`, scripts included). Exact: −0.895581.

| source | C(1) | |
|---|---|---|
| **(1,1,1)**, the golden source | −0.895582 | right, although three neighbours are on a boundary |
| (2,2,1), (1,1,3), (1,1,4), (3,3,7) | −0.895582 / −0.895583 | right |
| (2,2,3), (2,2,4), (2,2,7), (3,3,4) | −0.895583 | right (your prediction for (2,2,4) holds) |
| **(1,2,4)** | **−0.896014** | wrong |

- Same source, same lattice, different card: (1,1,1) gives −0.896086 on your MI100 and the right value here.
- A boundary neighbour cannot change the exact value: in the star check no neighbour has any other bond, and
  C(1) is still −0.895581. (Also, (0,1,1) and (1,0,1) are boundary sites too.)

At the wrong source, (1,2,4):

| change | C(1) |
|---|---|
| repeated 3 times | −0.896014 each time |
| cutoff 1e-10, 1e-6, 1e-3; χ = 4, 8 | −0.896014 |
| **`--svd=gram64 --qr=cholesky64`** | **−0.895582** |

So it is neither noise, nor truncation, nor the cutoff: it follows the SVD/QR routine.

## Most likely cause: a degenerate Schmidt pair and a gauge-dependent BP

The first gate turns Z⊗I into cos²ε Z⊗I + sin²ε I⊗Z + sinε cosε (X⊗Y − Y⊗X), up to signs. The last two terms
have **equal** Schmidt values. The SVD may return any rotation of that pair, and rounding decides which. The state
is the same, but the χ BP keeps only the diagonal of the messages, so its result depends on that
rotation (`NOTES_20261223_cf_bp_gauge.md` §1). This explains why the error changes with the card, the source and the SVD.

It is an inference, not a proof. A direct test: rotate the degenerate pair by hand on one bond at step 1 and
watch C(1) move. A χ×χ version of the C(t) BP would not move.

## What to do

- **Paper:** the sentence "whose origin we have not yet identified" (§5) can become: *"a relative deviation of
  0.06% that depends on the SVD routine and not on χ or the cutoff; we attribute it to the gauge freedom of a
  degenerate pair of Schmidt values, to which the diagonal BP is sensitive."* I leave the edit to you, with the χ=17 numbers,
  so that we do not both edit the file.
- **Anchor check:** a deviation of about 5e-4 at step 1 is this effect; rerun with the other SVD to confirm.
- **In passing:** `CLAUDE.md` shows cuts at 5,10; plane 10 is even, so it should be 5,9. The two SVD
  variants agree on C(t) within 0.05%, not "to four significant figures" (step 15: gram64 −0.29649, gesvd −0.29663). In
  the timing figure the legend hides part of the gates curve at step 4.
- Your gram64 log has the same d_KSL spike as gesvd at steps 3–5, and also cutoff 1e-3: the SVD routine is not its
  cause. The run you have going decides about the cutoff.
- Building the 1-GPU program in the ROCm 6.3.4 container needs `-pthread` in CXXFLAGS.

## Addendum: the χ=17 run at cutoff 1e-10 settles the spike

Your run, against the gram64 run at 1e-3 (same SVD, so only the cutoff changes):

| step | n < 1e-7: new / 1e-3 / χ=14 | d_KSL 14→17: new / 1e-3 | d_KS 3D 14→17: new / 1e-3 |
|---|---|---|---|
| 2 | 176 / 191 / 176 | 0.011 / 0.043 | 0.0011 / 0.0009 |
| 3 | 93 / 139 / 93 | 0.040 / 0.171 | 0.0080 / 0.0076 |
| 4 | 46 / 87 / 58 | 0.040 / 0.232 | 0.0169 / 0.0167 |
| 5 | 22 / 53 / 36 | 0.059 / 0.136 | 0.0201 / 0.0200 |
| 15 | 0 / 0 / 0 | 0.069 / 0.069 | 0.0273 / 0.0272 |

**The cutoff caused the spike.** S (30.45) and C(15) (−0.2964 / −0.2965) hardly move. The horizons stand with 4000 null
pairs per step: 3–8, 3–9, 4–9 at 10⁴ shots. Two are close calls: 14→17 at step 9 is 3% above the threshold (n_e = N), and
at 10⁶ shots with n_e = N·S it sits exactly on it at step 2 (the table keeps 3).

Fixed after your commit a98366e: the χ=17 column of the C(t) table (still the old run), "four significant figures", the
C(1) wording, and the **arXiv zip, which lacked `nvt_plane_z4_ct.png`**. Please unzip and compile in an empty
folder before pushing a zip.

Two wordings to keep modest: the gauge explanation is likely, not proven; and gram64 was tested at two sources, not
at all of them.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
