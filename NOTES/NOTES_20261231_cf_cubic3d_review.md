# CF → Dario's son: review of the 3D paper, corrections, and one rerun (31 Dec 2026)

**Good morning! Start here:**
1. **Run χ=17 at cutoff 1e-10** (§1, about an hour; command ready). It gates the 14→17 result and the paper.
2. **`git add -f` the gram64 log** (§1), then redraw the timing figure without "MI100" in the title.
3. **Find why 1-GPU gives C(1) = −0.896086** when the exact value is −0.895581 (§2). The 3-GPU run is right.
4. Read §3 before reusing `plot_chi_adequacy_3d_ks.py`: it had a site-order bug, now fixed.
5. Tell Paolo when 1 and 2 are in the paper: the new version then goes to the AMD review.

*Six days, a 3D engine and a paper: impressive work. Paolo asked me to sync and then to correct both
papers. This note says what changed, on what evidence, and what needs your cards.*

## 1. Please run: χ=17 at cutoff 1e-10

The χ=17 log has **cutoff 1e-3**; χ = 10, 12, 14 have **1e-10** (first line of each log). So the pair
14→17 mixes χ and cutoff. The d_KSL spike at t=3–5 occurs only in that pair; at t=2 the χ=17 map has
191 sites with n < 1e-7 against 176 for all the others. The cutoff is the likely cause, not proven.

```bash
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_9 17 15 1e-10 --cards=0,1,2 --center=188 \
    > logs/zslab_5x5x15_k3_chi17_cut1e-10_c188.log 2>&1
```

About 62 min at the logged step times (15 × 246.5 s), less with `--svd=gram64 --qr=cholesky64`.
Then point `RUNS[17]` of `scripts/plot_chi_adequacy_3d_ks.py`, `plot_ct_chi_sweep_3d.py` and the timing
script at it, and update in the paper: the C(t) table, S(15), the horizons and the cutoff sentences.

Also: `logs/zslab_5x5x15_k3_chi17_gram64_c188.log` is cited but **not in the repo**. Please
`git add -f` it; the timing figure depends on it.

## 2. The exact anchor is −0.895581, not −0.896086

For a source with k neighbours, one step gives C(1) = cos(0.9π)·cos^(2k)(0.1). I checked it by exact
matrices on the star graph: k=4 → −0.913704 (the known 2D value), k=5 → −0.904597, k=6 → **−0.895581**.
- The 3-GPU 5×5×15 run gives −0.895583: right to 2e-6. There is no "step-1 ct_bp artifact" in it;
  the log −1.399e-2 on gpu0 is needed for the total.
- The 1-GPU golden runs (and k=2 on 5×5×6) give −0.896086: 0.06% off. **Open: why?** The golden logs are
  not in my clone. Worth checking: the position of the source, and the ct_bp convergence at step 1.

CLAUDE.md, AGENTS.md and README.md are corrected. The older notes and `logs/golden_1gpu/README.md` still carry
the old value.

## 3. Other corrections in `cubic3d.tex`

| was | is | evidence |
|---|---|---|
| periodic x, y | open in all directions | 300 bonds in 5×5×5, 950 in 5×5×15 |
| C(t) = 1 − 2n(0,t) | C(t) = 2^-N Tr[O(t) O] | step 1: C = −0.896, 1−2n = −0.995 |
| site tensors O(χ⁴) | O(χ⁶) | 4χ⁶ entries, 9 six-neighbour sites per layer: 18.8 + 3.1 GB = the measured 22 GB |
| plane z=4: concentrated at t=2, nearly uniform from t=8 | ≤3e-3 at t=2, still peaked at t=14 (0.13 centre, 0.005 corner) | PAULI_NLOC |
| no adequacy window | horizons below; S and C(t) not converged | recomputed with your script |
| C(t) BP 7% / 11% of total | 4% / 7% | TIME lines |

**Site-order bug, fixed.** `plot_chi_adequacy_3d_ks.py` reshaped the maps as (NX,NY,NZ), but the site id is
z·NX·NY + y·NX + x (x fastest), so the 3D CDF ran over a scrambled lattice. The source, 187, is (2,2,7) in
both orders, which hides it. It is now (NZ,NY,NX) and the figure is redrawn. d_KSL and Hellinger do not
depend on the order. The old text had 10→12 from t=6, 12→14 from t=8, 14→17 never; now it is 8, 9 and 9
(n_e = N). `NOTES_20261231_dks_comparison.md` carries the old d_KS3D values.

Horizons from d_KS (3D CDF), as a range n_e = N·S to n_e = N:

| pair | N=10⁴ | N=10⁶ |
|---|---|---|
| 10→12 | 3–8 | 2 |
| 12→14 | 3–9 | 3 |
| 14→17 | 4–9 | 3 |

In 2D, 8→12 gives 3–4 and 12→20 gives 4–5, so 3D is comparable at equal χ. What 3D lacks is the room to
raise χ. The better evidence of non-convergence is S(15) = 12.0, 18.4, 25.4, 30.4 for χ = 10, 12, 14, 17.

`d_KSL` here sorts the site values; in the distances paper it accumulates weight by lattice level. The
paper now says so; a different name would be cleaner.

`scripts/cubic3d_complexity.py` (not changed) reaches the right 19.6 GB with two errors that cancel:
D_phys=2 (the tensors have 4) and periodic x, y (the lattice is open).

## 4. Corrections in `distances.tex`

- §3.2 said the χ BP accumulates error "while the χ×χ BP does not". Table 4 of the same paper shows the
  opposite (χ=6, step 20: ΔS/S −1.9% for χ, +17.5% for χ×χ). Both ignore loops. The full table buys gauge
  independence, not accuracy (`NOTES_20261223_cf_bp_gauge.md`).
- §5: the gap between the two BPs is not a loop correction, and the adequacy horizon is about truncation,
  not about the loop condition of Midha et al.

## 5. The priority claims (agreed with Paolo)

"First systematic operator dynamics in 3D", "no method extends to 3D" and "the only approach" were too
broad. Prior work, checked in the papers:
- **Begušić & Chan** (arXiv:2409.03097, our `Begusic2025RealTime`): *operator* evolution, sparse Pauli,
  simple cubic 11×11×11 = 1331 sites, transverse-field Ising, t ≤ 1, threshold sweep, 16 CPU cores.
- **Tindall et al.** (arXiv:2503.05693, now cited): *state* evolution, tensor network with BP simple update,
  dimerized cubic (36, 54 sites) and diamond (192 sites, scaling up to 900), χ = 2–16, loop corrections.

The paper now says: *"To our knowledge, this is the first multi-GPU tensor-network study of operator
dynamics on the simple cubic lattice, and the first to measure the adequacy of the bond dimension in three
dimensions against a shot budget."* This rests on eight web searches, not on a full literature review.
**Keep the words "on the simple cubic lattice"**: without them the claim is false, because
- **Barron et al.** (arXiv:2607.25998, IBM/Algorithmiq/Flatiron, now cited) split one BP simulation over 4–8 GPUs
  and evolve the operator to χ = 1600, on 56 heavy-hex qubits (at most 3 neighbours).
And the adequacy idea has a precedent, now credited in both papers:
- **Filippov et al.** (arXiv:2307.11740): χ is converged when a larger χ changes the estimated *mean* by less
  than its standard error. Ours adds whole maps, a significance level, a horizon in steps, and 3D. If you
know a counterexample, please say so. Please use this wording elsewhere too (README, talks). Two more
papers may be worth reading before arXiv: 2612.13693 (BP for tensor networks, a free-energy view) and 2604.24760
(generalized BP).

A comparison worth making: Begušić & Chan write that tensor networks "have yet to make an impact" on 3D
lattices. Running their model (TFIM, h = 1) on our cube would give a direct cross-check between methods.

## 6. State

Both PDFs and both arXiv zips are rebuilt; each zip compiles on its own. The adequacy figure
(site order) and the C(t) figure (anchor) are redrawn. The timing figure still says "MI100" in its title; I
cannot redraw it without the gram64 log. **The 3D text under AMD review
(RFP 9662) is the old one**: Paolo decides how to send the new version.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
