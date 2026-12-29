# 3-GPU cubic z-slab split: design (2026-12-28)

The "multigpu for 3D" engine. We already have (a) the 1-GPU golden set
(`logs/golden_1gpu/`, 5x5x6 chi=18 / 5x5x9 chi=17, C(t) + no-restart n(v,t)) and (b) the
fully built and validated 2D row-strip split (`include/strips.hpp`, `scripts/gen_rect_split.py`,
cross-cut BP exchange on 3 cards). This note is the spec for lifting that split from a row cut
to a z-plane cut. Paolo green-lit the design basis (ghost plane -> internal gates) on 28 Dec.

## The method transfers because z is the slowest index

Site `s = z*NX*NY + y*NX + x`. A **z-slab is a contiguous block of sites**, exactly as a 2D
row-strip is. So the whole `strips.hpp` skeleton maps one-to-one:

| 2D strip (`strips.hpp`)                     | 3D z-slab (`zslabs.hpp`, new)                  |
|---------------------------------------------|------------------------------------------------|
| cut = one lattice **row** `c` (odd), NX bonds | cut = one **z-plane** `zc` (odd), NX*NY bonds   |
| shared row stored on both strips            | shared z-plane stored on both slabs            |
| cut colour = 3 (Y-odd)                      | cut colour = **5 (Z-odd)**                      |
| colours 0,1,2 fire internally on every strip| colours **0,1,2,3,4** fire internally on every slab |
| per-column copy/permute of the cut-bond mode| per-(x,y) copy/permute, **NX*NY** plane sites  |
| in-plane sync: NX-1 row H-bonds             | in-plane sync: **plane X-bonds + Y-bonds**     |
| `exchange_norm` / `exchange_ct` over NX bonds| **same code**, over NX*NY bonds                |
| share weight `w = ny/NY`                    | share weight `w = H_slab/NZ`                   |

## The cut is still single edges (Paolo, 28 Dec)

Do not think of the cut as a "plane object". Each **cut bond is one Z-edge** `zc->zc+1` between
one site above and one site below -- identical in kind to a 2D vertical cut edge. The cut plane is
just **NX*NY independent single-edge cuts** at the same `zc`. Every per-edge mechanism is therefore
pure reuse: one stub + one ghost + one chi x chi Lambda per severed edge, and `exchange_norm` /
`exchange_ct` loop over those edges exactly as in 2D. No plane tensor, no multi-bond cut object.

What grows from a **line** to a **sheet** is NOT the cut -- it is the **shared plane's own internal
mesh**. The plane `zc` is stored on both slabs; its in-plane X-bonds and Y-bonds (which are not
cut, they live entirely inside `zc`) must be kept consistent between the two copies. In 2D that was
a single row of NX-1 horizontal bonds; in 3D it is the X+Y mesh of the plane. That is shared-plane
bookkeeping, handled in `forward_copy`/`reverse_copy`, and it is the one real code change -- the cut
itself is unchanged.

## Ghost plane => gates completely internal (the basis Paolo confirmed)

Each slab carries a **ghost plane** (NX*NY ghost sites) + stub bonds. A stub carries the
neighbour slab's **Lambda** (the chi x chi bond message, `inject_*` / `refresh_ghosts`), so a
boundary site sees its cut bond as a normal bond to a ghost whose tensor already encodes the
other side. Then every gate kernel runs on one grid, one card:

- colours 0,1,2,3,4 on every slab: **completely internal**, exact (frozen-BP-via-stubs = 1-GPU).
- the **cut-plane Z-bond** (colour 5) genuinely needs both real endpoint tensors (a stub only
  carries the scalar Lambda, not the neighbour's full site tensor), so the shared z-plane is
  staged onto one card:

```
inject Lambda into the above slab's stubs
colours 0,1,2,3,4 on every slab        (internal, via ghost/stub)   plane zc lives "above"
forward_copy: plane zc  above -> below   (NX*NY site tensors + Lambda(boff0))
colour 5 (the cut Z-bonds) on "below"    (both endpoints real, on one card)
reverse_copy: plane zc  below -> above   (NX*NY site tensors + Lambda(cut))
site kick, ghost refresh
n(v,t): per-slab norm BP, exchange at every cut, to convergence   (exchange_norm, reused)
C(t):   per-slab centre-aware BP, same loop                       (exchange_ct, reused)
```

Ownership for C(t)/n(v,t): the cut plane belongs to the slab **above**.

## Per-slab grid = the existing cubic header

A slab of depth `H` is an `NX x NY x H` cube, i.e. `gen_cubic_header.py NX NY H`. No per-slab
grid code (the 2D generator had to emit a rect header per strip height; here it is already done).
Cut planes must be at **odd** `zc`, so the cut Z-bond `zc->zc+1` is colour 5 and all cuts fire at
the same moment of the step (same reason the 2D cut rows are odd). Consecutive slabs share one
z-plane: above = z in [za0..zc] (depth `zc-za0+1`), below = z in [zc..zb1] (its local z=0 is zc).

## Exact cut offsets in the cubic bond ordering

Bonds are emitted X then Y then Z, each ordered (z,y,x) with x innermost
(`cubic_*.hpp::_add_bond`). For a cube of depth H:
`NXb(H)=(NX-1)*NY*H`, `NYb(H)=NX*(NY-1)*H`, Z-bonds start at `NXb(H)+NYb(H)`, layer z at
`+ z*NX*NY`.

For a cut at plane `zc`, above slab depth `Ha`, below slab depth `Hb` (local z=0 = zc):

- `up_site0  = (Ha-1)*NX*NY`                         first site of above's last z-plane
- `up_boff0  = NXb(Ha)+NYb(Ha) + (Ha-2)*NX*NY`       above's last Z-bond layer (zc-1 -> zc), +(y*NX+x)
- `lo_boff1  = NXb(Hb)+NYb(Hb)`                       below's first Z-bond layer (zc -> zc+1 = the cut), +(y*NX+x)
- plane in-plane bonds to sync above<->below (new vs 2D; cover BOTH axes):
  - X-bonds: above z=Ha-1 at `(Ha-1)*NY*(NX-1) + y*(NX-1) + x`; below z=0 at `y*(NX-1) + x`
  - Y-bonds: above z=Ha-1 at `NXb(Ha) + (Ha-1)*NX*(NY-1) + y*NX + x`; below z=0 at `NXb(Hb) + y*NX + x`

Worked instance 5x5x6, cut `zc=3` (k=2: above z0..3 Ha=4, below z3..5 Hb=3), NX=NY=5, NX*NY=25:
- global cut Z-bonds: `240 + 3*25 + (y*5+x)` = ids **315..339**.
- `up_site0=75`; `up_boff0 base = 160+2*25 = 210` (ids 210..234); `lo_boff1 base = 120+0 = 120`
  (ids 120..144).
- plane X-sync: above ids 60..79 <-> below ids 0..19; plane Y-sync: above ids 140..159 <->
  below ids 60..79.

## Reused from strips.hpp (verbatim or near)

- `add_stubs(g, site0, n, ...)`: already adds stubs to a **contiguous** range of `n` sites and
  hangs a ghost on each. Call with `site0 = up_site0`, `n = NX*NY`. Geometry-agnostic. OK as is.
- `alloc_lambda`, `inject_up/lo`, `refresh_ghosts*`, `zero_ghosts`, `freeze_stubs`: operate per
  stub column; replace "NX columns" by "NX*NY plane sites". No structural change.
- `exchange_norm` (chi x chi message swap) and `exchange_ct` (chi-vector swap): take the cut bond
  list; **identical** once `up_boff0`/`lo_boff1`/`up_stub0`/`lo_stub0` are the plane ids.
- `forward_copy`/`reverse_copy`: the permute of (cut-bond mode <-> stub mode) is found by bond id
  and is generic (site degree up to 6). Loop bound becomes NX*NY; the in-plane chi-sync loop must
  now walk BOTH the plane X-bonds and the plane Y-bonds (the one real code change).

## Genuinely new in zslabs.hpp

1. Shared-plane mesh sync: the in-plane chi-sync in forward/reverse copy now walks the plane's
   X-bonds AND Y-bonds (2D had one row of H-bonds). This is shared-plane bookkeeping, NOT the cut;
   the cut edges (single Z-bonds) are handled by the reused per-edge machinery unchanged.
2. 6-colour schedule: colours 0,1,2,3,4 internal, forward_copy, colour 5 on below, reverse_copy.
3. 3D ownership / share: `w = H_slab/NZ`; cut plane counted on the slab above; PLOGCT masks the
   first NX*NY sites of a slab that has an `above` cut.
4. (later) 3D lightcone allocation (`--v_hop`): Manhattan radius in (x,y,z). Off by default, as 2D.

## Validation ladder (mirror of the k-strip ladder)

- rung 0: k=1 (one slab, no cut) byte-identical to `main_pauli_sweep` on the full cube.
- rung 1: **k=2, 5x5x6, cut z=3**, diagonal chi-BP (NV_KEEP), vs the 1-GPU golden: C(t) tight,
  n(v,t) CDF-distance small (BP reconverges across the cut -> not bit-match; use
  `cubic_nvt_compare.py --rail` and the golden compare).
- rung 2: k=3, 5x5x6, cuts z=1,3 (or z=3 + a second odd plane), 3 cards.
- rung 3: 5x5x9 (the z-bounce cube), k=2 cut z=5 and k=3.
- rung 4: chi x chi scheme (NV_FULL) across the cut; full-matrix cross-cut update is the new
  heavy piece (the chi-BP cross-cut machinery is reuse, see
  NOTES_20261228_cubic_nvt_bp_restart.md correction).

No-restart (keep messages) is REQUIRED for the agreement test: a slab split shifts the per-slab
chi schedule, so restarts would fire at different steps than on 1 GPU and create spurious
disagreement.

## Defaults / open (confirm with Paolo as we go)

- New `include/zslabs.hpp` + `scripts/gen_cubic_split.py`; 2D path untouched ("keep old until
  validated", as the k-strip note).
- Program naming to mirror the 2D split: `examples/main_zslab_cubic{NX}x{NY}x{NZ}_k{K}_c{cuts}.cpp`.
- Defaults unchanged: gesvd / Householder / one lane; `--svd=gram64 --qr=cholesky64` for the fast
  path, `--cards=`, `--center=` (auto = first degree-6 site = (1,1,1)).
- Start with the diagonal chi-BP; chi x chi after rung 3.

---

*Paolo D'Alberto (AMD) - notes with Claude (Anthropic)*
