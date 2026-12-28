# 3D cubic — new lattice sizes, generator, and measured feasibility (28 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

Follow-on to the degree-6 permute fix (`NOTES_20261227_cubic3d_fmean_zero_fix.md`).
Now that 3D produces physical numbers, we can *measure* feasible sizes instead of
estimating, and add lattices on demand.

## Reusable grid-header generator (generated, not hand-written)

`scripts/gen_cubic_header.py NX NY NZ [out.hpp]` emits `include/cubic_{NX}x{NY}x{NZ}.hpp`
for any cubic size — same 6-colour (X/Y/Z even/odd) structure, parameterised only by
(NX,NY,NZ). Validated to reproduce the committed `cubic_5x5x7.hpp` structurally. Adding
a size is now four steps, no hand-copying:

```
python3 -I scripts/gen_cubic_graph.py  NX NY NZ scripts/data/cubic_{tag}.json
python3 -I scripts/gen_cubic_header.py NX NY NZ include/cubic_{tag}.hpp
EPSILON=0.1 python3 -I scripts/build_ptm.py scripts/data/cubic_{tag}.json \
    scripts/data/cubic_{tag}.json IDEAL_KICK \
    --out=include/cubic_{tag}_ideal_kick_eps010_data.hpp --prefix=CUBIC_{tag} --epsilon=0.1
# then one GRAPH_cubic_{tag} block in examples/main_pauli_sweep.cpp + a Makefile target
```

Added this way: **5×5×6** (150 sites, 365 bonds) and **5×5×9** (225 sites, 560 bonds).
Both z-heights are divisible by 3, so they slab cleanly across three GPUs when the
cubic split is built.

## Physics consistency: C(t) is z-independent at early times

χ=8, 2 steps, `--state=NL`, all three heights:

| lattice | interior deg-6 sites | C(1) | C(2) | FMEAN step1→2 |
|---------|----------------------|------|------|---------------|
| 5×5×6   | 36 | −0.896086 | +0.805089 | 0.964 → 0.874 |
| 5×5×7   | 45 | −0.896086 | +0.805089 | 0.970 → 0.892 |
| 5×5×9   | 63 | −0.896086 | +0.805089 | 0.976 → 0.916 |

**C(1), C(2) are identical across all three z-heights** — the centre's lightcone has
not reached the z-boundary at t≤2, so it sees the bulk environment and C(t) is
boundary-independent until the cone hits the edge. Correct behaviour, and a strong
cross-size check that the degree-6 gate fix holds. The z-extent only shifts FMEAN (a
lattice-wide average: more far-away near-identity sites pull the mean up).

NB: C(1)=−0.896086 is the **3D** value (6 neighbours); the 2D value is −0.913704
(4 neighbours → less decorrelation per step). Confirming −0.896086 against a
small-cluster exact diagonalisation is the open physics-validation item, separate
from gate correctness.

## Measured single-GPU feasibility (MI100, 32 GB, 5×5×7)

The χ⁶ psi tensors are the wall (not the χ⁵ workspace):

| config | χ=8 | χ=16 | χ=24 |
|--------|-----|------|------|
| 4 states (NL/N1/N2/N3) | ok | OOM | — |
| 1 state (`--state=NL`)  | ok | ok (ws 1.08 GB) | OOM (ws alone 12 GB) |

So on one card: **χ≤8 for 4 states, χ≤16 for 1 state** on 5×5×7. 5×5×6 (36 interior
sites) has a little more headroom; 5×5×9 (63) a little less. C(t) is χ-converged by
χ=8 at step 1 (no truncation there); step-2 C shifts only ~0.5% from χ=8 to χ=16.

## Three GPUs: buys size, not χ (and the cubic split is not built yet)

The multi-GPU split is proven but **rectangular-only** (`gen_rect_split.py`,
`gen_rect_3gpu_split.py`, `main_split_rect*`; `strips.hpp` has no z-axis). A 3D cubic
z-slab split is the clean next build: each GPU owns a range of z-layers, BP exchange
across the 2D cut-planes (vs the 1D cut-rows we already do). `strips.hpp` already uses
the correct `perm[MAX_DEGREE+1]` bound, so it is consistent with the degree-6 fix.

From χ⁶ scaling, three GPUs = ⅓ the sites each →
- **spent on χ:** only `3^(1/6) ≈ 1.2×` (16 → ~19). The χ⁶ wall barely moves.
- **spent on size:** **3× the volume** at fixed χ — e.g. 5×5×7 → 5×5×21, or 4 states on
  a much taller cube. This is the real lever: taller cubes, more lightcone captured.

## Status

New files (headers, PTM data, graphs, generator) + GRAPH blocks + Makefile targets for
5×5×6 and 5×5×9. Nothing here changes existing behaviour. Open: small-cluster exact ref
for 3D C(1); the cubic z-slab 3-GPU split; single-state χ ceiling for 5×5×6.
