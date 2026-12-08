# The model the programs simulate, spelled out (7 Dec 2026)

Written because the review paper needs the formulation stated completely. Everything here
is read from the code and checked numerically; where a text says something different, both
are given.

## Two models in the repository

| | Ising program | Kick programs |
|---|---|---|
| Model | H = −J Σ XX − h Σ Z | the kicked circuit below |
| Step | R_z(hδt) · R_xx(2Jδt) · R_z(hδt) | bond gates in 4 colour classes, then a kick on every site |
| Program | `main_ising` (`include/main.cpp`, `include/physics.hpp`) | `main_pauli_sweep_*`, `main_split_*` (generated), tables `include/*_ideal_kick_eps010_data.hpp` |
| Paper | arXiv:2606.30985 | arXiv:2608.25254, arXiv:2611.17555 |

All runs of Nov–Dec 2026 (1/2/3-card timing, C(t), n(v,t), norm-BP jump, seismic) are the
kick programs. The Ising program was used for the earlier single-card study and for
`phase10.sh`.

## The kicked circuit

Rotations: R_x(θ) = exp(−iθX/2), R_y(θ) = exp(−iθY/2), R_zz(θ) = exp(−iθ Z⊗Z/2).

**Bond gate** (`scripts/build_ptm.py`; first qubit ⊗ second qubit; rightmost acts first):

    G1    = [R_x(π) R_y(π/2)] ⊗ [R_y(−π/2) R_x(−π)]
    G2(α) = [R_x(−π/2) R_y(π/2)] ⊗ [R_x(−π/2) R_y(π/2)] · R_zz(α)
    G3(α) = [R_x(−π/2) ⊗ R_x(−π/2)] · R_zz(α)
    G4(δ) = R_zz(δ)
    U_b   = G4(δ) · G3(α) · G2(α) · G1,      α = −J ε,   δ = −J

In closed form (checked to 3e-16):

    U_b = − exp[−i(α/2)(XX+YY)] · exp[−i(δ/2) ZZ]
        = − exp[+i(Jε/2)(XX+YY)] · exp[+i(J/2) ZZ]

With J = 1, ε = 0.1: an XX+YY rotation of angle 0.1 and a ZZ rotation of angle 1.
**ε multiplies the XX and YY angles only.** δ carries no ε (`delta_map = −coupling`,
`alpha_map = −coupling·ε`, unchanged since the first commit of the model, 031b214,
2026-07-16; `archive/VALIDATION_NOTES.md` calls it "hardware-native gate decomposition
(not exp(−iθ(XX+YY+ZZ)))").

**Kick:** K = ⊗_v R_x(2φ), φ = 1.41371669, so 2φ = 0.9π.

**One step:** S = K · Π(colour 3) · Π(colour 2) · Π(colour 1) · Π(colour 0), colour 0 first.
Colours on the square lattice: 0 = horizontal bonds (r,c)–(r,c+1) with c even, 1 = c odd,
2 = vertical bonds (r,c)–(r+1,c) with r even, 3 = r odd (r is the row of the whole lattice).

**Evolution:** O(t+1) = S O(t) S†, O(0) = Z at the source (Z at every source for a scan;
identity elsewhere). The tables are stored transposed, which is the same as inverting every
gate; with these gates that is the complex-conjugate circuit, and C(t) and n(v,t) are the
same for both (checked exactly on 2×2). So the sign convention does not matter for anything
we report.

**As a Hamiltonian:** U_b is a step of length ε of h_b = −(J/2)[XX + YY + (1/ε) ZZ]: an XXZ
bond with anisotropy 1/ε = 10. As ε → 0 the XX+YY part goes to the identity and the ZZ
rotation stays at J. It is not a Trotter step of the isotropic H = J Σ(XX+YY+ZZ) that the
texts write (arXiv:2608.25254 §2, the tomography paper, NOTES_20261118). Whether δ = J or
δ = Jε was intended in the Julia reference is not known: the validation notes record the
comparison of the α angles, and I found no record for δ.

## Checks (scripts inline in the session of 7 Dec; easy to redo)

| check | result |
|---|---|
| table entry 0 of `rect_12x32_ideal_kick_eps010_data.hpp` vs `build_bond_ptm(α=−ε, δ=−1)` | equal to 5e-9 (transposed) |
| the same table vs PTM of exp[∓i(ε/2)(XX+YY)]·exp[∓i(1/2)ZZ] | equal to 1e-6 |
| large entries of every square table, 7×7 (Aug) … 32×32 (Dec) | 0.5376, 0.8373 = cos(1)cos(0.1), sin(1)cos(0.1): identical in all |
| heavy-hex tables for ε = 0.05 … 0.20 | small entries scale with ε; the large pair (0.47, 0.88) does not |
| exact C(1), 5-site star, all 24 orders of the 4 bonds | −0.913704; simulator −0.913704 |
| exact C(2), 13-site diamond, colour order above | +0.827008; simulator +0.826859 (cutoff 1e-3, BP) |
| C(2) if the ZZ angle were ε (isotropic gate) | +0.689532: excluded |

C(1) cannot tell the two gates apart (Z at the source commutes with ZZ); C(2) does.

## Observables

- C(t) = 2^{−N} Tr[O(t) Z_c].
- n(v,t): with O(t) = Σ_P c_P P, the weight of the Pauli strings that are not the identity
  at v, Σ_{P: P_v ≠ I} c_P². Printed as `PAULI_NLOC` (per site) and `PAULI_NL` (share,
  normalised per strip).
- Bound: n(centre, t) ≥ C(t)².

## The perturbed bond of the seismic runs

`--perturb-bond=B,J'` replaces the gate of bond B by (`perturbed_ptm` in
`include/strips.hpp`, the same formula in `examples/main_pauli_sweep_2gpu_rect32x32.cpp`,
written 2026-11-19):

    U'_b = exp[∓ i (J'ε/2)(XX+YY)]          (no ZZ factor)

So the perturbed bond differs from the nominal one by the missing ZZ rotation (angle 1), and
by the XX+YY angle (0.08 against 0.1 at J' = 0.8). Largest difference of the two PTMs at
J' = 1: 0.84. "One bond weakened to J = 0.8" does not describe it. Before 19 Nov the
perturbed bond was a rescaling of the nominal table; how the 7×7 runs of the tomography
paper perturbed their bonds was not checked.

## What the seismic signal is made of (7 Dec, bond 200 on 32×32, 3 strips, χ=30)

New option `--perturb-ptm=FILE` (strip programs): the gate of the perturbed bond is read
from a file written by `scripts/make_perturb_ptm.py XY_ANGLE ZZ_ANGLE out.txt`
(nominal = 0.1 1.0). Six gates on bond 200 = (6,14)–(6,15), nearest source (6,12); base
scans of `speed/k3_mixed`; logs `logs/repro_fixed/seismic_32x32_split/gates/`.
L = −ln(n_pert/n_base) at the far end of the bond, site (6,15), steps 2 / 3.

| gate on the bond | XX+YY angle | ZZ angle | score (share) | rank of bond 200 | L at (6,15) |
|---|---|---|---|---|---|
| nominal (check) | 0.10 | 1.0 | 0 | none | 0 / 0 |
| as in the code (`--perturb-bond=200,0.8`) | 0.08 | 0 | 5.767 | 1 | 1.07 / 0.81 |
| ZZ removed only | 0.10 | 0 | 5.232 | 1 | 0.96 / 0.75 |
| both scaled by 0.8 (a 20% weaker coupling) | 0.08 | 0.8 | 1.114 | 1 (runner-up 0.606) | 0.23 / 0.10 |
| ZZ scaled only | 0.10 | 0.8 | 0.866 | 1 (runner-up 0.507) | 0.18 / 0.08 |
| XX+YY scaled only | 0.08 | 1.0 | below 0.14 | not in the first three | 0.04 / 0.02 |

- Checks: the nominal gate from a file gives no signal (max |Δn| 1e-7); the file
  0.08 / 0 reproduces `--perturb-bond=200,0.8` (same score, max |Δn| 1e-7).
- About 90% of the signal of the runs so far is the missing ZZ rotation (5.23 of 5.77).
  At the far end of the bond the weight drops to 34% (step 2) and 44% (step 3) of nominal.
- A real 20% weaker coupling gives a signal five times smaller (weight at 79% and 90%);
  bond 200 is still at rank 1 with the same margin over its neighbour (1.8×).
- A 20% change of the XX+YY angle alone is not seen: the score is below a floor of 0.14
  (bond 171 scores 0.1404 in every variant, a difference between base and perturbed runs
  that does not depend on the gate).
- The signal is on the far side only: the near end (6,14) and the site before it do not
  change (|L| < 0.006).
- Survey of the 64 bonds with the "both scaled by 0.8" gate: `survey_k3_chi30_scaled/`.

### Can the kind of error be traced? Is ZZ stronger than XX+YY? (same six runs)

L on the unnormalised n(v,t), both scans, steps 1–3; 15 entries (site, step) have
|L| > 2e-3 in some variant. The nominal gate from a file gives |Δn| ≤ 1e-7, so these small
values are differences of the simulation, not noise.

| entry | ZZ removed | both × 0.8 | ZZ × 0.8 | XX+YY × 0.8 |
|---|---|---|---|---|
| far end (6,15), step 2 | +0.955 | +0.233 | +0.184 | +0.040 |
| far end (6,15), step 3 | +0.754 | +0.104 | +0.079 | +0.021 |
| beside the near end, (5,14) step 3 | −0.032 | −0.004 | −0.011 | +0.007 |
| beside the near end, (7,14) step 3 | −0.030 | −0.003 | −0.010 | +0.008 |
| beyond the far end, (6,16) step 3 | +0.003 | +0.006 | +0.001 | +0.005 |

- **Strength.** For the same relative change (20%), ZZ gives 4.6 times the signal of XX+YY
  (0.184 against 0.040). Per radian of change it is the other way round: XX+YY 2.0 per rad,
  ZZ 0.92 per rad. ZZ looks stronger only because its angle is ten times larger.
- **Additive.** "Both × 0.8" is the sum of the two single changes to 0.009 (of 0.233).
- **Same place, same sign.** Every error shows up as a deficit at the far end of the bond;
  the patterns have cosine similarity 0.90–1.00. From the main signal alone the kind of
  error cannot be told: a ZZ change and a larger XX+YY change give the same number.
- **What does differ** is second order: (a) the sites beside the near end gain weight for a
  ZZ error (L ≈ −0.01) and lose it for an XX+YY error (L ≈ +0.007); (b) the decay from
  step 2 to step 3 at the far end: ratio 1.3 with ZZ removed, 2.3 for ZZ × 0.8, 1.9 for
  XX+YY × 0.8; (c) the site beyond the far end responds to XX+YY (0.005) and hardly to ZZ
  (0.001). These are 1% effects: traceable in the simulation, hard with shot noise.
- One bond, one distance from the source: not checked elsewhere.

### The same test on a vertical bond (8 Dec): bond 1198 = (6,14)–(7,14)

Same source (6,12), near end two hops away, as bond 200. Logs `gates_v1198/`.

| gate on the bond | score | runner-up (bond 230 = (7,13)–(7,14)) | margin | L at the far end (7,14), steps 2 / 3 |
|---|---|---|---|---|
| ZZ removed, XX+YY × 0.8 | 5.422 | 4.898 | 1.11 | 0.755 / 0.578 |
| ZZ removed only | 4.093 | 3.700 | 1.11 | 0.647 / 0.531 |
| both × 0.8 | 1.451 | 1.293 | 1.12 | 0.183 / 0.063 |
| ZZ × 0.8 only | 0.525 | 0.512 | 1.03 | 0.122 / 0.038 |
| XX+YY × 0.8 only | 0.881 | 0.773 | 1.14 | 0.052 / 0.022 |

- Bond 1198 is at rank 1 with every gate, but the runner-up is within 3–14% (for bond
  200 the margin was 1.8×). The runner-up is the horizontal bond that enters the same far
  site (7,14) from (7,13). That site is off the row of the source, so two shortest paths
  reach it, through (6,14) and through (7,13): the scan sees the deficit at (7,14) and
  cannot say well which of the two bonds caused it. For bond 200 the far site (6,15) is on
  the row of the source and the path is unique.
- This is the likely reason for the near ties and for the lower rank-1 rate of the weak
  error: a small signal with a 1.1× margin. It is a matter of position relative to the
  sources (on a source row/column or not), not of orientation as such; the split of the
  64 survey bonds by this criterion is not done.
- The order ZZ against XX+YY is not general: here the XX+YY change scores higher
  (0.881) than the ZZ change (0.525), the opposite of bond 200, although L at the far end
  is still larger for ZZ. The side site (6,15) responds to XX+YY (L = +0.026) and not to ZZ.

### Survey of the 64 bonds with a real 20% weaker coupling (both angles × 0.8)

`survey_k3_chi30_scaled/` (same bonds, seed 20261206, 3 strips, χ=30, mixed precision,
detection on the share), next to the survey with the gate of the code (`survey_k3_chi30_mixed/`).

| error on the bond | rank 1 | rank 1 or 2 | rank 3–6 | no signal | median score of the hits |
|---|---|---|---|---|---|
| ZZ removed, XX+YY × 0.8 (as in the code) | 52 (81%) | 63 (98%) | 0 | 1 | 5.45 |
| both angles × 0.8 | 38 (59%) | 50 (78%) | 13 | 1 | 0.97 |

- Scores are five times smaller: median ratio 0.20 (0.05 to 0.36), as for bond 200.
- 37 bonds are at rank 1 in both surveys; 15 are lost with the weaker error, 1 is gained (310).
- Horizontal bonds: 23 of 29 at rank 1 (26 with the strong error). Vertical: 15 of 35
  (26 with the strong error). The weaker error is found less often on vertical bonds;
  not understood yet (the period-6 centres are placed the same way in both directions,
  but the colour order is not: horizontal bonds fire before vertical ones in a step).
- On the unnormalised n(v,t): 32 at rank 1, 53 in the first two.
- Bond 1311 (edge) has no signal in either survey.

## The order of the colour classes is part of the model (8 Dec)

Paolo's intuition: within a step the horizontal bonds of a site fire before the vertical
ones, so the two directions cannot be equivalent. Test: `CPPSIM_COLOR_ORDER` (new, one-card
step in `include/trotter.hpp`, default 0123 unchanged: old binary and new agree to 3e-7 in
n and exactly in C), 11×11, source (5,5), χ=20, 6 steps; logs `logs/repro_fixed/colors/`.

Pauli weight on the four neighbours of the source after step 1:

| order | right | left | down | up | horizontal / vertical |
|---|---|---|---|---|---|
| 0123 (default) | 0.0332 | 0.0194 | 0.0595 | 0.0466 | 0.50 |
| 1032 | 0.0194 | 0.0332 | 0.0466 | 0.0595 | 0.50 |
| 2301 (vertical first) | 0.0595 | 0.0466 | 0.0332 | 0.0194 | 2.02 |
| 3210 | 0.0466 | 0.0595 | 0.0194 | 0.0332 | 2.02 |
| 0213 (interleaved) | 0.0466 | 0.0194 | 0.0595 | 0.0332 | 0.71 |

- The weight a neighbour receives in the first step depends only on when its bond fires:
  0.0194, 0.0332, 0.0466, 0.0595 for the first, second, third and fourth bond of the
  source, whatever the direction. Later is more, by a factor 3 between first and last.
  (For this source the left bond is class 0, right class 1, up class 2, down class 3.)
- With the vertical bonds first the anisotropy is reversed exactly (0.50 → 2.02).
- It fades with time: the ratio is 0.81 / 1.24 at step 2, 0.98 / 1.02 at step 3, 0.99 /
  1.01 at step 6 at one hop; at two hops 0.88–0.93 against 1.07–1.13 up to step 6.
- C(t) is the same to 6 digits for 0123, 1032, 2301, 3210 (they are related by symmetries
  of the lattice) and differs in the 4th digit for the interleaved order (+0.433947
  against +0.433585 at step 6).
- Why (reasoning, consistent with the above, not isolated by a test): gates on two bonds
  that share a site commute if both are ZZ, fail to commute at order ε² if both are
  XX+YY, and at order ε if one is ZZ (angle 1) and the other XX+YY (angle ε). The source
  starts as Z, which the ZZ rotation leaves alone; the small XX+YY rotations of the early
  bonds create X and Y components on the source, and the ZZ rotations of the later bonds
  carry those to their neighbours (weight sin²1 ≈ 0.7 of the component). If the ZZ angle
  were Jε the order would matter only at second order (Paolo's point). The kick is a
  one-qubit gate after all classes and plays no part in this.
- The strip programs need the cut bonds (class 3) last, so a vertical-first order cannot
  be run on several cards as the code stands.

Which part of the gate makes the order matter (exact, source + its four neighbours, one
step with the kick; weight on the neighbour whose bond fires 1st / 2nd / 3rd / 4th):

| gate on every bond | 1st | 2nd | 3rd | 4th | last / first |
|---|---|---|---|---|---|
| nominal: XX+YY 0.1, ZZ 1.0 | 0.01983 | 0.03347 | 0.04670 | 0.05953 | 3.00 |
| ZZ angle = ε (isotropic) | 0.01983 | 0.01983 | 0.01983 | 0.01983 | 1.00 |
| no ZZ | 0.01983 | 0.01964 | 0.01945 | 0.01926 | 0.97 |
| no XX+YY | 0 | 0 | 0 | 0 | |
| simulator, 11×11, χ=20 (nominal) | 0.01942 | 0.03319 | 0.04656 | 0.05953 | 3.07 |

- The first bond always carries the same (0.0198): that is the XX+YY transfer alone.
- The growth with the firing position is entirely the large ZZ rotation acting on what the
  earlier bonds prepared. With the ZZ angle at ε the order does not matter (to 5 digits in
  the first step).
- Without ZZ the later bonds carry slightly less, 1% per position: Paolo's "the site is
  depleted" picture, which is the right one for the XX+YY part alone.
- Without XX+YY nothing leaves the source in the first step (Z commutes with ZZ).


## Does another colour order help to find the vertical bonds? No (8 Dec)

Paolo's question. A vertical-first order is the default order on the transposed lattice,
and the grid of sources is symmetric, so the answer comes from mirror-image bonds with the
code as it is (`gates_b440/`, `gates_b1446/`; five gates each, source (12,6)).
Score of the true bond and its ratio to the runner-up:

| bond | position | class fires | ZZ removed, XX+YY×0.8 | both × 0.8 | ZZ × 0.8 | XX+YY × 0.8 |
|---|---|---|---|---|---|---|
| 200 (6,14)–(6,15) | along the source's row | early (H) | 5.77, 1.66× | 1.11, 1.84× | 0.87, 1.71× | not found |
| 1446 (14,6)–(15,6) | along the source's column | late (V) | 4.92, 1.65× | 0.96, 1.82× | 0.77, 1.74× | 0.16, 2.6× |
| 1198 (6,14)–(7,14) | across, off the row | late (V) | 5.42, 1.11× | 1.45, 1.12× | 0.53, 1.03× | 0.88, 1.14× |
| 440 (14,6)–(14,7) | across, off the column | early (H) | 1.36, 1.24× | 0.36, 1.28× | 0.25, 1.08× | not found |

- **Position decides the margin.** A bond along the axis of its source is found with a
  margin of 1.7–1.8× in either class; a bond that leaves the axis has a margin of
  1.0–1.3× in either class. The runner-up of an "across" bond is always the other bond
  into the same far site (230 for 1198, 1415 for 440): two shortest paths.
- **The order decides the size of the signal for the across bonds.** The one whose class
  fires late (1198) scores four times the one whose class fires early (440), and the
  XX+YY change is found on the late one only. Along the axis the order hardly matters
  (0.86×).
- So a vertical-first order would not help the vertical bonds: an across vertical bond
  would become what 440 is now (a quarter of the score, same thin margin). Two scans with
  the two orders would raise the scores of the across bonds of both directions, but would
  not widen the margin.
- Bond 440 is the mirror image of 1198 and 1446 of 200; the bonds 440 and 1446 share the
  site (14,6), which is why each appears in the other's list.
- The 64 survey bonds split by position (done 8 Dec, no new runs; nearest source of
  either scan, "along" = the far end of the bond is on the row or column of that source).
  Rank 1 out of n:

  | group | n | ZZ removed | both × 0.8 |
  |---|---|---|---|
  | near end at distance 0 (bond touches a source) | 6 | 6 | 2 |
  | near end at distance 1 | 20 | 20 | 9 |
  | near end at distance 2 | 37 | 26 | 27 |
  | horizontal, across | 21 | 20 | 19 |
  | horizontal, along | 8 | 6 | 4 |
  | vertical, across | 26 | 19 | 12 |
  | vertical, along | 9 | 7 | 3 |

  Distance from the source is the clearest factor, and it acts in opposite ways: the
  strong error is always found within one hop (26 of 26) and 70% of the time at two hops;
  the weak error is found 73% of the time at two hops (and always in the first two) but
  only 11 of 26 times within one hop. The along / across split of the four test bonds
  does not carry over to the survey as a rule (across is not worse overall), and the
  difference between horizontal and vertical sits in the across bonds (39 of 42 against
  31 of 52 over the two surveys). So Paolo's reading holds (the position of the source
  relative to the bond decides, through the shape of n(v,t) as it arrives), but a simple
  geometric rule for it is not established.

## Open, for Paolo

1. Name of the model in the review paper: the gate as composed (kicked XXZ circuit, Δ = 1/ε)
   or the written Hamiltonian.
2. Seismic: keep the modified gate and describe it as such, or add a perturbation that
   scales the nominal gate (XX+YY angle J'ε, ZZ angle J') and rerun (trial 1 min, survey 33 min).
3. Whether δ should be Jε (isotropic): changes every result; not for this paper.
4. Review paper on the Ising model instead: needs an Ising option in the strip generator.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
