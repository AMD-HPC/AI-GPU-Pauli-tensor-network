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

## Open, for Paolo

1. Name of the model in the review paper: the gate as composed (kicked XXZ circuit, Δ = 1/ε)
   or the written Hamiltonian.
2. Seismic: keep the modified gate and describe it as such, or add a perturbation that
   scales the nominal gate (XX+YY angle J'ε, ZZ angle J') and rerun (trial 1 min, survey 33 min).
3. Whether δ should be Jε (isotropic): changes every result; not for this paper.
4. Review paper on the Ising model instead: needs an Ising option in the strip generator.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
