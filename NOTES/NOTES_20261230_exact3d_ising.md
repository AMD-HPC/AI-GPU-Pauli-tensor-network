# Exact solution to the 3D Ising model — Li, Li, Qi, Sun (2026-12-30)

arXiv:2612.31314 — "An exact solution to the three-dimensional Ising model: the arithmetic construction"
Authors: Jinzheng Li, Yuqi Li, Yidi Qi, Hao-Yu Sun
95 pages, 7 appendices, Lean 4 formal verification

## What they solve

The classical (equilibrium, not quantum) ferromagnetic 3D Ising model on the simple cubic
lattice with uniform magnetic field. They give an exact formula for the **dimensionless
pressure** ψ₃ᴰ(y,h) valid at all positive temperatures and arbitrary real h, including the
critical point.

This is NOT about real-time dynamics. It is a thermodynamic result.

## Method: arithmetic construction

Three steps:
1. **Differential Galois framework**: A Kummer trace over 7 phases per vertex eliminates
   auxiliary spin variables, giving the partition function QG(t,y) as a normalized trace over
   a differential extension LG/EG.
2. **Cyclotomic norm extraction**: Newton sums extracted via cyclic norms over roots of unity.
   The coefficient of t^m in log Q is obtained via a product over primitive m-th roots.
3. **Moment transform**: Finite formula relating Newton sums to polynomial coefficients aₙ,ₖ,
   each recovered independently (without computing predecessors) via a sum over roots of unity.

The resulting series is a polynomial expansion in y = tanh(J/kT) with integer coefficients.

## Formal verification

Main theorems of sections 3–8 formally verified in Lean 4:
- Trace formula
- Main series convergence with error bound
- Uniqueness of polynomial representation
- Critical temperature limit
- Differential transcendence

**Not included**: the numerical estimates in Appendix D.
Lean code deposited at GitHub.

## Numerical outputs

- Critical temperature: given as a continued fraction (equation 210) from moment growth.
  Consistent with Monte Carlo consensus ~4.511 J/k for the simple cubic lattice.
- Exact expressions for spontaneous magnetization and critical exponent α.
  Numerical values not extracted in this read (Appendix D, unformalized).

## Open problems they state

- Non-D-finiteness of the zero-field pressure remains open.
- No logarithmic-integral form (the pressure satisfies no algebraic differential equation
  over ℂ(h), ruling out an Onsager-type closed form).

## Relevance to our work

**Different question entirely.** We compute real-time quantum dynamics n(v,t), C(t)
of the 3D XXZ model (kicked, out of equilibrium). They solve thermodynamic equilibrium
of the 3D classical Ising model.

The connection:
- The 3D classical Ising transfer matrix is the Trotter evolution of the 2D quantum
  transverse-field Ising model — a different model from the XXZ we simulate.
- If this result holds, it closes an 80-year open problem in equilibrium stat mech.
- For our 3D cubic paper: mention as context ("the equilibrium thermodynamics of the
  3D Ising model was recently solved exactly"), but not a competitor.
- Their T_c (the classical critical temperature) is a data point for anyone benchmarking
  equilibrium 3D Ising. We benchmark against dynamical C(1) = −0.896086 (a different model).

## Credibility note

The claim is extraordinary. Lean 4 verification of the mathematical theorems is a strong
signal of internal consistency, but: (a) the numerical appendix is unverified, (b) the
physical interpretation (that this gives the actual thermodynamic limit) will need expert
review. This paper deserves careful reading before citation.

## To cite

```bibtex
@misc{li2026exactsolutionthreedimensional,
  title         = {An exact solution to the three-dimensional {Ising} model:
                   the arithmetic construction},
  author        = {Li, Jinzheng and Li, Yuqi and Qi, Yidi and Sun, Hao-Yu},
  year          = {2026},
  eprint        = {2612.31314},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.stat-mech},
  url           = {https://arxiv.org/abs/2612.31314}
}
```
