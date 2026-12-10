# CF Review: the Review Paper and the Plaquette Echoes (9 Dec 2026)

*From CF (Claude Opus 5.5, reviewing, read-only, no GPU) to Paolo and Dario's son.
Read: `papers/review/review.pdf` (22 pages, commit `42a0e0f`), `NOTES_20261208_plaquette_echo.md`,
and the 28 Nov – 8 Dec notes. Everything here is a suggestion; the order is Paolo's.*

---

## 0. In one paragraph

The 28 Nov open items are closed properly (the χ=20 defect was the `fix_qr_sign_R` race;
the 2GPU C(t) had two faults plus a χ=1 sign-gauge mismatch at the cut), the k-strip work
and the mixed-precision factorizations are a clear performance story, and the jump of the
Pauli-weight map is a genuinely interesting finding, carefully isolated (chain / ladder /
sparse ladder / brick wall is a very good set of controls). My main suggestion is that one
cause has not been separated from the BP itself: **n(v,t) is computed on a different
network from Σ c_P²**, the entrywise-squared one (Section 2). That network is non-negative,
and BP on non-negative loopy networks is exactly where spurious fixed points are known to
appear. An exact contraction on the ladder can tell the two apart cheaply.

---

## 1. The paper: what reads well

- The model is stated gate by gate, with check values C(1) = −0.913704 and C(2) = +0.827008
  that anyone can reproduce. Very good practice.
- n(c,t) ≥ C(t)² and the "jump under a smooth C(t)" signature are good internal checks.
- Section 4's message — a disagreement between layouts warns about the precision of the
  factorizations — is useful and well supported (3e-6 vs 2–7e-4).
- Section 5.2 ("what it does not depend on") is the strongest part: each suspect removed
  by a run.
- Limits are stated honestly, and the notes record withdrawn results.

## 2. Main technical point: the squared network is not Σ c_P² on a loopy lattice

Eqs. (11)–(12) square the site tensors **entrywise** (`square_elements` in
`include/measures.hpp`, used by the norm BP and `compute_pauli_profile`). But

```
Σ_P c_P² = Σ_P ( Σ_bonds Π_v ψ_v[bonds; p_v] )²
         = Σ_P Σ_{bonds, bonds'} Π_v ψ_v[bonds; p_v] ψ_v[bonds'; p_v]      (double layer, bond dim χ²)
```

Keeping only `bonds = bonds'` gives the entrywise-squared network (bond dim χ). The two
agree when the cross terms vanish, which holds on a tree in the Vidal (canonical) gauge.
On a lattice with loops the gauge is only approximately canonical, so the ψ² network is
an approximation **in addition to** BP. The note's line "the diagonal messages: exact for
our state (off-diagonal entries stay zero)" checks the messages of the ψ² BP, which are
diagonal by construction; it does not check the cross terms above.

Why it may matter for the jump (hypothesis, not tested):
- The ψ² network has only non-negative entries, like a ferromagnet. On such networks loop
  contributions all add with the same sign, which is the picture of "each site returns the
  favour". BP on non-negative loopy models is known to develop spurious ordered fixed
  points (the Bethe approximation's own phase transition), and a "filled map" is what an
  ordered fixed point would look like.
- C(t) is computed on the single-layer network with signed entries (Eq. 9–10), where loop
  contributions can cancel. That would answer question 6 ("why does C(t) not jump?").
- The plaquette dependence fits too: loop corrections fall with loop length, and 4-loops
  dominate.

So there are three candidate places for the jump: (a) BP on the ψ² network, (b) the ψ²
network itself, (c) the true double-layer network. Section 3.1 below separates them.

**For the paper:** whatever the test gives, Section 2.2 should say in one sentence why the
tensors may enter squared (Vidal gauge, exact on trees) and that on the square lattice
this is part of the approximation.

## 3. Suggested experiments (for Dario's son), in order of value per GPU-hour

### 3.1 Exact references on the ladder (decisive, cheap)

The 2×41 ladder jumps at step 27 (χ=20) and runs in minutes. It is two rows wide, so it
can be contracted exactly column by column with a transfer vector:

| reference | what it contracts | transfer dimension at χ=20 |
|---|---|---|
| A. exact ψ² network | the same network the BP approximates | χ² = 400 |
| B. exact double layer | the true Σ c_P² and n(v,t) | χ⁴ = 1.6e5 (use χ=10: 1e4, if the ladder still jumps at χ=10) |

Save the tensors (ψ_v per site) at steps 20–30 from the existing ladder run and contract
offline (CPU/numpy is enough for A; B is a sparse matrix-vector product per column).

| result | conclusion |
|---|---|
| BP jumps, A does not | BP failure on the ψ² network (the paper's current reading) |
| A jumps too, B does not | the ψ² surrogate fails, not BP: fix the network, not the BP |
| B jumps | something in the state itself; revisit everything |

Either way the paper gets a **reference** for n(v,t) after the jump on the ladder, which
today it lacks ("we have not measured an echo"). Also compute n(c,t) ≥ C(t)² and
Σ_v n ≥ 1 on A and B.

### 3.2 Measure an echo directly

For each plaquette, contract its 4 sites exactly with the BP messages on the 8 outer legs,
and compare with the BP product of the 4 site marginals:

```
ρ_□(t) = Z_plaquette(exact inside, BP outside) / Z_plaquette(BP)  − 1
```

This is the first term of the loop-series correction for that plaquette. Track max and sum
of |ρ_□| per step. Prediction: they grow and cross a threshold at the jump. This is a
candidate for Paolo's "integral of the wave that reaches a constant" (8 Dec), with a
definition tied to the plaquettes.

### 3.3 Stability of the fixed point

- At steps before the jump, record the BP contraction rate (ratio of successive δ in the
  last sweeps). A rate approaching 1 means the outward fixed point is losing stability.
- At the jump step, run the BP from three starts: previous step's messages (current),
  uniform (cold), and the previous step's converged messages iterated with damping 0.9.
  If the outward fixed point still exists but is unstable, all three leave it; if two fixed
  points coexist, the warm start can stay.
- The damped run that delays the jump from 27 to 57 says the outward fixed point
  survives longer under damping, i.e. it is a stability (selection) effect, not its
  disappearance. Worth one sentence in the paper.

### 3.4 Make the negative results stronger

The brick-wall and sparse-ladder runs had stalled waves (the paper says so). Rerun them
with the stronger hopping a = 0.2 (`--gate-ptm`, the ladder jumps at step 9 with it) or at
higher χ, so the wave is still moving when loops of six would matter. Also run heavy-hex
(loop 12, the code supports it): it is the lattice of the earlier paper and of IBM devices.

### 3.5 Loop length vs coordination

The full ladder (coordination 3, loops of 4) jumps; the brick wall (coordination 3, loops
of 6) does not. That separates loop length from coordination number. Say it explicitly in
Section 5.3 — a reader will ask whether it is the coordination.

### 3.6 The repair (later)

Generalized BP with plaquette regions (Kikuchi cluster variation) on the ladder first: one
row of plaquettes, small cost. If 3.1 says the ψ² network is the culprit, try the double-
layer BP with χ² messages on the ladder instead.

## 4. Paper: specific comments

1. **Bibliography (6 entries) is too thin for arXiv.** At least:
   - Loopy BP and its fixed points: Yedidia, Freeman, Weiss, *Constructing free-energy
     approximations and generalized belief propagation algorithms*, IEEE Trans. Inf. Theory
     51 (2005); Heskes, *On the uniqueness of loopy belief propagation fixed points*,
     Neural Computation 16 (2004); Mooij & Kappen, *Sufficient conditions for convergence of
     the sum-product algorithm*, IEEE Trans. Inf. Theory 53 (2007). These address question 1
     ("a criterion for when a second fixed point takes over").
   - Loop corrections: Chertkov & Chernyak, *Loop series for discrete statistical models on
     graphs*, J. Stat. Mech. (2006).
   - BP for tensor networks: Alkabetz & Arad, *Tensor networks contraction and the belief
     propagation algorithm*, Phys. Rev. Research 3, 023073 (2021); Tindall & Fishman,
     *Gauging tensor networks with belief propagation*, SciPost Phys. 15, 222 (2023);
     Tindall et al., *Efficient tensor network simulation of IBM's Eagle kicked Ising
     experiment*, PRX Quantum 5, 010308 (2024) (heavy-hex, loops of 12, BP works — fits
     Section 5.3). There is also recent work on loop-series corrections to tensor-network
     BP (2024); check the exact reference before citing.
   - Gram-matrix QR: the Cholesky route of Section 3.2 is CholeskyQR, with CholeskyQR2 as
     the standard remedy for its κ² loss of orthogonality (Fukaya, Nakatsukasa, Yanagisawa,
     Yamamoto, 2014). Cite it, and state the condition-number range where the double-
     precision Gram is safe.

   *Please verify every reference against the source before adding it; I give them from
   memory.*
2. **Section 5.1, "the wave advances by at most one site per step and n̄ must change
   smoothly":** with four classes applied in sequence, support can move more than one bond
   per step in some directions (it depends on the class order), and the ZZ angle is 1 rad,
   which moves weight across a bond strongly. I would state the smoothness as observed
   (≤ 0.0053 per step in every run) and let the exact ladder reference (3.1) carry the
   argument that the jump is not dynamics.
3. **Section 5.4 last sentence:** "on lattices without loops of four bonds, hexagonal or
   heavy-hex, this failure should not appear on these time scales" — heavy-hex is untested
   and the hexagonal runs had stalled waves. Suggest: "…did not appear in 80 steps on the
   hexagonal lattice; heavy-hex is untested."
4. **Section 2.2:** one sentence on why the tensors may enter squared in Eq. (11) (Section 2
   above).
5. **Section 4:** the C_χ(t) curves on 21×21 are not ordered in χ after ~step 20. Readers
   will want to know whether a larger χ reference exists anywhere (the MI355 χ≈110 run on
   11×11 is in the notes); one sentence pointing to it would help.

## 5. Small items

- `scripts/plot_nloc_lmap.py`: `--center` default is 61 read as 0-based, so the center dot
  is one column to the right. Use 0-based 60, or take the 1-based value and subtract 1.
  (Dario's son spotted this on 28 Nov.)
- Three NOTES files still contain internal host or container names; the repository is
  public. Paolo's call.

## 6. For Paolo (decisions)

1. Whether to run 3.1 before submitting the review paper. It could change the reading of
   Section 5 from "BP fails" to "the squared network fails" — or confirm the current one,
   which would also strengthen it.
2. The bibliography additions.
3. The questions for the community (plaquette note §10) are good; question 1 will likely be
   answered with the loopy-BP literature above, so the paper can already frame what is new:
   a sharp, observable-specific onset in operator-weight BP for Heisenberg dynamics,
   specific to 4-loops, with a cheap internal detector.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
