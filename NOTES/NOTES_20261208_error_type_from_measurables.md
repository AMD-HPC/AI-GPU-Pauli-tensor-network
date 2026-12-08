# Telling the type of a coupling error from measurable quantities (8 Dec 2026)

A self-contained note for whoever picks this up, for example to train a classifier.
Everything here comes from the Pauli-weight field n(v,t) alone, which is what a device
could measure. Nothing uses the Hamiltonian, the gate, or the position of the error.

Status: observations on a handful of bonds and two surveys of 64 bonds. They show that
the information is there. They do not yet show how reliably it can be extracted.

## 1. Setting

- Lattice 32×32 (1024 qubits), kicked XXZ circuit. Nominal bond gate
  exp[−i(a/2)(XX+YY)]·exp[−i(d/2)ZZ] with a = 0.1 and d = 1.0, kick R_x(0.9π) on every site
  (`NOTES_20261207_model_formulation.md`).
- Scan: sources (Z operators) on two shifted grids of period 6 (36 and 25 sources), 3 steps,
  χ = 30. Each grid is simulated with the nominal gates ("base") and with one bond changed
  ("perturbed").
- Measurable: n(v,t), the non-identity Pauli weight at site v after step t (line
  `PAULI_NLOC` in the logs; `PAULI_NL` is the same divided by the total).
- Signal: L(v,t) = −ln( n_pert(v,t) / n_base(v,t) ). Positive L = less weight than nominal.
- Existing detector (`scripts/detect_delta_logT.py`): a score per bond from the change of
  the transfer of weight across it; the bond with the largest score is declared.

## 2. How to make any error

    python3 scripts/make_perturb_ptm.py XY_ANGLE ZZ_ANGLE gate.txt     # nominal: 0.1 1.0
    ./main_split_rect32x32_k3_c11_21 30 3 1e-3 --center=<sources> --observables=nvt \
        --v_hop=0.9 --svd=gram64 --qr=cholesky64 --perturb-bond=B,0.8 --perturb-ptm=gate.txt

`B` is the lattice bond id (horizontal (r,c)–(r,c+1): r·31+c; vertical (r,c)–(r+1,c):
992+r·32+c). The number after the comma is ignored when a file is given. One perturbed scan
(both grids) takes about 31 s on three MI100 cards; the base scans are computed once
(`logs/repro_fixed/seismic_32x32_split/speed/k3_mixed/`). The survey script
`scripts/run_seismic_survey_32x32_split.sh` loops over bonds and keeps the `PAULI_NL` and
`PAULI_NLOC` lines of every run.

## 3. What distinguishes the errors (what we measured)

Five errors on each of four bonds, all two hops from a source
(`gates/`, `gates_v1198/`, `gates_b440/`, `gates_b1446/` under
`logs/repro_fixed/seismic_32x32_split/`).

| error | XY angle | ZZ angle |
|---|---|---|
| A: ZZ removed, XX+YY × 0.8 | 0.08 | 0 |
| B: ZZ removed | 0.10 | 0 |
| C: both × 0.8 | 0.08 | 0.8 |
| D: ZZ × 0.8 | 0.10 | 0.8 |
| E: XX+YY × 0.8 | 0.08 | 1.0 |

**3a. Size of the main signal** (L at the far end of the bond, steps 2 / 3):

| bond | A | B | C | D | E |
|---|---|---|---|---|---|
| 200, horizontal, along the source's row | 1.07 / 0.81 | 0.96 / 0.75 | 0.23 / 0.10 | 0.18 / 0.08 | 0.04 / 0.02 |
| 1198, vertical, leaving the row | 0.76 / 0.58 | 0.65 / 0.53 | 0.18 / 0.06 | 0.12 / 0.04 | 0.05 / 0.02 |

The main signal is always a deficit at the far end of the bond; the near end hardly
changes. Its size orders the errors, and C ≈ D + E (additive to 0.009 on bond 200).

**3b. Decay in time.** Ratio L(step 2) / L(step 3) at the far end, bond 200: 1.3 for A and
B (ZZ removed), 2.3 for C and D (ZZ reduced), 1.9 for E. On bond 1198: 1.3, 1.2, 2.9, 3.2,
2.4. A removed rotation and a reduced one have different time profiles.

**3c. Side sites.** Bond 200, L at the two sites beside the near end, step 3: −0.03 for B,
−0.01 for D (they gain weight when the ZZ angle is too small), +0.007 for E (they lose
weight when the XX+YY angle is too small). The site beyond the far end: 0.001 for D, 0.005
for E. Bond 1198, the site (6,15) next to the near end: +0.026 for E at step 2, 0 for D.
These are 1% effects, but in the simulation they are far above the noise (the nominal gate
read from a file reproduces the base run to 1e-7).

**3d. Position.** The same error looks different depending on where the bond is relative to
the source:

| bond | position | its class fires | score with C | ratio to the runner-up |
|---|---|---|---|---|
| 200 | along the source's row | early | 1.11 | 1.84 |
| 1446 | along the source's column | late | 0.96 | 1.82 |
| 1198 | leaving the row | late | 1.45 | 1.12 |
| 440 | leaving the column | early | 0.36 | 1.28 |

The runner-up of a bond that leaves the axis is the other bond into the same far site (two
shortest paths from the source). The order in which the four classes of bonds fire inside a
step also enters: after the first step a neighbour of a source holds 0.019, 0.033, 0.047 or
0.060 of weight according to whether its bond fires first, second, third or fourth
(`NOTES_20261207_model_formulation.md`, colour order).

**3e. Surveys** (64 random bonds, `survey_k3_chi30_mixed/`, `survey_k3_chi30_scaled/`).
Rank 1 of the existing detector, by distance of the bond from the nearest source:

| near end of the bond | bonds | error A | error C |
|---|---|---|---|
| on a source | 6 | 6 | 2 |
| one hop | 20 | 20 | 9 |
| two hops | 37 | 26 | 27 |

A strong error is easiest next to a source, a weak one two hops away.

## 4. What this means

- n(v,t) adds the weights of X, Y and Z, so the main signal (how much weight crosses the
  bond) cannot say which rotation is wrong: a ZZ error and a larger XX+YY error give the
  same number at the far end.
- The type is nevertheless visible in the *pattern*: the time profile at the far end (3b),
  the sign of the change at the sites beside the bond (3c), and the response of the site
  beyond it. These are functions of measurable quantities only.
- The pattern depends on the position of the bond relative to the source (3d, 3e), so a
  rule written by hand would need many cases. This is the kind of mapping a learned
  classifier handles well: input a local patch of L(v,t), output where and what.

## 5. A possible classifier

- **Input.** For a candidate bond: L(v,t) on the sites within two or three hops of the
  bond, for t = 1…3 and for both scans, in a frame aligned with the bond (so that all
  bonds look alike), plus the vector from the bond to the nearest source and the class of
  the bond (which of the four fires). Use the unnormalised n (`PAULI_NLOC`): the normalised
  one depends on the layout of the cards.
- **Output.** (i) is this the bond; (ii) the type: ZZ, XX+YY, both; (iii) the two angle
  changes, as a regression. Error C being the sum of D and E suggests the response is close
  to linear for small changes, which would make (iii) well posed.
- **Training data.** Cheap: 31 s per (bond, error) on three cards, so about 2800 samples a
  day; the lattice has 1984 bonds, and translation by the period of the sources (6) maps
  bonds onto each other, so the distinct positions are few (of the order of 72 in the bulk,
  more at the edges). A first set: all distinct bulk positions × a grid of (XY, ZZ) changes
  of both signs.
- **Baselines to beat.** The existing detector: 81% rank 1 for error A, 59% for error C,
  no type. A linear fit of L on the two angle changes per position.

## 6. Caveats

- Four bonds for the type signatures, all two hops from a source; not checked at other
  distances, at the edges, or for stronger couplings (angles above nominal).
- Simulation without shot noise. The main signal for error C is a 10–20% change of a
  weight of order 0.01–0.1; the side signals are 1% changes. The number of shots needed
  grows as the inverse square of the difference, so the type signatures are far more
  expensive to measure than the location.
- Three steps only. The kick mixes Y and Z at every step, so later steps may blur or
  sharpen the differences; not looked at.
- One error at a time. Two errors nearby have not been tried with these gates.
- The norm BP that computes n(v,t) is reliable for about 25 steps on 21×21
  (`NOTES_20261205_21x21_two_sources_norm_bp.md`); 3 steps are well inside.

## 7. An extension that removes the main limitation

A device can give the weights of X, Y and Z separately, from the same measurements that
give n (Paolo's question, 8 Dec). With w_P(v) the weight of the strings of O(t) that have
P at site v, and F_P = 2^{-N} Tr[O(t) P_v O(t) P_v] the out-of-time-order correlator with
P at v (strings that commute with P_v count +, the others −):

    w_X = (1 + F_X − F_Y − F_Z)/4,   w_Y = (1 − F_X + F_Y − F_Z)/4,   w_Z = (1 − F_X − F_Y + F_Z)/4,
    w_I = (1 + F_X + F_Y + F_Z)/4,   n = 1 − w_I = (3 − F_X − F_Y − F_Z)/4.

Checked numerically on a random 3-qubit operator. So n is itself assembled from the three
correlators, and keeping them separate costs no extra measurement; each w is a
combination of the same three estimates, so its shot noise is comparable to that of n.

The program computes the three weights at each site before adding them
(`compute_pauli_profile` in `include/measures.hpp`). Printing them separately would give
three fields instead of one. A ZZ rotation leaves a Z on the neighbouring site and an
XX+YY rotation leaves X and Y, so the three fields should separate the two kinds of error
in the main signal, not only in the 1% side effects. The kick mixes Y and Z at every step,
so the separation should be sharpest in the first steps after the wave crosses the bond.
Not implemented; the scan has not been run on the separated weights.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
