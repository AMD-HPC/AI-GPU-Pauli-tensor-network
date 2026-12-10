# The plaquette echoes: why the Pauli-weight estimate jumps (8 Dec 2026)

> **Superseded in its reading (10 Dec 2026).** The measurements in this note stand, with one
> exception; the explanation does not. The jump is not a wave returning around the plaquettes:
> it is the entrywise-squared network ceasing to represent Σ c_P² on a lattice with loops, and
> the BP then converging to that network's own answer. The name "plaquette echoes" is
> withdrawn (Paolo, 9 Dec). The exception: "loops of six bonds never jump" is false, the
> hexagonal lattice jumps at step 69 with the hopping angle 0.2. See
> `NOTES_20261210_exact_ladder_reference.md` and `NOTES_20261210_reply_to_cf.md`.

One place for everything found on 5–8 December about the failure of the belief propagation
(BP) for n(v,t). Earlier notes with the day-by-day record:
`NOTES_20261205_21x21_two_sources_norm_bp.md` (which also keeps two findings that were
withdrawn). The paper section is `papers/review/review.tex`, Section 5.

## The name

**Plaquette echoes** (Paolo, 8 Dec: plural, "because I believe it is the contribution by
more than one loop"). A plaquette is the smallest loop of the square lattice, four bonds
around a square. An echo is the weight that goes around one and comes back to a site by a
second way. Many plaquettes surround the path of the wave, and the hypothesis is that the
jump is their joint contribution. The observed failure, the abrupt change of the map, is
**the jump**; the plaquette echoes are what we think causes it. (Paolo's hypothesis: "each
site returns the favour by a small quantity; what if the chain is long enough that we
create a back wave strong enough to create interference?")

Two things to keep apart:
- The jump is an artifact of the estimator. BP is a mathematical device; a quantum
  computer does not run it, and the true n(v,t) has no jump.
- The echoes may still be physical: weight really does go around plaquettes and return.
  Whether that self-interference has a measurable effect on a device (for example on how
  linearly a Trotter step acts) is an open question, separate from the BP failure.

## 1. What is observed

- n(v,t) is a probability (a Pauli string of the operator, drawn with weight c_P², acts on
  site v). Its mean over the sites, n̄(t), is the fraction of the lattice the operator
  occupies.
- In every run on 21×21, n̄ changes by at most 0.0053 from one step to the next until one
  step where it changes by 0.06 to 0.47. That step is the jump (criterion: |Δn̄| > 0.05).
  The Kolmogorov–Smirnov distance between consecutive maps marks the same steps (0.07
  falling to 0.02 from step 12, then 0.13–0.57), and is useless in the first 10 steps.
- At the jump the diamond drawn by the wave is lost in one step; the reach goes from 9
  hops to 13–15 and the weight then spreads over the light cone.
- C(t), computed from the same state, is smooth across the jump (same ratio to the
  previous step before and at it). A map that jumps under a smooth C(t) is how a run can
  recognise the failure by itself. The number of BP rounds at least doubles at the jump
  in 7 of 13 runs only.

## 2. What the jump is not about

| candidate | evidence against |
|---|---|
| precision | a run entirely in double precision jumps at the same step with the same maps |
| cuts, number of cards | one card without cut and three cards jump alike |
| a second source | one source is enough |
| the boundary | χ=20, sources (10,10), (5,10), (5,5), (2,2): edges touched 0, 1, 2, 2; jump at 25, 28, 27, 30 |
| the area covered | same four runs: 157, 147, 137, 81 sites with n > 1e-3 one step before |
| causality | weight beyond the light cone below 1e-31 before and after; the filled map is wrong and still causal |
| χ, simply | jump at 28, 37, 31–32, 29, 26 for χ = 20, 30, 40, 50, 60 (source at the centre) |
| the start of the iteration | cold start: filled map from the first steps; damping 0.5: jump delayed from 27 to 57, not removed |
| the diagonal messages | exact for our state (off-diagonal entries stay zero) |

What the four source positions have in common is the length of the wave: reach 9 hops one
step before the jump (10 at χ=30, 11–12 at χ=40–60), already attained around step 20.

## 3. What goes with it

On 21×21, source at the centre, three things happen in order:
1. the front stops advancing (reach constant from about step 20);
2. C_χ(t) stalls (ratio to the previous step ≥ 0.995: steps 13–22 at χ=20, 25–28 at χ=30,
   17–20 at χ=60; slowest decay at 22 and 20 for χ=40, 50);
3. 6 to 10 steps later the map jumps.

The stall is the truncation at χ. It also happens where there is no jump (Section 5), so
stall and jump are different things that we first saw together.

## 4. It needs loops

Lattices 41 sites long, source in the middle, 80 steps (one-strip programs
`main_split_rect{1,2,3,5}x41_k1`; logs `logs/repro_fixed/normbp/ladder_*.log`).

| lattice | χ | largest change of n̄ in one step | jump |
|---|---|---|---|
| chain 1×41 | 2, 3, 4, 8, 20 | 0.013–0.015 | none |
| ladder 2×41 | 20 | 0.16 | 27, again 40 |
| 3×41 | 20 | 0.19 | 36 |
| 5×41 | 20 | 0.48 | 53 |
| 21×21 | 20 | 0.06–0.25 | 25–30 |

The chain never jumps, not even at χ=2 where every bond is saturated and the wave is
slowed to a third of its speed: truncation alone does not cause the jump. One row of loops
is enough. The width does not order the step (27, 36, 53, 25–30).

## 5. It needs loops of four bonds

`--rungs=K`: only every K-th rung of the ladder is kept, so the shortest loop has 2K+2
bonds. 2×41, χ=20, 80 steps.

| rungs kept | shortest loop | largest change of n̄ | jump | n̄ at 20 / 40 / 80 |
|---|---|---|---|---|
| every one | 4 | 0.16 | 27, 40 | 0.082 / 0.486 / 0.597 |
| every 2nd | 6 | 0.006 | none | 0.054 / 0.059 / 0.049 |
| every 3rd | 8 | 0.006 | none | 0.072 / 0.060 / 0.060 |
| every 5th | 12 | 0.005 | none | 0.068 / 0.053 / 0.050 |
| every 10th | 22 | 0.005 | none | 0.073 / 0.067 / 0.063 |
| one rung (a tree) | none | 0.007 | none | 0.117 / 0.232 / 0.393 |

Only the plaquettes give the jump. With loops of six bonds or more n̄ stays flat for 80
steps (the wave stalls, the estimate does not jump).

What this test does not control: removing rungs also thins the connections between the
two rows; the source is on a rung for K = 2, 5, 10 and not for K = 3; in the sparse
ladders the wave is stalled (total weight 4–6 sites' worth from step 20 to 80, reach 7–12
hops), so the test shows that a stalled wave with loops of six or more does not jump in
60 further steps, where the full ladder jumps five steps after stalling.

**Hexagonal lattice** (`--brick`, one strip): the vertical bond (r,c)–(r+1,c) is kept only
when r+c is even. Every site keeps its two horizontal bonds and one vertical bond: the
hexagonal lattice in its brick-wall drawing, three neighbours everywhere, shortest loop 6.
21×21, source (10,10), nominal gate, 80 steps (`brick_21x21_chi{20,40}_c10_10.log`).

| lattice 21×21, χ=20 | shortest loop | largest change of n̄ in one step | jump |
|---|---|---|---|
| square | 4 | 0.06–0.25 | step 25–28 |
| hexagonal (brick wall) | 6 | 0.0012 | none in 80 steps |

The hexagonal run at χ=40 also finished its 80 steps without a jump (largest change
0.0015). On the hexagonal lattice the wave also stalls early at χ=20
(n̄ between 0.011 and 0.018, reach 8 hops), so the same limit applies as for the sparse
ladders. Heavy-hex (loop 12) is not tested.

Summary of yes / no (χ=20, 80 steps, nominal gate): chain no; two chains joined once no;
ladder with every 2nd to 10th rung no; hexagonal 21×21 no; ladder with every rung yes;
strips of 3 and 5 rows yes; square 21×21 yes. **No four-bond loops, no jump.**

## 6. It depends on the strength of the gate

`--gate-ptm=FILE`: one gate, exp[−i(a/2)(XX+YY)]·exp[−i(d/2)ZZ], on every bond
(`scripts/make_perturb_ptm.py a d file`). Full ladder 2×41, χ=20, 80 steps
(`ladder_2x41_chi20_gate_*.log`).

| XX+YY angle a | ZZ angle d | jump step | step × a^1.5 |
|---|---|---|---|
| 0.05 | 1.0 | 71 | 0.79 |
| 0.10 | 1.0 | 27 (nominal; the gate read from a file reproduces the table) | 0.85 |
| 0.20 | 1.0 | 9 | 0.80 |

Halving the hopping angle moves the jump 2.6 times later; doubling it, 3 times earlier.
Three points fit step ≈ 0.8 / a^1.5; that is a fit, not a law.

ZZ series at a = 0.1 (all are abrupt: 0.12–0.24 in one step against at most 0.01 before):

| ZZ angle d | jump step | n̄ just before → at the jump | remark |
|---|---|---|---|
| 1.5 | 19 | 0.083 → 0.271 | returns to 0.08 at step 20, jumps for good at 24–28 |
| 1.0 (nominal) | 27 | 0.083 → 0.247 | |
| 0.5 | 57 | 0.072 → 0.308 | the mean is flat at 0.07 for 30 steps before |
| 0.25 | 28 | 0.207 → 0.341 | the wave is still advancing when it jumps |
| 0.1 (isotropic gate) | 43 | 0.242 → 0.361 | still advancing |
| 0 (XX+YY only) | 60 | 0.201 → 0.336 | still advancing |

- The jump is there at every ZZ angle, the isotropic gate and the pure XX+YY gate
  included. It is not a property of our strongly anisotropic circuit.
- The dependence on d is not monotonic (19, 27, 57, 28, 43, 60). There seem to be two
  regimes: for d ≥ 0.5 the wave stalls first (n̄ flat near 0.07–0.08) and then jumps; for
  d ≤ 0.25 there is no stall, n̄ grows steadily and the jump comes out of a moving wave.
  So the stall is not a precondition of the jump either.

**The gate is the speed of the wave; the jump follows the size of the wave** (Paolo, 8 Dec:
"I read this as the other tool to speed up / slow down the wave"). One step before the
jump, on the ladder:

| XY, ZZ | 0.05, 1.0 | 0.10, 1.0 | 0.20, 1.0 | 0.10, 1.5 | 0.10, 0.5 | 0.10, 0.25 | 0.10, 0.10 | 0.10, 0 |
|---|---|---|---|---|---|---|---|---|
| jump step | 71 | 27 | 9 | 19 | 57 | 28 | 43 | 60 |
| weight of the wave Σ n (sites) | 5.6 | 6.8 | 5.6 | 6.8 | 5.9 | 17.0 | 19.8 | 16.5 |
| reach (hops) | 9 | 7 | 6 | 7 | 8 | 10 | 12 | 11 |

For ZZ ≥ 0.5 the jump comes when the wave carries about six sites' worth of weight
(5.6–6.8) and reaches 6–9 hops, whether that takes 9 steps or 71. For ZZ ≤ 0.25 the wave
is larger at the jump (17–20 sites, 10–12 hops) and has not stalled. On 21×21 at χ=20 the
wave carries 11–12 sites' worth and reaches 9 hops one step before the jump.

## 7. The reading, and what is and is not shown

- BP is exact when what a site receives from one neighbour is independent of what it
  receives from the others, as on a tree. A wave expanding into empty sites is close to
  that. Around a plaquette a site receives, by its second neighbour, weight that it sent
  out itself by the first: an echo. When the echoes are strong enough the outward-looking
  fixed point of the BP is lost and the iteration falls to another one (the filled map).
- Shown: loops are necessary (Section 4); they must be plaquettes (5); the time depends
  on the hopping strength, and the jump exists for every ZZ angle (6); the failure is not
  numerical (2).
- Not shown: how the echoes add up, why it takes about 20 steps at the nominal angles,
  why the reach at the jump is 9 hops, why the width and χ do not order the step. The
  constant in "step ≈ 0.8/a^1.5" is three points on one ladder.
- "BP fails on loopy graphs" would also predict Section 4. What is specific here is that
  only the shortest loop matters and that the time is set by the gate.

## 8. What to do with it

- For the paper: n(v,t) from this BP is reliable on the square lattice for about 25 steps
  at the nominal gate; state the limit, the internal check (jump of n̄ under a smooth
  C(t)), and the plaquette echoes as the cause. Seismic runs use 3 steps and are unaffected.
- Possible fixes, none tried: a BP that treats a plaquette as one region (generalised BP,
  a 2×2 cluster), or a loop correction to the messages; both cost more per sweep.
- Where a quantitative law may come from (Paolo, 8 Dec): the explanation is partial and
  mostly observational; a later analysis may find an integral of the wave (its weight,
  its spread, its reach) that reaches a constant at the jump, with the constant tied to
  the number of loops. Starting facts: on the ladder the weight of the wave is 5.6–6.8
  sites one step before the jump for five gates whose jump steps go from 9 to 71 (ZZ ≥
  0.5), and 17–20 for ZZ ≤ 0.25; on 21×21 at χ=20 it is 11–12 with a reach of 9 hops.
- Cheap laboratory: the ladder 2×41 at χ=20 jumps like the full lattice and runs in
  minutes. Vary a, d, the length, the position of the source.
- Open physics question (Paolo): are the plaquette echoes visible on a device, as a
  self-interference that changes the effective action of a Trotter step, independently
  of any BP?

## 10. Questions for the community (to send out with the paper; Paolo, 8 Dec: "we will write the paper then we will ask the community and the physicists")

Paolo is not after the timing ("like the stock market"): the step depends on several
factors we have not sorted out. The questions are about existence and cause.

1. **Is this known?** BP on a loopy graph is expected to be approximate. Here it is
   accurate for about twenty steps and then fails in one step, and only when the loops
   have four bonds. Is there a name for it, or a criterion for when a second fixed point
   of the messages takes over?
2. **Why four and not six?** On the hexagonal lattice and on ladders with loops of six
   bonds or more nothing happens in 80 steps. What makes the shortest loop special? Is it
   the length, or that on the square lattice two sites of a plaquette share two
   neighbours?
3. **What sets the time?** Strongly the hopping (XX+YY) angle: 71, 27, 9 steps for 0.05,
   0.1, 0.2. Not monotonically the ZZ angle (19, 27, 57, 28, 43, 60 for 1.5 … 0), nor χ
   (28, 37, 31, 29, 26 for 20 … 60), nor the width (27, 36, 53, 25–30 for 2, 3, 5, 21
   rows). Hardly the boundary.
4. **Is there a cheap repair?** A BP that treats a plaquette as one region (generalised
   BP, a 2×2 cluster), or a loop correction to the messages. Has it been done for operator
   weights (a squared, non-negative network with diagonal messages)?
5. **Is anything physical behind it?** The jump is an artifact of the estimator; the true
   n(v,t) has no jump. Do the echoes around plaquettes leave a trace a device could
   measure, for instance in how a Trotter step acts over many cycles?
6. **Why does C(t) not jump?** It is computed from the same tensors by a BP of the same
   shape, without the square. Its curves stall and cross (C_χ(t)), but never jump.

What we can offer a reader who wants to look: the ladder 2×41 at χ=20 reproduces the jump
in minutes on one card; every table in Section 5 of the paper has its logs under
`logs/repro_fixed/normbp/`; the options are listed in section 9.

## 9. Code added for these tests

| option | where | what |
|---|---|---|
| generator without `--cuts`, any height | `scripts/gen_rect_split.py` | one-strip programs, chains and ladders included |
| `--rungs=K` | `include/strips.hpp` | keep every K-th rung (one strip) |
| `--brick` | `include/strips.hpp` | hexagonal lattice as a brick wall (one strip) |
| `--gate-ptm=FILE` | `include/strips.hpp` | one gate on every bond |
| `--perturb-ptm=FILE` | `include/strips.hpp` | the gate of one bond |
| `scripts/make_perturb_ptm.py` | | writes a gate for a pair of angles |
| `CPPSIM_COLOR_ORDER` | `include/trotter.hpp` | order of the colour classes (one-card step) |

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
