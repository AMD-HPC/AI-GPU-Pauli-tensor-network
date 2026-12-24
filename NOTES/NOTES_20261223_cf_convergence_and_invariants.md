# CF: Convergence in Plain Words, and Is the Frontier an Invariant? (23 Dec 2026)

*From CF (Claude Opus 5.5) to Paolo and Dario's son. Paolo: "with DS we have been fighting the
question: what χ, how many steps, and what is the correct simulation. Today we learned something
about the convergence and the amount of the error … I am still interested in the invariants … I think
the frontier of the wave should be less sensitive to all of these."*

Background, same day: `NOTES_20261223_cf_bp_gauge.md` §8–§10.

---

## 1. "Convergence": three different things

**1. The BP converging, inside each step.** Each site asks its neighbours: "what does the rest of
the lattice look like from where you stand?" Each answer is a message. Messages are updated from
messages until they stop changing; that fixed point gives n(v,t). This convergence says only that
the *calculation* has settled. The BP treats the lattice as if it had no loops, and the error from
that assumption grows with χ (§10 of the gauge note: 0.1% → 2% → 3–4% → 7% in size at step 10, for
χ = 2, 3, 4, 6 on 11×11).

**2. χ converging: the important one.** χ is how much each bond is allowed to keep. Too small, and
every gate throws part of the operator away. That is the large error: 20–40% in size per step in χ
on 11×11, against a few percent for the BP. Without an exact answer:
1. Run the same simulation at a few χ (for example 4, 8, 16).
2. At each step t, compare the maps of consecutive χ with the distances: KS on the shape, the
   change of the size S.
3. Choose the shot budget N of the experiment. It gives a threshold below which a difference is
   invisible at N shots.
4. χ is *enough* at step t if the next χ changes the map by less than that threshold.

**3. How many steps: the horizon.** The same comparison gives it. Early on, consecutive χ agree. As
the operator spreads, they part, and the step where the difference crosses the threshold is where
that χ stops being trustworthy. The answer is a pair: "χ = 8 is good up to step 25 at 10⁴ shots",
for example. To go further, use a larger χ.

**Two cheap warning lights, with no exact answer needed:**
- the gap between the two BPs on the same tensors (a lower bound on the loop error, not the error);
- the size S jumping from step to step, or from χ to χ (the smoothness rail of the distances paper).

**For any Hamiltonian evolution.** The BP error belongs to the method, not to the physics. Any
evolution simulated this way meets the same two errors: truncation (set by χ, the large one) and
loops (set by the BP, growing with χ). Both show up in the χ comparison. "What χ, how many steps"
becomes a measurement: a short sequence of χ, read at the shot budget of interest.

**Caveat.** The rule assumes that when χ and the next χ agree, both are close to the truth. Usually
true, not guaranteed. On 11×11 it can be tested against the exact references (open).

---

## 2. Is the frontier an invariant? The test

Paolo's hypothesis: the frontier of the wave is less sensitive than the bulk to χ, to the choice
of BP, and to the loops (the CLAUDE.md view: χ ≈ 1 at the frontier, so the simulation is most
faithful there).

**Test** (`scripts/frontier_invariance.py`, new; outputs `logs/cf_local/frontier_invariance_11x11.txt`
and `_21x21.txt`):
- the arrival time T_ε(v) is the first step at which n(v,t) > ε (ε = 10⁻⁴ as in CLAUDE.md, plus
  10⁻³ and 10⁻²);
- the arrival maps are compared across χ and between the two BPs, against how much the size S
  moves between the same runs;
- at fixed steps, the classification "n > ε" is compared with the exact contraction of the same
  tensors.

Runs (all with the source at the centre): 11×11 χ BP at χ = 2, 3, 4, 6, 8, 10, 20, 30, 40, 50, 60,
and χ×χ BP at χ = 4, 6, 8, 10, 20, 30, 40 (`logs/cf_local/`, `logs/repro_fixed/normbp/`); 21×21
χ = 20 and 30, both BPs, and the restart run (multi-GPU paper).

## 3. Results

### 3.1 Against the choice of BP (same tensors): the frontier is invariant

11×11, ε = 10⁻⁴, same χ, χ×χ BP against χ BP:

| χ | arrival identical | within one step | the size S differs by up to |
|---|---|---|---|
| 4 | 95% | 97% | 12% |
| 6 | 94% | 100% | 20% |
| 8 | 85% | 98% | 21% |
| 20 | 86% | 100% | 33% |
| 40 | 91% | 100% | 42% |

The bulk differs by 12–42% between the two BPs; the frontier almost never moves by more than one
step. On 21×21 χ=20 the agreement is weaker at ε = 10⁻⁴ (57% identical, 78% within one step) but
strong at ε = 10⁻² (87%, 99%).

### 3.2 Against the loops (the exact contraction of the same tensors): invariant

The sites classified differently by "n > ε", BP against exact, on 121 sites:
- χ = 3, 4 and 6, steps 10–30: 0 to 4 sites, while the size is off by up to 7%;
- χ = 8: 2 to 10;
- χ = 2: 0 or 1 site through step 16, then 1 to 3 per step through 19. From step 20 the χ=2 state
  itself breaks down, and so does everything else.

### 3.3 Against χ (truncation): invariant only once χ is large enough

11×11, against χ = 60, ε = 10⁻⁴, sites reached by step 5 in the χ=60 run (90 of them, the leading
edge):

| χ | arrival identical | within one step |
|---|---|---|
| 2 | 14% | 24% |
| 4 | 36% | 39% |
| 8 | 63% | 70% |
| 20 | 93% | 100% |
| 40 (χ×χ BP) | 94% | 100% |

At small χ the frontier is **slower**. At step 5, n > 10⁻⁴ holds on 90 sites at χ=60 but on only 39
at χ=4. Truncation removes the small singular values first, and the far frontier is exactly the
small part of the operator: the weight that reaches distant sites is tiny, and it passes through
interior bonds that are capped. A frontier site may have χ ≈ 1 on its own bonds, but what arrives
there was carried through the interior, and the interior is where χ cuts.

Once χ is large enough the frontier settles well before the bulk: at χ=40 the arrival is identical on
93% of sites and within one step everywhere, while S still differs by 15% from χ=60. A lower ε is
the more stable choice at large χ (χ=40: 93% identical at 10⁻⁴, 54% at 10⁻²).

On 21×21, χ=20 against χ=30: the early frontier agrees (step 5: 99% identical), and the agreement
decays as the wave grows (step 10: 68%; step 15: 52%; step 20: 45%). At this size χ = 20–30 is far
from converged (S differs by up to 40%). The restart run, as expected, departs everywhere after its
jump.

## 4. What this says

1. **The frontier is an invariant of the *estimator*.** The choice of BP and the loop error barely
   touch it, while they move the bulk by 10–40% (§3.1, §3.2). This confirms Paolo's intuition for
   everything that belongs to "the way the simulation works": the BP, the gauge, the loops.
2. **It is not an invariant of *truncation* at small χ.** The frontier is made of the smallest
   amplitudes, and those are what truncation drops first, so a small χ delays the wave (§3.3). The
   frontier converges in χ *faster* than the bulk, but it needs χ large enough to carry the tail:
   on 11×11, χ ≳ 20; on 21×21, χ = 30 is not yet enough after step 10.
3. **A practical rule follows.** For the frontier (arrival times at ε ≈ 10⁻⁴), the χ sequence
   converges early, and the estimator does not matter. So use the cheap χ BP, and spend the effort
   on χ until the arrival map stops moving. That happens long before the bulk stops moving.
4. **A correction to a phrase in CLAUDE.md.** "The frontier is protected, χ ≈ 1 there by
   construction" holds for the estimator, but not for truncation at small χ: what arrives at the
   frontier was carried through the capped interior. Paolo's call whether to change the wording.

**Limits.** Arrival times are discrete (one step); ε is a choice; two lattices and one model. The
"truth" for χ is the largest χ run (60 on 11×11, 30 on 21×21), not an exact answer.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
