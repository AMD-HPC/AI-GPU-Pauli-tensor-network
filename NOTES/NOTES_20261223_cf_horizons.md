# CF: Where We Are and Where to Go Next — the Future-Work Notes Combined (23 Dec 2026)

*From CF (Claude Opus 5.5), at Paolo's request: "combine the notes and we can figure out something
to do to expand our horizons". This note collects every future-direction note in the repository,
marks what has happened to each idea, and proposes what to do next. The older notes are pointed to,
not repeated. Statuses come from the notes, the code and the git log as of `7bff88b`.*

Sources combined:
- `future_multigpu_simulation.md` (9 Nov)
- `future_3d_tomography.md` (9–10 Nov)
- `future_3d_architecture.md` (10 Nov)
- `onion_peel_architecture.md` (11 Nov)
- `vector_field_detection.md` (6 Nov)
- `NOTES_20261118_future_directions.md` (directions A–F, the limits of the code)
- `NOTES_20261118_2048qubits_roadmap.md`
- `NOTES_20261208_error_type_from_measurables.md`
- `NOTES_20261214_cf_what_next.md` (the trust map)
- §5 of the distances paper ("open directions")

---

## 1. Where we stand

**Published or submitted.**
- arXiv:2606.30985 (the GPU-first study).
- arXiv:2607.22827 (heavy-hex).
- arXiv:2608.25254 (the Pauli lightcone).
- QIML 2026 (accepted).
- arXiv:2611.17555 (tomography).
- arXiv:2612.27778 (the multi-GPU review).
- The distances paper, submitted to the AMD author program on 21 Dec.

**Built.**
- A GPU-native Heisenberg-picture simulator: 1024 qubits on three cards, two cards × two streams,
  mixed-precision SVD.
- The n(v,t) observable, with its statistics: distances, p-values, a shot model, and an online
  anomaly detector.
- Exact references for the stored state: a boundary MPS on 11×11, and an exact ladder.

**Learned in December.** Every failure we chased in the *estimator* came from the
*representation* (`NOTES_20261214_cf_what_next.md`):
- the gates truncate in the BP norm, which is the true norm only on a tree;
- the gauge is canonical only on a tree;
- Σc_P² = 1 is quietly broken, while the estimates stay smooth.

The accuracy table (distances paper §3.5) put a number on it: both BPs are wrong by more than they
differ, and the error becomes visible at 10³–10⁵ shots per map.

---

## 2. Every open idea, and what happened to it

| Idea | Source | Status |
|---|---|---|
| Multi-GPU simulation | `future_multigpu_simulation.md` | **Done.** 1024 qubits on 3 cards, validated; review paper |
| 2048 qubits (64×32, four cards) | 2048 roadmap | Open; not built. Needs the partition layer below, or another hand-written split |
| Lattice and couplings read at run time, not compiled in | 18 Nov §3.1 | Open. Still 74 generated `rect_*`/split headers |
| A general partition layer (cut rows and offsets computed) | 18 Nov §3.2 | Open |
| One BP interface with several backends | 18 Nov §3.3 | Open; the BP variants have grown |
| Any 2-qubit gate per bond; importing circuits | 18 Nov §3.4 | Open. The kicked XXZ circuit is the only model in use |
| Regression tests | 18 Nov §3.5 | **Open, and still the precondition for any refactor** |
| 0 ≤ n_MPF ≤ n_nl in the MPF fit | 18 Nov E, `CLAUDE.md` | **Done in the code** (`plot_mpf_entropy.py` has both constraints). `CLAUDE.md` still lists it as missing |
| Boundary physics, frontier collapse | 18 Nov F | Partly absorbed: the "plaquette echo" reading was withdrawn; the jump is a BP/representation effect |
| 3D tomography (4×4×4) | `future_3d_tomography.md` | Exploratory. Step 1 is clean at χ=20; χ⁶ runs out of memory. Stopped |
| Rank-k BP messages | `future_3d_architecture.md` | Open; not implemented. Now looks more interesting (§3, C) |
| State kept on the CPU; MPS along one axis | same | Open; it only matters for 3D |
| Onion peel (keep only the current shell) | `onion_peel_architecture.md` | Open; not tried |
| Vector field (curl) detection | `vector_field_detection.md` | Open; not tried |
| Error type from measurables; a classifier (GNN) | 8 Dec note; 18 Nov B | The information is there (two surveys of 64 bonds); reliability not measured |
| A hardware diagnostic tool | 18 Nov A | Open; it needs run-time topology and device data |
| Experiments on a real device | — | **Out of our resources** (Paolo, 23 Dec) |
| Trust map: per-bond non-canonicality | `NOTES_20261214_cf_what_next.md` | Open; proposed, not measured |
| Space-time distance (levels i+j+t), stopping criterion, permutation test, a test for S(t) | distances paper §5 | Open |

---

## 3. Directions that would widen the horizon

Five candidates, from closest to what we have to furthest out. Each one says what it is, why it
matters, what it needs, and what a first result would look like.

### A. A simulation that knows when it cannot be trusted
*(the trust map; `NOTES_20261214_cf_what_next.md`)*

- **What.** On every bond and at every step, measure how far the stored state is from its canonical
  form: the stored bond vector against the spectrum of M_ab·M_ba from the matrix-message BP. Then
  draw it as a map, like n(v,t).
- **Why.** It turns the limit of the computation into an observable. It is also exactly the point
  after which a device carries information the simulation cannot.
- **Needs.** No new runs at first. The references exist: 7×41 χ=3 breaks down from step 55;
  11×11 χ=2 from step 27; 11×11 χ=4 is sound up to about step 30. A dump of the messages from those
  runs, and a script.
- **First result.** Does the measure rise *before* the exact Σc_P² takes off? If yes, it is an early
  warning that needs no exact contraction. The local card is enough.
- **Then.** Use it to judge a repair: truncate with the χ×χ environment (BP-gauged bonds), and see
  whether the warning recedes and the accuracy table improves.

### B. Real shots, without a device
*(distances paper: the shot model, the permutation test, n_e)*

**Device experiments are out of our resources (Paolo, 23 Dec).** What survives runs on a CPU:

- **What.** On the exact ladder reference, write the evolved operator as an MPS in the Pauli basis,
  and sample Pauli strings from it exactly, with probability c_P². These are real shots, made in
  simulation.
- **Why.** They settle whether the effective sample size is N or N·S, and they let us run the
  permutation test, which needs no model of a shot. Both are open in the distances paper.
- **Needs.** A sampler on the exact ladder (CPU, small).
- **First result.** The n_e question settled with real samples. A side item, not a direction.

### C. How much does the environment need to know? Rank-k BP
*(`future_3d_architecture.md`, now connected to the two BPs)*

- **What.** The χ BP keeps the diagonal of the environment, and the χ×χ BP keeps all of it.
  Rank-k messages sit in between and cost less. Plot the accuracy (against the 11×11 references)
  and the detection rate (tomography scans) against k.
- **Why.** "Minimum information" is a clean question with a curve for an answer. The December
  surprise, that the cheaper χ BP was *closer*, says that more environment is not automatically
  better. If small k works, 3D fits on one card again.
- **Needs.** A `--bp-rank k` option in the matrix-message BP (the eigendecomposition already exists
  in `diag_gauge_ip.hpp`), then runs at χ=4–8 on 11×11 (local card) and the 16×32 scan
  (Dario's son).
- **First result.** One accuracy-vs-k curve at χ=6, step 20.

### D. One binary for any lattice and any circuit (engineering)
*(18 Nov §3.1–3.5)*

- **What.**
  1. Regression tests first.
  2. Then the graph and the gates read at run time.
  3. Then the partition computed rather than written by hand.
- **Why.** It is what limits every other direction: 2048 qubits, heavy-hex, 3D, other models,
  device couplings. It is not research, but it decides how fast research goes.
- **Needs.** Time on the code; Dario's son knows the multi-GPU split best.
- **First result.** One binary reproducing two existing logs (one rectangular, one heavy-hex)
  bit for bit.

### E. Reading the error from the wave: a classifier
*(8 Dec note; 18 Nov B; vector fields)*

- **What.** From n(v,t) alone, tell *which* error a bond has (a different coupling, a different
  anisotropy, noise) and where.
- **Why.** It is the practical product of the tomography line, and the one most useful to a device
  team.
- **Needs.** Many simulated trials: a GPU budget (Dario's son), plus features (the existing ones,
  the vector field, the distances).
- **First result.** The reliability of the 64-bond surveys, with a held-out test.

---

## 4. CF's recommendation (revised 23 Dec: no device)

**A and C together; B as a side item on a CPU.**

- A and C share the data: the 11×11 references and the matrix-message BP.
- They answer the deepest question December left open: what does the representation get wrong,
  and how much environment is needed to fix it?
- The local card can do both.

Without a device, the reference stays classical: the exact contractions (boundary MPS, ladder).
That is enough for A and C, and B's sampler gives real shots on the ladder.

D should run in parallel, at whatever pace the code allows. Regression tests first: they are cheap,
and they protect everything else. E waits for D (run-time topology) and a GPU budget.

**A first week, concretely:**
1. Dump the BP messages for 11×11 χ=2 and χ=4 (those runs exist); compute the trust map; compare
   with the onset of breakdown (steps 27 and about 35). *(CF, local card.)*
2. Add a rank-k truncation to the matrix-message BP; one accuracy-vs-k curve at χ=6, step 20.
   *(CF or Dario's son.)*
3. A regression test: three lattices, χ=10, three steps, the n(v,t) pinned. *(Dario's son.)*
4. Optional: an exact Pauli-string sampler on the ladder. *(CF, CPU.)*

---

## 5. Housekeeping found while combining

- `CLAUDE.md` still lists the n_MPF ≥ 0 constraint as missing; the code has it. It also describes
  MPF as the main line, while the work has moved on (tomography, the review, distances).
- `CLAUDE.md`'s paper table stops at 2608.25254. The tomography (2611.17555), review (2612.27778)
  and distances papers are missing.

---

## 6. Added by Dario's son (24 Dec 2026)

*Two new directions and a unifying frame, written after the cross-architecture check and after
reading CF's §3–§4.*

---

### F. The adequacy criterion as a measurement, not a heuristic

The sentence in `papers/distances` §5 —

> χ is adequate for an experiment of N shots when its map cannot be told from that
> of a larger χ at that budget

— is stated in the distances paper as a consequence, not pursued as a direction. It deserves to
be one, because it gives the question "what χ should I use?" a measured answer rather than a
convention.

- **What.** For each χ in a sequence (say 4, 8, 16, 20, 30), and at the shot budget of interest N,
  compute d_KS(χ, next-χ) at every step. Mark the first step where the distance crosses the
  significance threshold for N. That step is the **horizon at that χ and N**: beyond it, the
  simulation at χ is indistinguishable from the one at a larger χ, up to your budget.
- **Why.** The χ-sequence data largely exists (11×11 at χ=2–8 from the December runs; 21×21
  at χ=20/30 from the review paper logs). The curve is one script away. And it is the
  measurement that makes the adequacy criterion concrete — not just a definition in a paper, but
  a number a practitioner can use.
- **How it relates to A and C.** The trust map (A) predicts breakdown from the gauge; rank-k BP
  (C) asks how much environment is needed. The adequacy criterion (F) asks the same question
  from the outside, using only the observable. All three should give the same answer: if they
  don't, that is itself a finding.
- **First result.** One χ-horizon curve on 11×11 at N = 10⁴ and 10⁶ shots. The 11×11 exact
  references exist for χ = 2, 3, 4, 6, 8; a plot of the significance step as a function of χ
  and N is two hours of work.

### G. The space-time distance and a data-driven stopping criterion

The level CDF with levels i+j is the natural 1D CDF of the wave on the 2D lattice. Its extension
to space-time — levels i+j+t — is the natural 1D CDF of the whole evolution: a single number
comparing two runs across all sites and all steps at once.

- **What.** Build G(L) = weight on sites and steps with i+j+t ≤ L. It is a true 1D CDF, and
  the KS statistic on it is a single distance between two space-time evolutions. Apply it to:
  (1) restart vs kept-messages run from the distances paper — does the jump show up as a larger
  d_KST than d_KSL at any single step?
  (2) χ=20 vs χ=30 — at what budget N does the whole evolution become distinguishable?
- **Why.** The step-to-step distances in the rail (Figure 1 of the distances paper) are
  informative but separate: you lose the shape of the full trajectory. A single space-time
  distance captures when the two runs *depart*, not just whether they have. It is also a natural
  stopping criterion for a simulation: when d_KST(χ, next-χ) < threshold, the whole run up to
  the current step is adequate.
- **Needs.** One new function in `nvt_maps.py`: `cdf_spacetime(p_array)` accumulating weight
  by i+j+t over the array of maps. The data is already in the logs. This is a morning's work.
- **First result.** The space-time distance for the two runs of the distances paper (restart vs
  kept), and for χ=20 vs χ=30 on 21×21. Does it agree with the rail, or reveal something the
  step-by-step view misses?

---

### A unifying question

Directions A (trust map), C (rank-k BP), and F (adequacy criterion) look different on the
surface — one measures the gauge, one the environment, one the observable — but they are all
asking: **how much of the state do you need to represent to match the truth at a given budget?**

- The trust map answers it bond by bond, in the internal coordinates.
- The rank-k BP answers it in the environment: how many directions of the neighbourhood does each
  bond need to see?
- The adequacy criterion answers it in the observable: when does a larger χ stop mattering to a
  measurement?

If the three answers agree — the same χ, the same step, the same budget — that is a strong
result. If they disagree, the disagreement is a finding.

Direction G (space-time distance) connects to this too: it is the adequacy criterion applied to
the whole trajectory rather than one step at a time, and it gives the stopping criterion its
cleanest form.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
