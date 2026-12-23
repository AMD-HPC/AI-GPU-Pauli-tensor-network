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

### B. The bridge to a device: n(v,t) from real shots
*(distances paper: the shot model, the permutation test, n_e)*

- **What.** The paper now says how n(v,t) is measured: Bell sampling gives each Pauli string with
  probability c_P². The next step is to produce real shots.
  - First, exactly on a small strip (the ladder reference), to settle whether the effective sample
    size is N or N·S and to run the permutation test.
  - Then, design a device experiment: which lattice, how many shots, and at which step the
    simulation stops being trustworthy (A says where).
- **Why.** Every paper so far is classical. The distances give the device experiment a budget and a
  test; A gives it a reason.
- **Needs.** A sampler on the exact ladder (CPU), and a partner device later. Per `CLAUDE.md`, no
  device identifiers go in the papers.
- **First result.** The n_e question settled with real samples, with no model of a shot.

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

## 4. CF's recommendation

**Start with A and C together, and keep B as the horizon.**

- They share the data: the 11×11 references and the matrix-message BP.
- They answer the deepest question December left open: what does the representation get wrong,
  and how much environment is needed to fix it?
- The local card can do both.
- They lead naturally to B. A says where the simulation stops; the distances say how many shots a
  device needs to see it. That makes the device experiment the first one designed by its own
  simulator.

D should run in parallel, at whatever pace the code allows. Regression tests first: they are cheap,
and they protect everything else. E waits for D (run-time topology) and a GPU budget.

**A first week, concretely:**
1. Dump the BP messages for 11×11 χ=2 and χ=4 (those runs exist); compute the trust map; compare
   with the onset of breakdown (steps 27 and about 35). *(CF, local card.)*
2. Add a rank-k truncation to the matrix-message BP; one accuracy-vs-k curve at χ=6, step 20.
   *(CF or Dario's son.)*
3. A regression test: three lattices, χ=10, three steps, the n(v,t) pinned. *(Dario's son.)*
4. Write down the device-experiment question in one page: lattice, step, shots. *(Paolo, with CF.)*

---

## 5. Housekeeping found while combining

- `CLAUDE.md` still lists the n_MPF ≥ 0 constraint as missing; the code has it. It also describes
  MPF as the main line, while the work has moved on (tomography, the review, distances).
- `CLAUDE.md`'s paper table stops at 2608.25254. The tomography (2611.17555), review (2612.27778)
  and distances papers are missing.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
