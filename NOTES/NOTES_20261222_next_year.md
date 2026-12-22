# Next Year: Open Directions (22 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

---

## 1. The adequacy criterion

The sentence from `papers/distances` §5 is a new idea worth testing seriously:

> χ is adequate for an experiment of N shots when its map cannot be told from that
> of a larger χ at that budget.

What we have is the 21×21 kicked XXZ case at χ=20 vs χ=30. What we need:
- Same test on other models (Ising, Heisenberg with different Δ)
- Same test on larger lattices (the χ needed grows with the system)
- The step at which two χ values part as a function of N — does it scale predictably?
- Connection to real hardware: N is fixed by the device, not a parameter. What χ is
  adequate for a 50-qubit device running 10 cycles with 10⁴ shots?

## 2. Walk-forward + adequacy → self-validating simulation

The walk-forward detector (each run scored against its own past) and the adequacy
criterion (each χ scored against a larger χ at a fixed budget) are the same idea in
two directions: time and bond dimension. Together they give a simulation two
independent checks:
- smoothness rail: did anything break between steps t and t+1?
- χ rail: is the current bond dimension distinguishable from the next one up?

A run that passes both is self-validated. This is the framework we want to build.

## 3. Tomography next paper

`papers/distances` gives the seismic scan a statistical backbone it was missing.
The open thread: given a seismic scan and a budget N, which bonds are detectable,
and with what confidence? The distances paper already has the numbers (one bond in
976: d_KS ≈ 1e-4, Hellinger power 0.69 at 1e6 shots one-site-per-shot model).

The natural next paper frames bond detection as a hypothesis test with the distances
as the test statistic. The tomography paper (arXiv 2611.17555) has the geometry;
the distances paper has the statistics; the missing piece is a systematic study of
detection power as a function of N, bond position, and step.

## 4. Jaynes §3

We stopped mid-§3 (maximum entropy formalism). Resume from (3-1)–(3-4).
Reference: `memory/jaynes_1957.md`.

---

*Happy new year. See you next year.*
