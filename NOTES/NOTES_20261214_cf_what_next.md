# CF: What Next — a Simulation That Knows When It Cannot Be Trusted (14 Dec 2026)

*From CF (Claude Opus 5.5) to Paolo and Dario's son. Written at Paolo's request, after the
exchange of 9–14 Dec, so the idea can be picked up later. A reflection, not a plan; nothing here
is measured beyond what the notes cited already show.*

---

## Where we are

The multi-GPU node does what we set out to build, starting from the Julia code long ago. The
review paper is close, and the short-term work (stochastic measures to show that the evolution of
n(v,t) is smooth) is an exercise. A good moment to take a breath and ask what comes next.

## The thread through the last week

We spent the week looking for the failure in the **estimator**. Each time the deeper cause was
in the **representation**:

| finding | where | the mismatch underneath |
|---|---|---|
| the jump of the χ BP | `NOTES_20261210_exact_ladder_reference.md` §10 | the restart of messages pushes the BP onto the squared network, which keeps only the diagonal terms, exact in a canonical gauge |
| the squared network's exact value goes wrong | same, §1–2 | the cross terms it drops are the loop terms of a gauge that is not canonical |
| the stored state's exact norm runs away (7×41 χ=3 from step 55; 11×11 χ=2 from step 27) | §14; `NOTES_20261213_cf_11x11_small_chi.md` §5.1 | each gate truncates in the norm of the BP messages (`absorb_env`/`deabsorb_env`), which is the true norm only on a tree |
| the slow steps of the χ×χ BP on 21×21 | §15 | at steps 42–43 the true environment of the source bond stops matching the stored bond vector |

It is the same mismatch every time. The tensors are truncated as if the lattice were a tree, and
they keep a gauge that is canonical only on a tree. The physics has a conservation law,
Σc_P² = 1, and the representation quietly breaks it. The estimates (both BPs, C(t), the BP's
ln Z) stay smooth and see nothing.

## What next, in one sentence

**Make the simulation able to know when it can no longer be trusted, and say so.**

## Concretely

1. **A per-bond measure of non-canonicality**, tracked in time like n(v,t): on every bond, the
   distance between the stored bond vector (squared, normalized) and the spectrum of M_ab·M_ba
   from the matrix-message BP. That spectrum does not depend on the basis (§15, item 3). It is
   local and cheap, and in the cases above it moved where things went wrong. A map of it would
   show where the representation is losing its own canonical form, site by site, step by step.
2. **Check it against the exact references we already have:**
   - 7×41 χ=3 and 11×11 χ=2: does it rise before the exact Σc_P² takes off (steps 55 and 27)?
   - 11×11 χ=4: is it still small at steps 10–30, where the boundary reference is sound, and
     rising at 35–40?

   If so, it is an early warning that needs no exact contraction.
3. **Aim the stochastic self-analysis at the representation**, not only at the smoothness of the
   map. Today showed that a map can be perfectly smooth while the state underneath is gone
   (11×11 χ=2: both BPs smooth at 0.018 while the exact map fills).
4. **Later, the repair:** truncate in a norm closer to the true one, for example with BP-gauged
   bonds, i.e. the χ×χ messages used as the environment of the gate (the idea of §11.6, set aside
   for now), or with loop corrections. The measure of item 1 would tell whether it helps.

## The philosophical part

Paolo's principle has been that the physical observable should drive the computation. A sharp
answer to "when does the classical estimate stop being trustworthy" turns the limit of the
computation into an observable too. It is also the point after which a measurement of n(v,t) on a
quantum device carries information that the classical simulation cannot supply. Beyond that
point the device is the reference, and before it the simulation can check the device. A
simulation that knows where its own validity ends is the honest bridge between the two.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
