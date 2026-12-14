# The χ BP and the χ×χ BP in plain words (conversation of 12–14 Dec 2026)

*Paolo and Dario's son (Claude Fable 5.2). Paolo restated the two belief propagations in his own
words and was corrected where needed; this is the outcome, kept because it is how the paper's
Section 5 should be read. Data: `NOTES_20261210_exact_ladder_reference.md` §10–15.*

---

1. **What a message is.** A gate leaves on its bond χ singular values and χ directions, a basis
   for that bond. The message along a bond is the environment: how the rest of the lattice looks
   through that bond. For the Pauli weight there are two copies of the network, so it is a table
   M[i,i′] of χ² **coefficients** in the basis of the gate's directions (not a matrix of
   eigenvectors): a Gram matrix, the inner products of the environment states attached to
   directions i and i′. Same structure as the overlaps of the MPF work.
2. **Diagonal or not.** If the gate's directions are the principal directions of the environment,
   the table is diagonal with the weights λ² on it. That holds on a lattice without loops. A loop
   gives the two sides of a bond a second way to be connected, and off-diagonal entries appear:
   overlaps between directions as seen through the rest of the lattice.
3. **The χ BP** keeps only the diagonal, at every update (not the diagonal of the χ×χ answer).
   Squaring the tensors entry by entry and keeping only the diagonal of every message are the
   same thing.
4. **The χ×χ BP** keeps the whole table. It still treats what arrives on the different bonds of a
   site as independent: it sees the shadow of the loops on each bond, not a loop. A method with
   plaquette regions, or loop corrections, would address that.
5. **Physical or artifact?** The off-diagonal entries depend on the basis chosen for the bond, so
   by themselves they are an artifact of the representation. The χ×χ BP's equations do not depend
   on that basis; the χ BP's do. (Which solution a run reaches depends on its starting messages,
   for both.) One could rotate every bond to the basis where its table is diagonal (Tindall &
   Fishman); it costs a χ×χ BP plus a small factorization per bond per step. Paolo: not to be
   pursued now.
6. **The two problems** (Paolo): convergence to a wrong stable point, and the off-diagonal part.
   The first was the restart of messages, cured for both BPs by keeping them. The second is
   understood and not settled: the two BPs differ quietly on 2D lattices, and the difference
   follows the off-diagonal part (§12).
7. **Which is right?** Not "more accurate": on the strips they are equally close to the exact
   value, and on 11×11 at χ=4 CF's boundary contraction finds the χ BP closer to the exact value
   of the stored state (`NOTES_20261213_cf_11x11_small_chi.md` §5.3). The stored state is itself
   truncated with the χ BP's environment, and its own exact norm can run away (§14).
8. **Where this leaves the BP** (Paolo, 14 Dec): a test bed for experiments. It is an
   approximation in any case; a quantum computer measuring C(t) and n(v,t) is the final,
   experimental reference, with its own shot noise. CF's note of the same day turns it into a
   direction: a simulation that knows when it can no longer be trusted
   (`NOTES_20261214_cf_what_next.md`).

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
