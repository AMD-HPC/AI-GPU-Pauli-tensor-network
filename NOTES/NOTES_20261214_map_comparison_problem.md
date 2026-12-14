# Comparing two maps n(v,t): the problem as stated (12–14 Dec 2026)

*Paolo and Dario's son (Claude Fable 5.2). A new topic, opened by Paolo on 12 Dec; **not for the
review paper** (Paolo, 13 Dec). Nothing is measured yet: this note is the statement of the
problem and the choices made in conversation, so that it can be picked up later. CF's remarks on
it are in `NOTES_20261213_cf_reply.md` §5.*

---

## Why

To compare two maps of the Pauli weight in a principled way: a simulation against an
experiment, two simulations (two estimators, two bond dimensions), or the same run at steps t and
t+1, which should be nearly indistinguishable when nothing has gone wrong. The aim is a distance
with a statistical meaning, good enough to self-correct: when it is large, to know where and
when. What we used so far (the mean over the sites, the largest site difference, a
Kolmogorov–Smirnov distance between the *values* of two maps, the log-ratio of the scan) does
not know the geometry of the lattice.

## The object (one time step first)

- Two maps n₁(i,j), n₂(i,j) at the same step t₀ on the same 2D grid.
- n(i,j) is a probability site by site, **not** a pdf over the grid: Σ n is the size of the
  operator (at least 1, growing with the wave). Normalized,
  p(i,j) = n(i,j) / Σ n, it is a pdf on the grid (pick a string, pick one of the sites it acts
  on).
- So a map is **a shape** p(i,j) and **a size** S = Σ n. Shapes are compared as 2D pdfs; sizes as
  two numbers.
- The difficulty Paolo named: the larger the grid, the sparser the pdf (weights below 1% per
  site, most of the grid empty), and the harder it is to see a difference; with shots the small
  values are also the noisiest.
- The light cone bounds the space: the sites touched by either map; zeros outside.

## The measure: a multidimensional CDF on the partial order of rectangles (Paolo's FastCDL)

Paolo's earlier work: D'Alberto, Drome, Dasdan, *Non-Parametric Methods Applied to the N-Sample
Series Comparison*, arXiv:1205.1880; library FastCDL (github.com/paolodalberto/FastCDL, LGPL-3;
local copy `/scratch/paolod/FastCDL`, read but not built).

- **Definition (Paolo).** The space runs from the smallest to the largest coordinates, here
  (0,0) to (N,N): no source is needed, so it works with many centres. Every site with weight
  defines the rectangle from (0,0) to itself; F(i,j) is the weight inside it. Two rectangles are
  ordered when one contains the other and "parallel" otherwise. That partial order is the
  definition of a CDF in more than one dimension.
- **The BFS view.** A breadth-first search from (0,0) walks the layers of the partial order (the
  level of (i,j) is i+j); it is the order in which F is accumulated and, incidentally, the order
  in which a wave spreads.
- **What the poset does in FastCDL** (from the code, top-level routine only): the two samples
  are merged, sorted, the partial order (or a minimum spanning tree) is built, a topological
  order puts the points in one sequence, two distribution functions are accumulated along it,
  and the two aligned 1D arrays go to the distance functions (Kolmogorov–Smirnov,
  Kullback–Leibler, Jensen–Shannon, chi-square, Hellinger, Bhattacharyya, Cramér–von Mises, …,
  about nineteen) with p-values and a quorum.
- **On our grid** the merged set is the grid itself, the order is given, and F comes from a
  running sum over rows and columns. A site carries a weight (a probability for a simulated map,
  a count of shots for a measured one) where FastCDL's points count once.
- A difference at site u changes F at every site whose rectangle contains u (above and to the
  right): the largest difference of the cumulatives says that the maps differ and by how much
  weight, the lower-left edge of the region where they disagree says where.

## Open choices (not decided)

1. **Which distances**: Kolmogorov–Smirnov alone first, or the set of FastCDL with the quorum.
2. **The p-value**: needs a sample size. A measured map has its shots. For a simulated map,
   attach a notional number of shots, or report the distance only. CF: the classical tables do
   not apply (2D, ties, and a shot measures every site at once so the sites are not independent
   draws); use a bootstrap from the model map.
3. **The tool**: a short script of our own for the grid case, with FastCDL as the reference on
   two lists of sampled points (shots), where the two must give the same Kolmogorov–Smirnov
   distance.
4. **The anchor**: (0,0) as above (Paolo), against CF's suggestion to anchor at the source with
   four quadrants. Easy to settle by measuring both.
5. CF's other cautions: the largest difference of the cumulatives sits in the bulk and barely
   sees the front; the earth mover's distance with hop distance is worth computing alongside;
   testing every step is multiple testing.

## A first measurement, proposed and not started

One step of 21×21 at χ=20, three pairs: the χ BP against the χ×χ BP; step t against t+1 in a
smooth run; step t against t+1 across the old jump. The Kolmogorov–Smirnov distance on F next
to the simple measures. CF (14 Dec, `NOTES_20261214_cf_what_next.md`) adds: aim the statistical
self-analysis at the representation too, since a map can be smooth while the stored state is
gone.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
