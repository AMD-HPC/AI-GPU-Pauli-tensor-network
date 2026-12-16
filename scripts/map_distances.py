#!/usr/bin/env python3
"""Distances between two maps n(v,t) on an NX x NY grid, as shape (a pdf over the sites) and size.
First measurement for NOTES_20261214_map_comparison_problem.md (CF, 15 Dec 2026). No p-values:
these are distances between two given maps (see the note for why the classical tables do not
apply).

For p = n / sum(n) (the shape) and S = sum(n) (the size):
  KS00   largest difference of the CDFs on rectangles from the corner (0,0)         (Paolo, FastCDL)
  KS4c   the same, largest over the four corners as anchors
  KSall  largest over every site taken as origin and its four quadrants (closed/open), i.e. the
         grid version of the Peacock / Fasano-Franceschini 2D statistic
  KSr    1D KS of the radial profile (Manhattan distance from the source)
  W1     earth mover's distance with the hop (Manhattan) metric, exact (min-cost flow on the grid)
  L1     sum_v |p1 - p2| (total variation x 2), for scale
  dS     relative size difference (S2 - S1) / S1
  maxdn  largest site difference of n itself

Usage:
  python3 scripts/map_distances.py --log A.log [--log2 B.log] --nx 21 --ny 21 --source 220
      --pairs "10:10,20:20"   (step of A : step of B; B defaults to A, for t against t+1)
      or --consecutive a-b   (A at t against A at t+1)
"""
import argparse

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def maps(path):
    out = {}
    for line in open(path, errors="replace"):
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            out[int(q[1])] = np.array(q[2:], float)
    return out


def cdf(p, flipx=False, flipy=False):
    q = p[::-1] if flipy else p
    q = q[:, ::-1] if flipx else q
    return q.cumsum(0).cumsum(1)


def ks_corners(p1, p2):
    d00 = np.abs(cdf(p1) - cdf(p2)).max()
    d4 = max(np.abs(cdf(p1, fx, fy) - cdf(p2, fx, fy)).max() for fx in (0, 1) for fy in (0, 1))
    return d00, d4


def ks_all_origins(p1, p2):
    """max over origins (i,j) and the four closed quadrants of |P1 - P2|, by 2D prefix sums"""
    d = p1 - p2
    best = 0.0
    for fx in (0, 1):
        for fy in (0, 1):
            best = max(best, np.abs(cdf(d, fx, fy)).max())
    # the four quadrants with an origin at every site are exactly the four corner-anchored
    # rectangles ending at that site; add the half-open variants (strictly beyond the origin)
    ny, nx = d.shape
    tot = d.sum()
    C = cdf(d)
    for i in range(ny):
        for j in range(nx):
            below_left = C[i, j]
            row_upto = C[i, nx - 1]          # rows 0..i, all columns
            col_upto = C[ny - 1, j]          # all rows, columns 0..j
            q = (below_left, row_upto - below_left, col_upto - below_left,
                 tot - row_upto - col_upto + below_left)
            best = max(best, max(abs(x) for x in q))
    return best


def ks_radial(p1, p2, src_rc):
    ny, nx = p1.shape
    r = np.add.outer(np.abs(np.arange(ny) - src_rc[0]), np.abs(np.arange(nx) - src_rc[1]))
    R = r.max() + 1
    h1 = np.bincount(r.ravel(), p1.ravel(), R).cumsum()
    h2 = np.bincount(r.ravel(), p2.ravel(), R).cumsum()
    return np.abs(h1 - h2).max()


def w1_grid(p1, p2):
    """exact W1 with the hop metric: min-cost flow on the grid graph (Beckmann form)"""
    ny, nx = p1.shape
    N = nx * ny
    edges = []
    for i in range(ny):
        for j in range(nx):
            v = i * nx + j
            if j + 1 < nx:
                edges.append((v, v + 1))
            if i + 1 < ny:
                edges.append((v, v + nx))
    E = len(edges)
    rows, cols, vals = [], [], []
    for k, (a, b) in enumerate(edges):           # flow f+ on a->b (col k), f- on b->a (col E+k)
        rows += [a, b, a, b]; cols += [k, k, E + k, E + k]; vals += [-1, 1, 1, -1]
    A = coo_matrix((vals, (rows, cols)), shape=(N, 2 * E)).tocsr()
    b = (p2 - p1).ravel()                         # inflow - outflow = p2 - p1
    res = linprog(np.ones(2 * E), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    return res.fun if res.status == 0 else float("nan")


def compare(n1, n2, nx, ny, src):
    a = n1.reshape(ny, nx); b = n2.reshape(ny, nx)
    S1, S2 = a.sum(), b.sum()
    p1, p2 = a / S1, b / S2
    k00, k4 = ks_corners(p1, p2)
    return dict(KS00=k00, KS4c=k4, KSall=ks_all_origins(p1, p2), KSr=ks_radial(p1, p2, divmod(src, nx)),
                W1=w1_grid(p1, p2), L1=np.abs(p1 - p2).sum(), dS=(S2 - S1) / S1,
                maxdn=np.abs(n1 - n2).max(), S1=S1, S2=S2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True); ap.add_argument("--log2", default=None)
    ap.add_argument("--nx", type=int, required=True); ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--source", type=int, required=True, help="0-based site of the source")
    ap.add_argument("--pairs", default=None); ap.add_argument("--consecutive", default=None)
    a = ap.parse_args()
    A = maps(a.log); B = maps(a.log2) if a.log2 else A
    if a.consecutive:
        s0, s1 = (int(x) for x in a.consecutive.split("-"))
        pairs = [(t, t + 1) for t in range(s0, s1)]
    else:
        pairs = [tuple(int(x) for x in p.split(":")) for p in a.pairs.split(",")]
    print(f"{'pair':>9} {'meanA':>7} {'meanB':>7} {'dS':>7} {'maxdn':>6} {'KS00':>6} {'KS4c':>6} {'KSall':>6} {'KSr':>6} {'L1':>6} {'W1':>6}")
    for s, t in pairs:
        if s not in A or t not in B:
            continue
        r = compare(A[s], B[t], a.nx, a.ny, a.source)
        print(f"{s:>4}:{t:<4} {A[s].mean():7.4f} {B[t].mean():7.4f} {r['dS']:+7.3f} {r['maxdn']:6.3f} "
              f"{r['KS00']:6.3f} {r['KS4c']:6.3f} {r['KSall']:6.3f} {r['KSr']:6.3f} {r['L1']:6.3f} {r['W1']:6.3f}",
              flush=True)


if __name__ == "__main__":
    main()
