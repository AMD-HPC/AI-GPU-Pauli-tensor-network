#!/usr/bin/env python3
"""Maps of the Pauli weight n(v,t) as distributions: size, histogram, CDF, distances.

Definitions (NOTES/NOTES_20261216_map_distance_letter.md):
  n[t, i, j]      probability that a string of the operator acts on site (i, j) at step t
  S(t)            = sum of n over the sites: the size of the operator (not 1)
  p_t(i, j)       = n[t, i, j] / S(t): the shape, a pdf over the sites
  F_t(i, j)       = sum of p_t over the rectangle from (0, 0) to (i, j): the 2D CDF on the
                    partial order "rectangle inside rectangle"
Distances between two shapes p, q with CDFs F, G:
  ks    largest |F - G|                       (Kolmogorov-Smirnov on the 2D CDF)
  ksL   the same on the 1D CDF by BFS levels i + j = L (the total order of FastCDL)
  cvm   sum of (F - G)^2 weighted by (p+q)/2  (Cramer-von Mises type)
  tv    half the sum of |p - q|               (total variation)
  hel   sqrt(1 - sum sqrt(p q))               (Hellinger)
  js    Jensen-Shannon divergence, base 2     (0 ... 1)
and for the sizes:  dS = S_1 - S_2.

Maps are read from the logs of the CppSim programs (lines "PAULI_NLOC <step> <n of every site>",
row by row). Usage:
  python3 nvt_maps.py LOG                 step-to-step distances of one run (t against t+1)
  python3 nvt_maps.py LOG_A LOG_B         distances between two runs at every common step
  python3 nvt_maps.py --self-test
Options: --shape NY,NX (default: read from the log header, or a square), --every K
"""
import argparse
import re
import sys
import numpy as np


# ── reading ──────────────────────────────────────────────────────────────────
def read_maps(path, shape=None):
    """returns (steps, n) with n[k] the map of steps[k], shape (ny, nx)."""
    steps, rows, hdr = [], [], None
    for line in open(path, errors="replace"):
        if hdr is None:
            m = re.search(r"(\d+)x(\d+) lattice", line)
            if m:
                hdr = (int(m.group(1)), int(m.group(2)))
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            steps.append(int(q[1])); rows.append(np.array(q[2:], float))
    if not rows:
        raise SystemExit(f"{path}: no PAULI_NLOC lines")
    nsites = len(rows[0])
    if shape is None:
        shape = hdr if hdr and hdr[0] * hdr[1] == nsites else None
    if shape is None:
        side = int(round(nsites ** 0.5))
        if side * side != nsites:
            raise SystemExit(f"{path}: {nsites} sites, give --shape NY,NX")
        shape = (side, side)
    n = np.array([r for r in rows if len(r) == nsites]).reshape(-1, *shape)
    return np.array(steps[:len(n)]), n


# ── the objects ──────────────────────────────────────────────────────────────
def size(n):
    """S = sum over the sites (last two axes)."""
    return n.sum(axis=(-2, -1))


def pdf(n):
    """the shape: n divided by its size."""
    return n / size(n)[..., None, None]


def cdf(p):
    """F(i, j) = sum of p over the rectangle from (0, 0) to (i, j)."""
    return p.cumsum(axis=-2).cumsum(axis=-1)


def cdf_levels(p):
    """A total order from the partial one, as in FastCDL (topological order): the sites of one
    BFS level from (0, 0), i + j = L, share a bin; G(L) = weight on the levels 0 ... L.
    A true 1D CDF: it never decreases."""
    ny, nx = p.shape[-2:]
    lev = (np.arange(ny)[:, None] + np.arange(nx)[None, :]).ravel()
    h = np.bincount(lev, weights=p.reshape(-1), minlength=ny + nx - 1)
    return h.cumsum()


# ── distances between two shapes ─────────────────────────────────────────────
def distances(p, q):
    F, G = cdf(p), cdf(q)
    d = {}
    diff = F - G
    d["ks"] = float(np.abs(diff).max())
    k = int(np.abs(diff).argmax()); d["ks_at"] = divmod(k, p.shape[-1])
    d["cvm"] = float((diff ** 2 * 0.5 * (p + q)).sum())
    gl = cdf_levels(p) - cdf_levels(q)
    d["ksL"] = float(np.abs(gl).max()); d["ksL_at"] = int(np.abs(gl).argmax())
    d["tv"] = float(0.5 * np.abs(p - q).sum())
    # clip: a map with entries of -1e-6 (contraction noise) made sqrt(p q) NaN, and max(0, NaN) = 0
    d["hel"] = float(np.sqrt(max(0.0, 1.0 - np.sqrt(np.clip(p * q, 0.0, None)).sum())))
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda a: np.where(a > 0, a * np.log2(a / m), 0.0).sum()
        d["js"] = float(0.5 * kl(p) + 0.5 * kl(q))
    return d


def ks_pvalue(D, n_samples, two_sample=True):
    """Probability, if the two distributions are the same (H0), of a Kolmogorov-Smirnov distance
    at least D with a budget of n_samples per map: the risk of calling them different when
    they are indistinguishable. Classical asymptotic law, Q(lam) = 2 sum_k (-1)^(k-1) exp(-2 k^2 lam^2),
    lam = sqrt(n_e) D, n_e = n/2 for two sampled maps, n for one sampled map against a model.
    Exact for a continuous 1D CDF; on the cautious side (p too large) for the level CDF, which
    has ties; only indicative for the 2D CDF on the rectangles."""
    ne = n_samples / 2.0 if two_sample else float(n_samples)
    lam = np.sqrt(ne) * D
    if lam < 0.2:
        return 1.0
    k = np.arange(1, 101)
    return float(min(1.0, max(0.0, 2.0 * ((-1.0) ** (k - 1) * np.exp(-2.0 * k * k * lam * lam)).sum())))


def ks_threshold(n_samples, alpha=0.05, two_sample=True):
    """smallest D with ks_pvalue <= alpha"""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ks_pvalue(mid, n_samples, two_sample) > alpha: lo = mid
        else: hi = mid
    return hi


FIELDS = ("ks", "ksL", "cvm", "tv", "hel", "js")


def header(extra):
    return "step  " + "  ".join(f"{f:>9s}" for f in FIELDS) + "   ks at (i,j)  ksL at level  " + extra


def row(t, d, extra):
    return (f"{t:4d}  " + "  ".join(f"{d[f]:9.5f}" for f in FIELDS)
            + f"   ({d['ks_at'][0]:2d},{d['ks_at'][1]:2d})      {d['ksL_at']:3d}           " + extra)


# ── self-test ────────────────────────────────────────────────────────────────
def self_test():
    rng = np.random.default_rng(0)
    a = rng.random((7, 9)); b = rng.random((7, 9))
    pa, pb = pdf(a), pdf(b)
    assert abs(pa.sum() - 1) < 1e-14 and abs(cdf(pa)[-1, -1] - 1) < 1e-14
    # CDF against the definition, rectangle by rectangle
    F = cdf(pa)
    for i in range(7):
        for j in range(9):
            assert abs(F[i, j] - pa[:i + 1, :j + 1].sum()) < 1e-14
    # non-decreasing along every chain of the partial order: in i at fixed j, and in j at fixed i
    assert (np.diff(F, axis=0) >= -1e-15).all() and (np.diff(F, axis=1) >= -1e-15).all()
    # ... but not along a BFS listing of the sites (level i + j): sites of a level are not ordered
    order = sorted(((i, j) for i in range(7) for j in range(9)), key=lambda x: (x[0] + x[1], x[0]))
    seq = np.array([F[i, j] for i, j in order])
    assert (np.diff(seq) < 0).any()
    # the KS distance is a maximum over the points, so it does not depend on how they are listed
    Fb = cdf(pb); rev = order[::-1]
    assert abs(max(abs(F[i, j] - Fb[i, j]) for i, j in order) - max(abs(F[i, j] - Fb[i, j]) for i, j in rev)) == 0
    G = cdf_levels(pa)
    assert (np.diff(G) >= -1e-15).all() and abs(G[-1] - 1) < 1e-14 and len(G) == 7 + 9 - 1
    assert abs(G[3] - sum(pa[i, j] for i in range(7) for j in range(9) if i + j <= 3)) < 1e-14
    # the classical critical values: Q(1.358) = 0.05, Q(1.628) = 0.01
    assert abs(ks_pvalue(1.358, 1.0, two_sample=False) - 0.05) < 1e-3 and abs(ks_pvalue(1.628, 1.0, two_sample=False) - 0.01) < 2e-4
    assert abs(ks_threshold(1e6, 0.05, two_sample=False) - 1.358e-3) < 2e-6
    d0 = distances(pa, pa)
    assert all(abs(d0[f]) < 1e-7 for f in FIELDS), d0      # (Hellinger is a square root of rounding)
    d = distances(pa, pb); d2 = distances(pb, pa)
    assert all(abs(d[f] - d2[f]) < 1e-14 for f in FIELDS)          # symmetric
    assert all(0 <= d[f] <= 1 + 1e-12 for f in FIELDS), d
    # two single sites: disjoint shapes, every distance at its largest value
    x = np.zeros((5, 5)); y = np.zeros((5, 5)); x[1, 1] = 1; y[3, 3] = 1
    d = distances(x, y)
    assert abs(d["ks"] - 1) < 1e-14 and abs(d["tv"] - 1) < 1e-14 and abs(d["hel"] - 1) < 1e-14 and abs(d["js"] - 1) < 1e-14 and abs(d["ksL"] - 1) < 1e-14
    # the size does not enter the shape
    assert all(abs(v) < 1e-7 for k, v in distances(pdf(3.0 * a), pa).items() if k in FIELDS)
    # a shift by one site: the CDF distance is small where the pdf distances are not
    g = np.zeros((21, 21)); g[10, 10] = 1.0
    from itertools import product
    w = np.zeros((21, 21))
    for i, j in product(range(21), range(21)):
        w[i, j] = np.exp(-((i - 10) ** 2 + (j - 10) ** 2) / 8.0)
    w2 = np.roll(w, 1, axis=1)
    d = distances(pdf(w), pdf(w2))
    print("self test passed. A Gaussian blob of width 2 shifted by one site: "
          + ", ".join(f"{f} {d[f]:.4f}" for f in FIELDS))


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--shape", default=None, help="NY,NX")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--samples", type=float, default=None,
                    help="budget of (effective) samples per map: adds the p-value of ks and of ksL")
    ap.add_argument("--one-sample", action="store_true",
                    help="with --samples: one sampled map against an exact model (default: both sampled)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    shape = tuple(int(x) for x in a.shape.split(",")) if a.shape else None
    def pv(d):
        if a.samples is None:
            return ""
        two = not a.one_sample
        return f"   p(ks) {ks_pvalue(d['ks'], a.samples, two):8.1e}  p(ksL) {ks_pvalue(d['ksL'], a.samples, two):8.1e}"
    if a.samples is not None:
        print(f"# budget {a.samples:.3g} samples per map, {'one sampled map against a model' if a.one_sample else 'both maps sampled'}: "
              f"a KS distance is significant at 5% above {ks_threshold(a.samples, 0.05, not a.one_sample):.5f}")
    if len(a.logs) == 1:
        steps, n = read_maps(a.logs[0], shape)
        S, p = size(n), pdf(n)
        print(f"# {a.logs[0]}: {len(steps)} steps, lattice {n.shape[1]}x{n.shape[2]}; step t against step t+1")
        print(header("S(t)    S(t+1)-S(t)"))
        for k in range(0, len(steps) - 1, a.every):
            d = distances(p[k], p[k + 1])
            print(row(steps[k], d, f"{S[k]:7.3f}  {S[k + 1] - S[k]:+8.4f}") + pv(d))
    elif len(a.logs) == 2:
        sa, na = read_maps(a.logs[0], shape); sb, nb = read_maps(a.logs[1], shape)
        common = sorted(set(sa) & set(sb))
        ia = {t: k for k, t in enumerate(sa)}; ib = {t: k for k, t in enumerate(sb)}
        pa, pb, Sa, Sb = pdf(na), pdf(nb), size(na), size(nb)
        print(f"# A = {a.logs[0]}\n# B = {a.logs[1]}\n# {len(common)} common steps; A against B at the same step")
        print(header("S_A      S_B      S_A-S_B"))
        for t in common[::a.every]:
            d = distances(pa[ia[t]], pb[ib[t]])
            print(row(t, d, f"{Sa[ia[t]]:7.3f}  {Sb[ib[t]]:7.3f}  {Sa[ia[t]] - Sb[ib[t]]:+8.4f}") + pv(d))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
