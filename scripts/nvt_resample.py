#!/usr/bin/env python3
"""Resampling test for the distances of nvt_maps.py (synthetic shots, model-based).

We have no shots, only maps n(v).  Two models of a measurement with N shots:

  indep : every site is hit independently, k_v ~ Binomial(N, n_v); measured map k/N.
          (the assumption behind "effective samples = shots x S")
  one   : one site per shot, k ~ Multinomial(N, p), p = n/S.
          (N samples of the shape, no assumption: the pessimistic end)

Null hypothesis (same distribution): two measurements drawn from the pooled map (A+B)/2.
Alternative: one measurement from A, one from B.

For each distance (ks, ksL, tv, hel on the pdf, and Hellinger on the 2D and level CDF as in
FastCDL: helF, helFL) it prints
  - the exact distance between the two maps,
  - the 95% point of the null distribution, next to the classical KS value,
  - the power: how often a measured pair (A,B) exceeds that 95% point,
  - the p-value of the median measured distance.

  python3 nvt_resample.py A.log B.log --step 3 --shape 16,32 --samples 1e6 [--reps 2000]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvt_maps as m  # noqa: E402

KEYS = ("ks", "ksL", "tv", "hel", "helF", "helFL")


def measure(rng, n, N, model):
    """One synthetic measurement of the map n with N shots; returns the shape."""
    if model == "indep":
        k = rng.binomial(N, np.clip(n, 0.0, 1.0))
    else:
        k = rng.multinomial(N, (n / n.sum()).ravel()).reshape(n.shape)
    s = k.sum()
    return k / s if s > 0 else np.full(n.shape, 1.0 / n.size)


def dist(p, q):
    d = m.distances(p, q)
    # FastCDL applies Hellinger to the distribution function: sum (sqrt F - sqrt G)^2,
    # here on the 2D CDF (helF) and on the level CDF (helFL)
    h = lambda F, G: float(((np.sqrt(np.clip(F, 0, None)) - np.sqrt(np.clip(G, 0, None))) ** 2).sum())
    d["helF"] = h(m.cdf(p), m.cdf(q))
    d["helFL"] = h(m.cdf_levels(p), m.cdf_levels(q))
    return [d[k] for k in KEYS]


def run(nA, nB, N, reps, model, rng):
    pool = 0.5 * (nA + nB)
    null = np.array([dist(measure(rng, pool, N, model), measure(rng, pool, N, model))
                     for _ in range(reps)])
    alt = np.array([dist(measure(rng, nA, N, model), measure(rng, nB, N, model))
                    for _ in range(reps)])
    return null, alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--samples", type=float, nargs="+", default=[1e6])
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    shape = tuple(int(x) for x in a.shape.split(","))
    ta, A = m.read_maps(a.a, shape)
    tb, B = m.read_maps(a.b, shape)
    nA = A[list(ta).index(a.step)]
    nB = B[list(tb).index(a.step)]
    S = 0.5 * (nA.sum() + nB.sum())
    exact = dist(m.pdf(nA), m.pdf(nB))
    rng = np.random.default_rng(a.seed)
    print(f"# step {a.step}  S = {S:.3f}  exact distances: " +
          "  ".join(f"{k} {v:.2e}" for k, v in zip(KEYS, exact)))
    for N in a.samples:
        N = int(N)
        for model in ("indep", "one"):
            ne = N * S if model == "indep" else N          # effective samples per map
            classical = 1.358 * np.sqrt(2.0 / ne)           # two-sample KS, 5%
            null, alt = run(nA, nB, N, a.reps, model, rng)
            q95 = np.quantile(null, 0.95, axis=0)
            print(f"\n## N = {N:.0e} shots per map, model {model}"
                  f"  (classical KS 5% value {classical:.2e})")
            print("dist   null median   null 95%   95%/classical   measured median   power   p(median)")
            for j, k in enumerate(KEYS):
                med = np.median(alt[:, j])
                power = np.mean(alt[:, j] > q95[j])
                p = np.mean(null[:, j] >= med)
                ratio = f"{q95[j] / classical:8.2f}" if k in ("ks", "ksL") else "       -"
                print(f"{k:5s}  {np.median(null[:, j]):.2e}      {q95[j]:.2e}   {ratio}"
                      f"        {med:.2e}          {power:5.2f}   {p:.3f}")


if __name__ == "__main__":
    main()
