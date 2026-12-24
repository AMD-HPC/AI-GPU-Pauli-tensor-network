#!/usr/bin/env python3
"""Is the frontier of the wave an invariant? (CF, 23 Dec 2026, Paolo's question)

For each run, the arrival time of the wave at each site: T_eps(v) = the first step at which
n(v,t) > eps (CLAUDE.md: eps_th = 1e-4; 1e-3 and 1e-2 for comparison). The arrival maps are compared
across bond dimensions and between the two BPs (chi BP = *_chi_keep, chi x chi BP = *_full), and set
against how much the bulk moves between the same runs (the size S(t) = sum_v n(v,t)).

Optionally (--ref), the classification "n > eps" at fixed steps is compared with the exact
contraction of the stored tensors (BMPS lines, D=128).

Usage (repo root):
  python3 scripts/frontier_invariance.py --anchor LABEL=LOG --run LABEL=LOG [--run ...] \
      [--eps 1e-4,1e-3,1e-2] [--tmax 40] [--ref LABEL=BMPSFILE ...]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_strip_nvt import program_maps  # noqa: E402


def arrival(maps, eps, tmax):
    steps = sorted(t for t in maps if t <= tmax)
    n = np.array([maps[t] for t in steps])            # [steps, sites]
    T = np.full(n.shape[1], np.inf)
    for k, t in enumerate(steps):
        new = (n[k] > eps) & np.isinf(T)
        T[new] = t
    return T


def size(maps, tmax):
    return {t: maps[t].sum() for t in maps if t <= tmax}


def ref_maps(path, D=128):
    out = {}
    for line in open(path):
        q = line.split()
        if q and q[0] == "BMPS" and int(q[3]) == D and q[4] == "R":
            out[int(q[1])] = np.clip(np.array(q[5:], float), 0, None)
    return out


def compare(Ta, Tb):
    both = np.isfinite(Ta) & np.isfinite(Tb)
    only = np.isfinite(Ta) ^ np.isfinite(Tb)
    d = np.abs(Ta[both] - Tb[both])
    return {"arrived": int(both.sum()), "one_only": int(only.sum()),
            "same": float((d == 0).mean()) if d.size else 1.0,
            "within1": float((d <= 1).mean()) if d.size else 1.0,
            "maxdT": float(d.max()) if d.size else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[], help="LABEL1,LABEL2: compare these two as well")
    ap.add_argument("--eps", default="1e-4,1e-3,1e-2")
    ap.add_argument("--tmax", type=int, default=40)
    ap.add_argument("--ref", action="append", default=[])
    a = ap.parse_args()
    runs = {}
    for s in [a.anchor] + a.run:
        k, v = s.split("=", 1)
        runs[k] = program_maps(v)
    anchor = a.anchor.split("=", 1)[0]
    eps_list = [float(x) for x in a.eps.split(",")]
    tmax = a.tmax
    Sa = size(runs[anchor], tmax)

    print(f"anchor: {anchor}; steps 1..{tmax}; sites {len(runs[anchor][1])}")
    print("against the anchor: arrival time T_eps(v) = first step with n > eps, and the size S(t)")
    hdr = "run".ljust(16) + "".join(f"| eps={e:g}: same  within1  max|dT|  one-only " for e in eps_list) + "| S: max |dS/S| over steps"
    print(hdr)
    def row(lab, other):
        out = lab.ljust(16)
        for e in eps_list:
            c = compare(arrival(runs[other], e, tmax), arrival(runs[lab], e, tmax))
            out += f"|   {c['same']:5.2f}   {c['within1']:5.2f}   {c['maxdT']:5.0f}   {c['one_only']:5d}     "
        So = size(runs[other], tmax); Sl = size(runs[lab], tmax)
        common = [t for t in So if t in Sl]
        dS = max(abs(Sl[t] / So[t] - 1) for t in common)
        out += f"|   {dS:6.3f}"
        return out
    for lab in runs:
        if lab != anchor:
            print(row(lab, anchor))
    if a.pair:
        print("\npairs (second against first):")
        print(hdr)
        for p in a.pair:
            x, y = p.split(",")
            print(row(y, x).replace(y.ljust(16), f"{y} vs {x}".ljust(16)[:16]))
    if a.ref:
        print("\nagainst the exact contraction of the same tensors (D=128): sites classified differently by n > eps")
        for s in a.ref:
            lab, path = s.split("=", 1)
            R = ref_maps(path)
            for t in sorted(R):
                if t not in runs[lab]:
                    continue
                n, r = runs[lab][t], R[t]
                msg = "  ".join(f"eps={e:g}: {int(((n > e) != (r > e)).sum())}/{n.size}" for e in eps_list)
                print(f"  {lab:14s} step {t:3d}: {msg}   (bulk: |dS/S| {abs(n.sum() / r.sum() - 1):.3f})")


if __name__ == "__main__":
    main()
