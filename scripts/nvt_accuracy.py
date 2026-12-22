#!/usr/bin/env python3
"""Accuracy, not only distinguishability: distances from each BP map to a reference map of the
same stored tensors (boundary-MPS contraction, scripts/boundary_mps_nvt.py, BMPS lines), with the
definitions of scripts/nvt_maps.py (ks on the 2D CDF, ksL on the level CDF, tv, Hellinger, size).
CF, 21 Dec 2026, for papers/distances.

N* is the shot budget per map above which the BP map could be told apart from the reference by
the two-sample KS test at 5% (ks = 1.36 sqrt(2/n_e)): n_e = 2 (1.36/ks)^2, so N* = n_e / S with
independent sites, N* = n_e with one site per shot.

Usage:
  python3 scripts/nvt_accuracy.py --ref BMPS_MAPS --D 128 --steps 10,20 --bp A.log [--bp B.log ...]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvt_maps import read_maps, pdf, distances  # noqa: E402


def ref_maps(path, D, shape):
    out = {}
    for line in open(path):
        q = line.split()
        if q and q[0] == "BMPS" and int(q[3]) == D and q[4] == "R":
            # contraction noise can leave entries of -1e-6; clip, or sqrt(p q) in nvt_maps gives NaN
            out[int(q[1])] = np.clip(np.array(q[5:], float), 0.0, None).reshape(shape)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True); ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--steps", required=True); ap.add_argument("--bp", action="append", required=True)
    a = ap.parse_args()
    steps = [int(x) for x in a.steps.split(",")]
    bps = []
    for path in a.bp:
        st, n = read_maps(path)
        bps.append((os.path.basename(path), dict(zip(st.tolist(), n))))
    shape = next(iter(bps[0][1].values())).shape
    R = ref_maps(a.ref, a.D, shape)
    print(f"{'step':>4} {'map':<34} {'S':>6} {'dS/S':>7} {'ks':>7} {'ksL':>7} {'tv':>7} {'hel':>7} {'N* indep':>9} {'N* 1/shot':>9}")
    for t in steps:
        if t not in R:
            continue
        r = R[t]; Sr = r.sum()
        print(f"{t:4d} {'reference (D=%d)' % a.D:<34} {Sr:6.3f}")
        for name, m in bps:
            if t not in m:
                continue
            n = m[t]; S = n.sum()
            d = distances(pdf(r), pdf(n))
            ne = 2 * (1.36 / d["ks"]) ** 2 if d["ks"] > 0 else float("inf")
            print(f"{'':4} {name:<34} {S:6.3f} {(S - Sr) / Sr:+7.3f} {d['ks']:7.4f} {d['ksL']:7.4f} "
                  f"{d['tv']:7.4f} {d['hel']:7.4f} {ne / S:9.2e} {ne:9.2e}")


if __name__ == "__main__":
    main()
