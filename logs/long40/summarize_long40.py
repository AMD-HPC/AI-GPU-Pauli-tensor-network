#!/usr/bin/env python3
"""Per-cycle summary of the 40-cycle chi=40 validation (1GPU vs 2GPU).

Reads the CSV written by analyze_2gpu_bias.py --state NLOC and the two logs.
Run from the repo root:  python3 -I logs/long40/summarize_long40.py [dir]   (default logs/long40/)
"""
import collections
import csv
import re
import statistics as st

import sys

D = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else "logs/long40/"
rows = list(csv.DictReader(open(D + "nloc_1gpu_vs_2gpu.csv")))
by = collections.defaultdict(list)
for x in rows:
    by[int(x["t"])].append(x)


def fmean(path):
    d = {}
    for line in open(path):
        if line.startswith("FMEAN "):
            p = line.split()
            d[int(p[1])] = {p[i]: float(p[i + 1]) for i in range(2, len(p), 2)}
    return d


a = fmean(D + "1gpu_chi40_s40.log")
b = fmean(D + "2gpu_chi40_s40.log")

c1 = {}
for line in open(D + "1gpu_chi40_s40.log"):
    m = re.match(r"STEP (\d+)\s+C_nl (\S+).*bp (\d+)/(\S+)", line)
    if m:
        c1[int(m[1])] = (float(m[2]), int(m[3]), float(m[4]))

c2, ct, il, cur = {}, {}, {}, 0
for line in open(D + "2gpu_chi40_s40.log"):
    m = re.match(r"STEP (\d+)", line)
    if m:
        cur = int(m[1])
    if line.startswith("C_NL "):
        c2[int(line.split()[1])] = float(line.split()[2])
    m = re.match(r"\[ct_bp\] iter=(\d+)\s+delta=(\S+)", line)
    if m:
        ct[cur] = (int(m[1]), float(m[2]))
    m = re.match(r"\[bp_interleaved\] iter=(\d+)\s+delta=(\S+)", line)
    if m:
        il[cur] = (int(m[1]), float(m[2]))

print(" t | med gpu0  med cut   med gpu1 | resid   | max|L| n>1e-3 @site | max|L| all | Sf rel.diff |"
      "   C 1GPU     C 2GPU      dC   | 1GPU bp    ct_bp     norm-il")
worst_big = worst_all = worst_med = worst_res = worst_dc = 0.0
for t in sorted(by):
    R = by[t]
    med = {}
    for side in ("gpu0", "cut", "gpu1"):
        v = [float(x["r"]) for x in R if x["side"] == side]
        med[side] = st.median(v) if v else float("nan")
    resid = st.pstdev([float(x["r"]) - med[x["side"]] for x in R])
    big = [(abs(float(x["r"])), x) for x in R if float(x["n1"]) > 1e-3]
    mb, w = max(big, key=lambda z: z[0])
    ma = max(abs(float(x["r"])) for x in R)
    s1 = 121 * a[t]["all"]
    s2 = 66 * b[t]["gpu0"] + 55 * b[t]["gpu1"]
    dc = c2[t] - c1[t][0]
    worst_big = max(worst_big, mb)
    worst_all = max(worst_all, ma)
    worst_med = max(worst_med, max(abs(v) for v in med.values()))
    worst_res = max(worst_res, resid)
    worst_dc = max(worst_dc, abs(dc))
    print(f"{t:2d} | {med['gpu0']:+.1e} {med['cut']:+.1e} {med['gpu1']:+.1e} | {resid:.1e} | "
          f"{mb:.1e} @({w['row']},{w['col']})".ljust(72)
          + f"| {ma:.1e}    | {(s2 - s1) / s1:+.1e}    | {c1[t][0]:+.6f} {c2[t]:+.6f} {dc:+.1e} | "
          f"{c1[t][1]:3d}/{c1[t][2]:.0e} {ct[t][0]:3d}/{ct[t][1]:.0e} {il[t][0]:3d}/{il[t][1]:.0e}")
print()
print(f"over 40 cycles: max |per-side median| {worst_med:.2e}   max resid {worst_res:.2e}   "
      f"max|L| where n_loc>1e-3 {worst_big:.2e}   max|L| all sites {worst_all:.2e}   max |dC| {worst_dc:.2e}")

# Consistency bound (NOTES_20261129_ct_nloc_bound.md): n_loc(center) >= C(t)^2 and
# sum_v n_loc >= 1. CENTER is the PAULI_NLOC index of site (5,5) on the 11x11 lattice.
CENTER = 60


def nloc_center_and_sum(path):
    d = {}
    for line in open(path):
        if line.startswith("PAULI_NLOC "):
            p = line.split()
            v = [float(x) for x in p[2:]]
            d[int(p[1])] = (v[CENTER], sum(v))
    return d


for name, path, c in (("1GPU", D + "1gpu_chi40_s40.log", {t: v[0] for t, v in c1.items()}),
                      ("2GPU", D + "2gpu_chi40_s40.log", c2)):
    nl = nloc_center_and_sum(path)
    ts = sorted(set(nl) & set(c))
    if not ts:
        continue
    tw = min(ts, key=lambda t: nl[t][0] - c[t] ** 2)
    print(f"bound {name}: min over t of n_loc(center) - C^2 = {nl[tw][0] - c[tw] ** 2:+.4f} at t={tw}"
          f"   min over t of sum_v n_loc = {min(nl[t][1] for t in ts):.3f}")

