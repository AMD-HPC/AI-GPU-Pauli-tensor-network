#!/usr/bin/env python3
"""Time of the two belief propagations for n(v,t) on 21x21, like for like, from the TIME lines:
the chi BP (squared network, default) against the chi x chi BP (double layer, NV_FULL=1).
BP time = bp_il + profile (rounds and read-out). A slow step is one where the chi x chi BP needs
30 or more rounds beyond the 20 of warm-up.

Run from the repo root:  python3 scripts/summarize_bp_time.py
"""
import numpy as np

R = "logs/repro_fixed/normbp/"
CASES = [("one card, chi=20", "21x21_k1_chi20_c10_10_dump.log", "21x21_k1_chi20_c10_10_full.log"),
         ("three cards, chi=20", "21x21_k3_chi20_c10_10_ct.log", "21x21_k3_chi20_c10_10_full_clean.log"),
         ("three cards, chi=30", "21x21_k3_chi30_c10_10_ct.log", "21x21_k3_chi30_c10_10_full.log"),
         ("three cards, chi=40", "21x21_k3_chi40_c10_10_ct.log", "21x21_k3_chi40_c10_10_full.log")]


def read(fname):
    t, it = [], []
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("TIME "):
            g = lambda k: float(q[q.index(k) + 1])
            t.append((g("gates"), g("bp_il") + g("profile"), float(q[-1])))
        elif line.startswith("[bp_interleaved]"):
            it.append(int(line.split("iter=")[1].split()[0]))
    return np.array(t), np.array(it)


for name, fa, fb in CASES:
    A, _ = read(fa)
    B, it = read(fb)
    n = min(len(A), len(B))
    slow = it[:n] >= 30
    reg = ~slow
    a, b = np.median(A[:n, 1][reg]), np.median(B[:n, 1][reg])
    print(f"{name}: {n} steps compared, {int(slow.sum())} slow")
    print(f"   gates per step (median)        {np.median(A[:n, 0]):7.1f} s  {np.median(B[:n, 0]):7.1f} s")
    print(f"   BP per regular step (median)   {a:7.1f} s  {b:7.1f} s   x{b / a:.1f}")
    if slow.any():
        print(f"   BP per slow step               mean {B[:n, 1][slow].mean():.0f} s, longest {B[:n, 1][slow].max():.0f} s")
    print(f"   BP, all steps                  {A[:n, 1].sum():7.0f} s  {B[:n, 1].sum():7.0f} s   x{B[:n, 1].sum() / A[:n, 1].sum():.1f}"
          f"   (slow steps {B[:n, 1][slow].sum():.0f} s)")
    print(f"   whole run                      {A[:n, 2].sum():7.0f} s  {B[:n, 2].sum():7.0f} s   x{B[:n, 2].sum() / A[:n, 2].sum():.1f}"
          f"   (BP share {100 * A[:n, 1].sum() / A[:n, 2].sum():.0f}% -> {100 * B[:n, 1].sum() / B[:n, 2].sum():.0f}%)")
