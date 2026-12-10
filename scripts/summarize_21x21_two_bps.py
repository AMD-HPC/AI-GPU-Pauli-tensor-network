#!/usr/bin/env python3
"""21x21 (and other one- or three-strip runs): the BP on the squared network against the BP on
the double layer (NV_FULL=1), from the logs. Per pair of runs: step of the jump (first change
of the mean of the map above 0.05), largest change in one step, range of the Bethe ln Z, the
steps where the matrix BP needs the most rounds, and the time of the BP and of the step.

Run from the repo root:  python3 scripts/summarize_21x21_two_bps.py [pairs ...]
A pair is squared.log:matrix.log (names under logs/repro_fixed/normbp/); defaults below.
"""
import os
import sys
import numpy as np

R = "logs/repro_fixed/normbp/"
PAIRS = [
    "21x21_k1_chi20_c10_10_dump.log:21x21_k1_chi20_c10_10_full.log",
    "21x21_k1_chi20_c10_10_dump.log:21x21_k1_chi20_c10_10_full_reset.log",
    "21x21_k3_chi20_c5_5_ct.log:21x21_k1_chi20_c5_5_full.log",
    "21x21_k3_chi20_c10_10_ct.log:21x21_k3_chi20_c10_10_full.log",
    "21x21_k3_chi30_c10_10_ct.log:21x21_k3_chi30_c10_10_full.log",
    "21x21_k3_chi40_c10_10_ct.log:21x21_k3_chi40_c10_10_full.log",
    "brick_21x21_chi20_c10_10.log:brick_21x21_chi20_c10_10_full.log",
]


def read(fname):
    d = dict(n={}, c={}, lnz=[], it=[], bp=[], tot=[])
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("PAULI_NLOC "):
            d["n"][int(q[1])] = np.array(q[2:], float)
        elif line.startswith("C_NL "):
            d["c"][int(q[1])] = float(q[2])
        elif line.startswith("NV_LNZ "):
            d["lnz"].append(float(q[1]))
        elif line.startswith("[bp_interleaved]"):
            d["it"].append(int(line.split("iter=")[1].split()[0]))
        elif line.startswith("TIME "):
            d["bp"].append(float(q[q.index("bp_il") + 1])); d["tot"].append(float(q[-1]))
    return d


def describe(d):
    t = sorted(d["n"])
    m = np.array([d["n"][k].mean() for k in t])
    ch = np.abs(np.diff(m))
    jump = next((t[i + 1] for i in range(len(ch)) if ch[i] > 0.05), None)
    return t, m, jump, ch.max()


def main():
    pairs = sys.argv[1:] or PAIRS
    for pair in pairs:
        fs, fm = pair.split(":")
        if not (os.path.exists(R + fs) and os.path.exists(R + fm)):
            print(f"-- {pair}: missing"); continue
        a, b = read(fs), read(fm)
        ta, ma, ja, ca = describe(a)
        tb, mb, jb, cb = describe(b)
        print(f"-- {fm}  ({len(tb)} steps; squared network: {fs}, {len(ta)} steps)")
        print(f"   squared network: jump at step {ja}, largest change {ca:.4f}")
        print(f"   double layer   : jump at step {jb}, largest change {cb:.4f}, "
              f"mean at steps 10/20/30/40/50/60: " + " ".join(f"{mb[k-1]:.4f}" for k in (10, 20, 30, 40, 50, 60) if k <= len(mb)))
        if b["lnz"]:
            k = len(b["lnz"]) // max(1, len(tb))        # lines per step (one per strip)
            z = np.array(b["lnz"][:k * len(tb)]).reshape(len(tb), k).sum(1) if k else np.array(b["lnz"])
            print(f"   Bethe ln Z ({k} strip value(s) summed): min {z.min():.3f} at step {tb[z.argmin()]}, "
                  f"max {z.max():.3f} at step {tb[z.argmax()]}")
        if b["it"]:
            it = np.array(b["it"][:len(tb)])
            slow = [f"{tb[i]}:{it[i]}" for i in np.argsort(-it)[:6]]
            print(f"   matrix BP rounds after the 20 of warm-up: median {int(np.median(it))}, most at steps " + " ".join(slow))
        n = min(len(a["bp"]), len(b["bp"]))
        if n:
            for k in (10, 20, 30, 40):
                if k <= n:
                    print(f"   step {k}: BP {a['bp'][k-1]:.1f} s -> {b['bp'][k-1]:.1f} s, whole step {a['tot'][k-1]:.1f} s -> {b['tot'][k-1]:.1f} s")
            print(f"   total over {n} steps: {sum(a['tot'][:n]):.0f} s -> {sum(b['tot'][:n]):.0f} s")
        both = [t for t in tb if t in a["c"] and t in b["c"]]
        if both:
            print(f"   largest |difference of C(t)| between the two runs: {max(abs(a['c'][t]-b['c'][t]) for t in both):.2e}")
        common = [t for t in tb if t in a["n"] and (ja is None or t < ja) and (jb is None or t < jb)]
        if common:
            print(f"   before any jump: largest difference at a site between the two maps "
                  f"{max(abs(a['n'][t]-b['n'][t]).max() for t in common):.3f} (steps 1-{common[-1]})")


if __name__ == "__main__":
    main()
