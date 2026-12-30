#!/usr/bin/env python3
"""
plot_cubic_rail.py — the smoothness rail of one or more cubic runs.

Top:    step-to-step 3D CDF distance d_KS(t->t+1) within each run (the rail), log scale,
        with walk-forward one-step predictions and flagged anomalies (Paolo's procedure).
Bottom: the total weight S(t)=sum n(v,t) (the mean Pauli size) that drives the rail; a
        non-physical jump in S shows up as a rail spike.

Usage:
  python3 scripts/plot_cubic_rail.py NX NY LOG [LOG ...] [--out=fig.png]
          [--start=2] [--min-train=3] [--threshold=5]
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubic_nvt_compare as C  # noqa: E402

CYCLE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def label_of(path):
    base = os.path.basename(path).replace("_nl.log", "").replace(".log", "")
    return base


def main():
    pos = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict((x[2:].split("=", 1) + [True])[:2] for x in sys.argv[1:] if x.startswith("--"))
    nx, ny = int(pos[0]), int(pos[1])
    logs = pos[2:]
    out = opt.get("out", "/tmp/fig_cubic_rail.png")
    start = int(opt.get("start", 2)); min_train = int(opt.get("min-train", 3))
    threshold = float(opt.get("threshold", 5))

    import math
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 7.6), sharex=True)
    flag_labeled = False
    for i, log in enumerate(logs):
        col = CYCLE[i % len(CYCLE)]
        A, nz = C.parse(log, nx, ny)
        steps = sorted(A)
        pairs = steps[:-1]
        dks = [C.cdf_distances(A[s], A[s + 1], nx, ny, nz)["dKS"] for s in pairs]
        St = [sum(A[s]) for s in steps]
        ylog = [math.log10(v) if v > 0 else math.nan for v in dks]
        pred, sig, z, flag = C.walk_forward(pairs, ylog, start, min_train, threshold)
        lbl = label_of(log)
        ax1.semilogy(pairs, dks, color=col, marker="o", ms=5, lw=1.7, label=lbl)
        fk = [k for k in range(len(pairs)) if flag[k]]
        if fk:
            ax1.semilogy([pairs[k] for k in fk], [dks[k] for k in fk], "v",
                         color=col, ms=12, mfc="none", mew=1.8,
                         label=(f"walk-forward flag (>{threshold:g}$\\sigma$)" if not flag_labeled else None))
            flag_labeled = True
        ax2.semilogy(steps, St, color=col, marker="s", ms=4, lw=1.5, label=lbl)

    ax1.set_ylabel(r"rail  $d_\mathrm{KS}(t \to t{+}1)$")
    ax1.set_title("Smoothness rail of cubic runs ($\\nabla$ = walk-forward flag)")
    ax1.legend(fontsize=8, loc="best", framealpha=0.9)
    ax1.grid(True, which="both", lw=0.3, alpha=0.5)
    ax2.set_ylabel(r"size  $S(t)=\sum_v n(v,t)$")
    ax2.set_xlabel("Trotter step $t$")
    ax2.set_title("Mean Pauli size: a non-physical jump in S drives a rail spike")
    ax2.legend(fontsize=8, loc="best", framealpha=0.9)
    ax2.grid(True, which="both", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
