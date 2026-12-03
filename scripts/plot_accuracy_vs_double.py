#!/usr/bin/env python3
"""Distance of the FP32 runs from the double-precision reference, step by step (11x11, 1GPU).

Top:    |C(t) - C_double(t)|.   Bottom: largest |ln(n_loc / n_loc_double)| over sites with n_loc > 1e-3.

Usage (from the repo root):
  python3 -I scripts/plot_accuracy_vs_double.py --chi 40 --out logs/repro_fixed/stage_a5/accuracy_vs_double_chi40.png
"""
import argparse
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GRAY, BLUE, AQUA = "#898781", "#2a78d6", "#1baf7a"
R = "logs/repro_fixed/"


def read(path):
    C, N = {}, {}
    for line in open(path):
        m = re.match(r"STEP (\d+)\s+C_nl (\S+)", line)
        if m:
            C[int(m[1])] = float(m[2])
        elif line.startswith("PAULI_NLOC "):
            q = line.split()
            N[int(q[1])] = [float(x) for x in q[2:]]
    return C, N


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chi", type=int, default=40)
    ap.add_argument("--gold", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = a.chi
    gold = read(a.gold or f"{R}stage_ab/A2_1gpu_f64_gesvd_chi{c}.log")
    runs = [("campaign setting: gesvd, Householder (FP32)", f"{R}1gpu_chi{c}_s40.log", GRAY, "s", (0, (4, 2)), -9),
            ("mixed-precision SVD, Householder QR", f"{R}stage_ab/A1_1gpu_gram64_chi{c}.log", BLUE, "o", "-", 9),
            ("mixed-precision SVD and QR", f"{R}stage_a5/1gpu_gram64_chol64_chi{c}.log", AQUA, "^", "-", 0)]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.6, 8.0), facecolor=SURFACE, sharex=True, gridspec_kw=dict(hspace=0.14))
    for z in (ax, bx):
        z.set_facecolor(SURFACE)
        for s in ("top", "right"):
            z.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            z.spines[s].set_color(AXIS)
        z.tick_params(colors=MUTED, labelsize=9)
        z.grid(True, which="major", color=GRID, linewidth=0.8)
        z.set_axisbelow(True)
        z.set_yscale("log")
    ends_c, ends_n = [], []
    for name, path, col, mk, ls, dy in runs:
        C, N = read(path)
        xs = [t for t in sorted(C) if t in gold[0]]
        dc = [max(abs(C[t] - gold[0][t]), 5e-7) for t in xs]
        dn = [max([abs(math.log(x / y)) for x, y in zip(N[t], gold[1][t]) if x > 1e-3 and y > 1e-3] + [1e-7]) for t in xs]
        ax.plot(xs, dc, color=col, linewidth=2, linestyle=ls, marker=mk, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8)
        bx.plot(xs, dn, color=col, linewidth=2, linestyle=ls, marker=mk, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8)
        ends_c.append([xs[-1], dc[-1], name]); ends_n.append([xs[-1], dn[-1], name])
    # direct labels at the line ends, pushed apart when the lines end close together (log axis)
    for z, ends in ((ax, ends_c), (bx, ends_n)):
        ends.sort(key=lambda e: -e[1])
        for k in range(1, len(ends)):
            if ends[k][1] > ends[k - 1][1] / 1.9:
                ends[k][1] = ends[k - 1][1] / 1.9
        for x, y, name in ends:
            z.text(x + 1.0, y, name, color=INK2, fontsize=9.5, va="center")
    ax.set_xlim(0, 62)
    ax.set_ylabel("|C(t) − C(t) in double precision|", color=INK2, fontsize=10)
    bx.set_ylabel("largest |ln(n / n in double precision)| over sites", color=INK2, fontsize=10)
    bx.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_title(f"11×11, χ={c}: how far each single-precision run is from the double-precision run\n"
                 "C(t) is printed to 1e-6; exact agreement is drawn at 5e-7",
                 color=INK, fontsize=12, loc="left", pad=10)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
