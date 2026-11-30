#!/usr/bin/env python3
"""Gate time and BP time per step, 11x11 at chi=70: MI355 log and our 2GPU run.

Top:    seconds per step in the gates. The small labels give the smallest and largest
        bond dimension (chi min-max) at that step, for each run.
Bottom: seconds per step in the BP for C(t) (MI355: BP + C(t) product; ours: the
        center-aware BP across the cut, "ct_bp" on the TIME line).

MI355: Ising program, cutoff 1e-11 (logs/mi355x_20260519). Ours: kick model, cutoff 1e-3,
two MI100 with the 2GPU split; needs the TIME and CHISTAT lines (binaries from
2026-11-29 on).

Usage (from the repo root):
  python3 -I scripts/plot_gate_bp_mi355.py --ours logs/repro_fixed/2gpu_chi70_s40_final.log \
      --out logs/repro_fixed/gate_bp_mi355_chi70.png
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def mi355(path):
    """-> {layer: dict(cmin, cmax, gates, bp)}"""
    d = {}
    for line in open(path, errors="ignore"):
        m = re.match(r"^(\d+)\s+(\d+)\s+(\d+)\s+([\d.eE+-]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and int(m[1]) >= 1:
            d[int(m[1])] = dict(cmin=int(m[2]), cmax=int(m[3]), gates=float(m[6]) / 1e3,
                                bp=(float(m[7]) + float(m[8])) / 1e3)
    return d


def ours(path):
    """-> {step: dict(cmin, cmax, gates, bp)} from the TIME and CHISTAT lines"""
    T, C = {}, {}
    for line in open(path):
        if line.startswith("TIME "):
            q = line.split()
            T[int(q[1])] = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
        elif line.startswith("CHISTAT "):
            q = line.split()
            C[int(q[1])] = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
    return {t: dict(cmin=int(C[t]["min"]), cmax=int(C[t]["max"]), gates=T[t]["gates"], bp=T[t]["ct_bp"])  # the C(t) product itself is inside "measure" (small)
            for t in T if t in C}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mi355", default="logs/mi355x_20260519/11x11_chi070_n70.log")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--chi", type=int, default=70)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    A, B = mi355(a.mi355), ours(a.ours)
    last = max(max(B), 40)
    A = {t: v for t, v in A.items() if t <= last}

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.5, 8.6), facecolor=SURFACE, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.45, 1], hspace=0.16))
    style(ax)
    style(bx)
    series = ((A, BLUE, "MI355 (Ising, cutoff 1e-11)", "s"), (B, ORANGE, "two MI100, 2GPU split (kick, cutoff 1e-3)", "o"))
    for d, col, name, mk in series:
        xs = sorted(d)
        for axis, key in ((ax, "gates"), (bx, "bp")):
            axis.plot(xs, [d[t][key] for t in xs], color=col, linewidth=2, marker=mk, markersize=4.5,
                      markeredgecolor=SURFACE, markeredgewidth=0.8)
    # chi min-max labels on the gate panel, every 5 steps: above the higher curve, below the lower one
    for t in range(5, last + 1, 5):
        pts = [(d[t]["gates"], d) for d in (A, B) if t in d]
        if not pts:
            continue
        top = max(p[0] for p in pts)
        for g, d in pts:
            dy = 11 if (g == top or len(pts) == 1) else -16
            ax.annotate(f"{d[t]['cmin']}–{d[t]['cmax']}", (t, g), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=8.5, color=INK2)
    # direct series labels at the right end of each curve
    ta, tb = max(A), max(B)
    for axis, key in ((ax, "gates"), (bx, "bp")):
        axis.annotate("MI355", (ta, A[ta][key]), textcoords="offset points", xytext=(9, 3), ha="left",
                      va="center", fontsize=10, color=INK2)
        axis.annotate("two MI100 (2GPU)", (tb, B[tb][key]), textcoords="offset points", xytext=(9, -3), ha="left",
                      va="center", fontsize=10, color=INK2)

    ax.set_ylabel("gates, seconds per step", color=INK2, fontsize=10)
    ax.set_ylim(0, None)
    ax.set_title(f"11×11 lattice, χ={a.chi}: time per step in the gates (top) and in the BP for C(t) (bottom)\n"
                 "MI355: Ising model, cutoff 1e-11.  Two MI100: kick model, cutoff 1e-3.  "
                 "Labels: smallest–largest bond dimension",
                 color=INK, fontsize=11.5, loc="left", pad=12)
    bx.set_ylabel("BP + C(t) product, seconds per step", color=INK2, fontsize=10)
    bx.set_xlabel("Trotter step", color=INK2, fontsize=10)
    bx.set_ylim(0, None)
    bx.set_xlim(0, last + 9)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out, "| ours steps:", len(B), "| MI355 layers:", len(A))


if __name__ == "__main__":
    main()
