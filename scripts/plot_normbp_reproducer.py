#!/usr/bin/env python3
"""One source at (5,5) on the 21x21 lattice, n(v,t) only: the norm BP leaves its first solution.

Run from the repo root:  python3 scripts/plot_normbp_reproducer.py [out.png]
Logs: logs/repro_fixed/normbp/21x21_k3_chi{20,30}_a_nvt.log (three strips, 60 steps).
Top: rounds of the norm BP at every step, and the mean of the n(v,t) map.
Below: maps just before and after the first jump, and later.
"""
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R = "logs/repro_fixed/normbp/"
N = 21
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COL = {20: "#2a78d6", 30: "#eb6834"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#b9d3f2", "#6fa5e6", "#2a78d6", "#134a8e", "#0a2a55"])
MAPS = {20: [20, 27, 28, 60], 30: [30, 44, 45, 60]}


def read(chi):
    n, it, k = {}, {}, 0
    for line in open(f"{R}21x21_k3_chi{chi}_a_nvt.log"):
        q = line.split()
        if line.startswith("PAULI_NLOC "):
            n[int(q[1])] = [float(x) for x in q[2:]]
        elif line.startswith("[bp_interleaved]"):
            k += 1
            it[k] = int(re.search(r"iter=(\d+)", line)[1])
    return n, it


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
    out = sys.argv[1] if len(sys.argv) > 1 else R + "21x21_one_source_norm_bp.png"
    data = {chi: read(chi) for chi in (20, 30)}
    fig = plt.figure(figsize=(13.5, 10.4), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1, 1], hspace=0.32, wspace=0.08)
    a1, a2 = fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2:])
    style(a1); style(a2)
    for chi, (n, it) in data.items():
        st = sorted(it)
        a1.plot(st, [it[s] for s in st], color=COL[chi], linewidth=2)
        a1.text(st[-1] + 0.8, it[st[-1]] * (1.12 if chi == 30 else 0.88), f"χ = {chi}", color=INK2, fontsize=9, va="center")
        sn = sorted(n)
        a2.plot(sn, [sum(n[s]) / len(n[s]) for s in sn], color=COL[chi], linewidth=2)
        a2.text(sn[-1] + 0.8, sum(n[sn[-1]]) / len(n[sn[-1]]), f"χ = {chi}", color=INK2, fontsize=9, va="center")
    a1.set_yscale("log")
    a1.set_yticks([10, 20, 50, 100, 200]); a1.set_yticklabels(["10", "20", "50", "100", "200"])
    a1.minorticks_off()
    a1.axhline(200, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    a1.text(1, 185, "limit: 200 rounds", color=MUTED, fontsize=8, va="top")
    a1.set_xlim(0.5, 67); a2.set_xlim(0.5, 67)
    a1.set_xlabel("step", color=INK2, fontsize=10); a2.set_xlabel("step", color=INK2, fontsize=10)
    a1.set_ylabel("rounds of the BP for n(v,t)", color=INK2, fontsize=10)
    a2.set_ylabel("mean of the n(v,t) map", color=INK2, fontsize=10)
    a2.yaxis.set_label_position("right"); a2.yaxis.tick_right()
    a2.spines["right"].set_visible(True); a2.spines["right"].set_color(AXIS); a2.spines["left"].set_visible(False)
    im = None
    maps_axes = []
    for row, chi in enumerate((20, 30)):
        n = data[chi][0]
        for k, s in enumerate(MAPS[chi]):
            ax = fig.add_subplot(gs[1 + row, k])
            im = ax.imshow([n[s][r * N:(r + 1) * N] for r in range(N)], cmap=SEQ, vmin=0, vmax=1, origin="upper",
                           interpolation="nearest")
            ax.plot([5], [5], linestyle="none", marker="+", color="#eb6834", markersize=7, markeredgewidth=1.4)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(AXIS)
            ax.set_title(f"χ = {chi}, step {s}", color=INK2, fontsize=10)
            maps_axes.append(ax)
    cb = fig.colorbar(im, ax=maps_axes, fraction=0.018, pad=0.015)
    cb.set_label("n(v,t): non-identity share of the local weight", color=INK2, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_edgecolor(AXIS)
    fig.suptitle("21×21 lattice, ONE source at (5,5), three cards, n(v,t) only, 60 steps\n"
                 "The BP for n(v,t) leaves its first solution: the map jumps in one step while the state changes smoothly",
                 color=INK, fontsize=12, x=0.07, ha="left", y=0.975)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
