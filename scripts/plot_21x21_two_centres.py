#!/usr/bin/env python3
"""21x21 lattice, two mirror-image centres (5,5) and (15,15): C(t) of the pair and n(v,t) maps.

Run from the repo root:
    python3 scripts/plot_21x21_two_centres.py [--chi 40] [--layout k3] [--steps 3,6,9,12,16,20,28,38] [out.png]
Reads logs/repro_fixed/kstrip/21x21_{layout}_chi{chi}_ab.log; if the single-centre logs
(..._a.log, ..._b.log) exist, C_a·C_b is drawn with C_ab.
n(v,t) here is n_loc: the non-identity share of the local weight at each site (PAULI_NLOC).
Steps whose norm BP did not converge are not offered as maps by default.
"""
import argparse
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R = "logs/repro_fixed/kstrip/"
N = 21
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#b9d3f2", "#6fa5e6", "#2a78d6", "#134a8e", "#0a2a55"])


def read(path):
    C, n, it, T = {}, {}, {}, {}
    k = 0
    for line in open(path):
        q = line.split()
        if line.startswith("C_NL "):
            C[int(q[1])] = float(q[2])
        elif line.startswith("PAULI_NLOC "):
            n[int(q[1])] = [float(x) for x in q[2:]]
        elif line.startswith("[bp_interleaved]"):
            k += 1
            m = re.search(r"iter=(\d+)\s+delta=(\S+)", line)
            it[k] = (int(m[1]), float(m[2]))
        elif line.startswith("TIME "):
            T[int(q[1])] = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
    return C, n, it, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi", type=int, default=40)
    ap.add_argument("--layout", default="k3")
    ap.add_argument("--steps", default="3,6,9,12,16,20,28,38")
    ap.add_argument("out", nargs="?", default=None)
    a = ap.parse_args()
    base = f"{R}21x21_{a.layout}_chi{a.chi}"
    C, n, it, T = read(base + "_ab.log")
    # first step where the mean of the map jumps: from there the norm BP solution is not unique
    jump = next((s for s in sorted(n) if s > 1 and abs(sum(n[s]) - sum(n[s - 1])) / len(n[s]) > 0.05), None)
    steps = [int(s) for s in a.steps.split(",") if int(s) in n]
    out = a.out or f"{R}21x21_two_centres_chi{a.chi}_{a.layout}.png"

    fig = plt.figure(figsize=(13.5, 9.6), facecolor=SURFACE)
    gs = fig.add_gridspec(3, len(steps) // 2 + len(steps) % 2, height_ratios=[1.15, 1, 1], hspace=0.32, wspace=0.08)
    half = gs.ncols // 2
    axt = fig.add_subplot(gs[0, :half])
    ax = fig.add_subplot(gs[0, half:])
    for x in (axt, ax):
        x.set_facecolor(SURFACE)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            x.spines[s].set_color(AXIS)
        x.tick_params(colors=MUTED, labelsize=9)
        x.grid(True, color=GRID, linewidth=0.8)
        x.set_axisbelow(True)
    # time of every step, by phase
    ts = sorted(T)
    series = [("gates", "gates", BLUE), ("bp_il", "BP for n(v,t)", ORANGE), ("ct_bp", "BP for C(t)", "#1baf7a")]
    for key, name, col in series:
        axt.plot(ts, [T[s][key] for s in ts], color=col, linewidth=2)
    axt.plot(ts, [T[s]["total"] for s in ts], color=INK, linewidth=1.4, linestyle=(0, (4, 2)))
    axt.set_xlim(0.5, max(ts) * 1.28)
    axt.set_ylim(0, None)
    # end labels, pushed apart when two curves end close together
    labels = sorted([[T[ts[-1]][key], name] for key, name, _ in series] + [[T[ts[-1]]["total"], "whole step"]])
    gap = 0.06 * axt.get_ylim()[1]
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < gap:
            labels[i][0] = labels[i - 1][0] + gap
    for y, name in labels:
        axt.text(ts[-1] + 0.5, y, name, color=INK2, fontsize=9, va="center")
    axt.set_xlabel("step", color=INK2, fontsize=10)
    axt.set_ylabel("seconds per step", color=INK2, fontsize=10)
    st = sorted(C)
    ax.plot(st, [abs(C[s]) for s in st], color=BLUE, linewidth=2, label="C_ab(t): both centres")
    if os.path.exists(base + "_a.log") and os.path.exists(base + "_b.log"):
        Ca, Cb = read(base + "_a.log")[0], read(base + "_b.log")[0]
        ss = [s for s in st if s in Ca and s in Cb]
        if ss:
            ax.plot(ss, [abs(Ca[s] * Cb[s]) for s in ss], color=ORANGE, linestyle="none", marker="o", markersize=4.5,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label="C_a(t)·C_b(t): each centre alone")
    if jump:
        for x in (axt, ax):
            x.axvline(jump, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
        axt.text(jump - 0.5, axt.get_ylim()[1] * 0.97, f"from step {jump}: BP for n(v,t)\nhas several solutions", color=MUTED,
                 fontsize=8, ha="right", va="top")
    ax.set_yscale("log")
    ax.set_xlim(0.5, max(st) + 0.5)
    ax.set_xlabel("step", color=INK2, fontsize=10)
    ax.set_ylabel("|C(t)|", color=INK2, fontsize=10)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK2)

    ncol = gs.ncols
    im = None
    for k, s in enumerate(steps):
        axm = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        grid = [n[s][r * N:(r + 1) * N] for r in range(N)]
        im = axm.imshow(grid, cmap=SEQ, vmin=0.0, vmax=1.0, origin="upper", interpolation="nearest")
        axm.plot([5, 15], [5, 15], linestyle="none", marker="+", color=ORANGE, markersize=7, markeredgewidth=1.4)
        axm.set_xticks([]); axm.set_yticks([])
        for sp in axm.spines.values():
            sp.set_color(AXIS)
        late = jump is not None and s >= jump
        axm.set_title(f"step {s}" + ("  (not unique)" if late else ""), color=MUTED if late else INK2, fontsize=10)
    cb = fig.colorbar(im, ax=fig.axes[1:], fraction=0.018, pad=0.015)
    cb.set_label("n(v,t): non-identity share of the local weight", color=INK2, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_edgecolor(AXIS)
    cards = {"k3": "three cards (rows 0–7, 7–13, 13–20)", "k2": "two cards (rows 0–11, 11–20)"}.get(a.layout, a.layout)
    fig.suptitle(f"21×21 lattice (441 qubits), two sources at (5,5) and (15,15), χ = {a.chi}, {cards}\n"
                 f"Top: time of every step by phase, and autocorrelation of the pair ({max(st)} steps). "
                 "Below: n(v,t) maps; crosses mark the two sources",
                 color=INK, fontsize=12, x=0.07, ha="left", y=0.98)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
