#!/usr/bin/env python3
"""Qualitative comparison of the MI355 11x11 run with our 1GPU/2GPU wave runs.

The MI355 log comes from the Ising main (J=-1, h=-1, cutoff 1e-11, chi=100); our runs
are the Pauli-sweep kick model (cutoff 1e-3). Different programs and models: only the
shape of the wave, the decay of |C(t)| and the wall time are compared.

Rows 1-2: n(v,t) maps at selected steps, log colour scale. Ours: PAULI_NLOC (per-site
          ratio). MI355: logged share x 121 sites (equal to the per-site ratio when the
          gauge is canonical; the MI355 log reports norm = 1.000000).
Row 3:    |C(t)| per step (left) and seconds per step (right).

Usage (from the repo root):
  python3 -I scripts/plot_mi355_vs_ours.py --ours2 logs/repro_fixed/2gpu_chi60_s40.log \
      --ours1 logs/repro_fixed/1gpu_chi60_s40.log --out logs/repro_fixed/mi355_vs_ours.png
"""
import argparse
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SEQ.set_bad("#f0efec")
NX = NY = 11
FLOOR = 1e-4 * NX * NY  # MI355 prints the share with 4 decimals; x121 sites


def parse_mi355(path):
    """-> {layer: (C, seconds, chi_min, chi_max)}, {layer: NY x NX grid}"""
    info, grids = {}, {}
    lines = open(path).read().splitlines()
    i, cur = 0, None
    while i < len(lines):
        m = re.match(r"^(\d+)\s+(\d+)\s+(\d+)\s+([\d.eE+-]+)\s+([\d.]+)\s", lines[i])
        if m:
            cur = int(m[1])
            info[cur] = (float(m[4]), float(m[5]), int(m[2]), int(m[3]))
        elif "n(r,t)" in lines[i] and cur is not None:
            g = []
            for k in range(1, NY + 1):
                if i + k >= len(lines):
                    break  # log ends inside a grid (run was cut off)
                try:
                    g.append([float(x) for x in lines[i + k].split()])
                except ValueError:
                    break
            if len(g) == NY and all(len(r) == NX for r in g):
                # share of the total weight -> per-site weight (exact when every f_v = 1)
                grids[cur] = [[v * NX * NY for v in row] for row in g]
            i += NY
        i += 1
    return info, grids


def parse_ours(path):
    """-> {step: C}, {step: seconds}, {step: NY x NX grid of PAULI_NLOC}, chi_max"""
    C, T, G, chi = {}, {}, {}, 0
    for line in open(path):
        m = re.match(r"STEP (\d+)\b", line)
        if m:
            s = int(m[1])
            t = re.search(r"\bt ([\d.]+)\s*$", line)
            c = re.search(r"C_nl ([+-][\d.]+)", line)
            k = re.search(r"\bchi (\d+)\b", line)
            if t:
                T[s] = float(t[1])
            if c:
                C[s] = float(c[1])
            if k:
                chi = max(chi, int(k[1]))
        elif line.startswith("C_NL "):
            p = line.split()
            C[int(p[1])] = float(p[2])
        elif line.startswith("PAULI_NLOC "):
            p = line.split()
            v = [float(x) for x in p[2:]]
            if len(v) == NX * NY:
                G[int(p[1])] = [v[r * NX:(r + 1) * NX] for r in range(NY)]
    return C, T, G, chi


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_map(ax, grid, norm, title):
    data = [[(v if v >= FLOOR else float("nan")) for v in row] for row in grid]
    im = ax.imshow(data, cmap=SEQ, norm=norm, origin="upper")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.set_title(title, color=INK2, fontsize=9, pad=4)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mi355", default="logs/mi355x_20260519/11x11_chi100_n70_all.log")
    ap.add_argument("--ours2", required=True, help="our 2GPU log (maps, C(t), time)")
    ap.add_argument("--ours1", default=None, help="our 1GPU log (time and C(t) only)")
    ap.add_argument("--steps", type=int, nargs="+", default=[2, 6, 11, 17, 25, 33])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mi, mg = parse_mi355(a.mi355)
    C2, T2, G2, chi2 = parse_ours(a.ours2)
    C1, T1, _, chi1 = parse_ours(a.ours1) if a.ours1 else ({}, {}, {}, 0)
    steps = [s for s in a.steps if s in mg and s in G2]

    vmax = max(max(max(r) for r in mg[s]) for s in steps)
    vmax = max(vmax, max(max(max(r) for r in G2[s]) for s in steps))
    norm = LogNorm(vmin=FLOOR, vmax=vmax)

    n = len(steps)
    fig = plt.figure(figsize=(2.05 * n + 1.2, 10.2), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2 * n, height_ratios=[1, 1, 1.25], hspace=0.38, wspace=0.25)

    im = None
    for k, s in enumerate(steps):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        im = draw_map(ax, mg[s], norm, f"step {s}  (t = {s * 0.1:.1f})")
        if k == 0:
            ax.set_ylabel(f"MI355\nIsing, χ=100", color=INK2, fontsize=10)
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        draw_map(ax, G2[s], norm, f"step {s}")
        if k == 0:
            ax.set_ylabel(f"ours, 2GPU\nkick model, χ={chi2}", color=INK2, fontsize=10)
    cax = fig.add_axes([0.915, 0.47, 0.012, 0.40])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("n(v,t): non-identity weight at the site", color=INK2, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_edgecolor(AXIS)
    fig.text(0.125, 0.905, "Operator weight n(v,t) on the 11×11 lattice: diamond, reflection at the edges, scrambling"
             f"   (sites below {FLOOR:.3f} left blank)", color=INK, fontsize=12, ha="left")

    # |C(t)|
    ax = fig.add_subplot(gs[2, :n])
    style(ax)
    xs = sorted(k for k in mi if k >= 1)
    ax.plot(xs, [abs(mi[k][0]) for k in xs], color=BLUE, linewidth=2, label="MI355 (Ising, χ=100)")
    xs = sorted(C2)
    ax.plot(xs, [abs(C2[k]) for k in xs], color=ORANGE, linewidth=2, linestyle=(0, (5, 2)),
            label=f"ours 2GPU (kick model, χ={chi2})")
    if C1:
        xs = sorted(C1)
        ax.plot(xs, [abs(C1[k]) for k in xs], linestyle="none", marker="o", markersize=4,
                markerfacecolor=AQUA, markeredgecolor=SURFACE, markeredgewidth=0.8,
                label=f"ours 1GPU (kick model, χ={chi1})")
    ax.set_yscale("log")
    ax.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_ylabel("|C(t)|", color=INK2, fontsize=10)
    ax.set_title("|C(t)| decays smoothly in both (different models)", color=INK, fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK2)

    # seconds per step
    ax = fig.add_subplot(gs[2, n:])
    style(ax)
    xs = sorted(k for k in mi if k >= 1)
    ax.plot(xs, [mi[k][1] for k in xs], color=BLUE, linewidth=2, label="MI355, χ=100")
    xs = sorted(T2)
    ax.plot(xs, [T2[k] for k in xs], color=ORANGE, linewidth=2, linestyle=(0, (5, 2)), label=f"ours 2GPU, χ={chi2}")
    if T1:
        xs = sorted(T1)
        ax.plot(xs, [T1[k] for k in xs], color=AQUA, linewidth=2, linestyle=(0, (1, 1.5)), label=f"ours 1GPU, χ={chi1}")
    ax.set_yscale("log")
    ax.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_ylabel("seconds per step", color=INK2, fontsize=10)
    ax.set_title("Wall time per step (ours: gates + BP, measurement excluded)", color=INK, fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK2)

    fig.savefig(a.out, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    tot = lambda d: sum(d.values()) / 3600.0
    print(f"wrote {a.out}")
    print(f"MI355: {len(mi) - 1} layers, {tot({k: v[1] for k, v in mi.items() if k >= 1}):.1f} h (sum of per-layer total)")
    print(f"ours 2GPU chi={chi2}: {len(T2)} steps, {tot(T2):.2f} h (sum of STEP t)")
    if T1:
        print(f"ours 1GPU chi={chi1}: {len(T1)} steps, {tot(T1):.2f} h (sum of STEP t)")


if __name__ == "__main__":
    main()
