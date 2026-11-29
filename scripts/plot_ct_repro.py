#!/usr/bin/env python3
"""C(t) of the reproduction runs: 1GPU (dots) and 2GPU (lines) for each chi.

Top:    sign-corrected C(t) = (-1)^t C(t), log scale. Positive (drawable on a log axis)
        only when C(t) has the right sign: odd steps negative, even steps positive.
        Steps with the wrong sign are listed on stdout and marked with a red x.
Bottom: |C_2GPU - C_1GPU| per step (1e-6 print resolution; zeros drawn at 5e-7).

Usage (from the repo root):
  python3 -I scripts/plot_ct_repro.py --dir logs/repro_fixed --chi 10 20 30 --out logs/repro_fixed/ct_repro.png
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RAMP = ["#9cc4f2", "#6aa4ea", "#3987e5", "#2a6fc4", "#1c5cab", "#13478a", "#0d366b"]  # one hue, light -> dark with chi
RED = "#d03b3b"
FLOOR = 5e-7


def load(path):
    d = {}
    if not os.path.exists(path):
        return d
    for line in open(path):
        m = re.match(r"STEP (\d+)\s+C_nl (\S+)", line)
        if m:
            d.setdefault(int(m[1]), float(m[2]))
        elif line.startswith("C_NL "):
            p = line.split()
            d[int(p[1])] = float(p[2])  # 2GPU: the combined value wins
    return d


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
    ap.add_argument("--dir", default="logs/repro_fixed")
    ap.add_argument("--chi", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.5, 8.2), facecolor=SURFACE, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.16))
    style(ax)
    style(bx)
    cols = RAMP[-len(a.chi):] if len(a.chi) <= len(RAMP) else RAMP
    ends = []
    for chi, col in zip(a.chi, cols):
        c1 = load(f"{a.dir}/1gpu_chi{chi}_s40.log")
        c2 = load(f"{a.dir}/2gpu_chi{chi}_s40.log")
        for name, c in (("1GPU", c1), ("2GPU", c2)):
            bad = [t for t in sorted(c) if (-1) ** t * c[t] <= 0]
            print(f"chi={chi} {name}: {len(c)} steps, wrong-sign steps: {bad if bad else 'none'}")
            ax.plot(bad, [abs(c[t]) for t in bad], linestyle="none", marker="x", color=RED, markersize=8, zorder=5)
        xs = sorted(c2)
        if xs:
            ax.plot(xs, [abs(c2[t]) for t in xs], color=col, linewidth=2, label=f"χ={chi}  2GPU ({len(xs)} steps)")
            ends.append([xs[-1], abs(c2[xs[-1]]), f"χ={chi}"])
        xs = sorted(c1)
        if xs:
            ax.plot(xs, [abs(c1[t]) for t in xs], linestyle="none", marker="o", markersize=4.5,
                    markerfacecolor=col, markeredgecolor=SURFACE, markeredgewidth=0.8,
                    label=f"χ={chi}  1GPU ({len(xs)} steps)")
        both = sorted(set(c1) & set(c2))
        if both:
            bx.plot(both, [max(abs(c2[t] - c1[t]), FLOOR) for t in both], color=col, linewidth=1.8,
                    marker="o", markersize=3.5, markeredgecolor=SURFACE, markeredgewidth=0.6, label=f"χ={chi}")
    ends.sort(key=lambda e: -e[1])
    for i in range(1, len(ends)):
        if ends[i][1] > ends[i - 1][1] / 1.09:
            ends[i][1] = ends[i - 1][1] / 1.09
    for x, y, label in ends:
        ax.text(x + 0.5, y, label, color=INK2, fontsize=9, va="center")

    ax.set_yscale("log")
    ax.set_ylabel("(−1)ᵗ C(t)   (positive = correct sign)", color=INK2, fontsize=10)
    ax.set_title("C(t) on the 11×11 lattice, fixed code: 2GPU (lines) on top of 1GPU (dots)",
                 color=INK, fontsize=12, loc="left", pad=10)
    if len(a.chi) <= 4:  # with more curves the direct labels at the line ends carry the identity
        leg = ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
        for t in leg.get_texts():
            t.set_color(INK2)

    bx.set_yscale("log")
    bx.set_xlim(0, 43.5)
    bx.set_ylim(3e-7, 5e-3)
    bx.set_xlabel("Trotter step", color=INK2, fontsize=10)
    bx.set_ylabel("|C 2GPU − C 1GPU|", color=INK2, fontsize=10)
    bx.set_title("Difference between 2GPU and 1GPU (printed to 1e-6; exact zeros drawn at 5e-7)",
                 color=INK, fontsize=11, loc="left")
    leg = bx.legend(frameon=False, fontsize=9, loc="upper left", ncol=len(a.chi))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
