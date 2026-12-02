#!/usr/bin/env python3
"""Steady-state time per step against chi: 1GPU program, the split on one card with two
streams, and the split on two cards (11x11, gates + BP for C(t), mean of steps 26-40).

Usage (from the repo root):
  python3 -I scripts/plot_streams_vs_chi.py --out logs/repro_fixed/night_1201/streams_vs_chi.png
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, AQUA, GRAY = "#2a78d6", "#1baf7a", "#898781"


def steady_step(path):
    v = []
    for line in open(path):
        m = re.match(r"STEP (\d+)\b.*\bt ([\d.]+)\s*$", line)
        if m and int(m[1]) >= 26:
            v.append(float(m[2]))
    return sum(v) / len(v)


def steady_time(path):
    v = []
    for line in open(path):
        if line.startswith("TIME "):
            q = line.split()
            d = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
            if int(q[1]) >= 26:
                v.append(d["gates"] + d["ct_bp"])
    return sum(v) / len(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="logs/repro_fixed")
    ap.add_argument("--night", default="logs/repro_fixed/night_1201")
    ap.add_argument("--chi", type=int, nargs="+", default=[40, 50, 60])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    one = {c: steady_step(f"{a.dir}/1gpu_chi{c}_s40.log") for c in a.chi}
    oc = {c: steady_time(f"{a.night}/onecard_ct_chi{c}.log") for c in a.chi}
    tc = {c: steady_time(f"{a.night}/twocards_ct_chi{c}.log") for c in a.chi}

    fig, ax = plt.subplots(figsize=(8.6, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    series = ((one, GRAY, "s", (0, (1, 1.6)), "1GPU program (one chain)", None),
              (oc, BLUE, "o", "-", "split, one card, two streams", one),
              (tc, AQUA, "^", "-", "split, two cards", one))
    for d, col, mk, ls, name, ref in series:
        xs = sorted(d)
        ax.plot(xs, [d[x] for x in xs], color=col, linewidth=2, linestyle=ls, marker=mk, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.1)
        for x in xs:
            lab = f"{d[x]:.0f} s" + (f"  ({ref[x] / d[x]:.2f}×)" if ref else "")
            ax.annotate(lab, (x, d[x]), textcoords="offset points", xytext=(0, -15 if d is tc else 9),
                        ha="center", fontsize=8.5, color=INK2)
        ax.annotate(name, (xs[-1], d[xs[-1]]), textcoords="offset points", xytext=(12, 0), ha="left",
                    va="center", fontsize=10, color=INK2)
    ax.set_xticks(a.chi)
    ax.set_xlim(min(a.chi) - 4, max(a.chi) + 15)
    ax.set_ylim(0, None)
    ax.set_xlabel("χ", color=INK2, fontsize=10)
    ax.set_ylabel("seconds per step, gates + BP for C(t) (mean of steps 26–40)", color=INK2, fontsize=10)
    ax.set_title("11×11 lattice on MI100 cards: one chain, two streams on one card, two cards\n"
                 "In brackets: gain over the 1GPU program. C(t) identical in all runs",
                 color=INK, fontsize=12, loc="left", pad=10)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
