#!/usr/bin/env python3
"""One card, two streams: time per step of the 11x11 split run four ways (chi=50).

  1GPU program            : the unsplit lattice, one chain of gates
  split, one card, serial : both halves on one card, default stream (control)
  split, one card, 2 streams : both halves on one card, one stream per half
  split, two cards        : one half per card (the 2GPU run)

Time = gates + per-half BP ("t" on the STEP line; gates + bp_diag on the TIME line).

Usage (from the repo root):
  python3 -I scripts/plot_onecard_streams.py --out logs/repro_fixed/onecard/onecard_streams_chi50.png
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"


def step_t(path):
    d = {}
    for line in open(path):
        m = re.match(r"STEP (\d+)\b.*\bt ([\d.]+)\s*$", line)
        if m:
            d[int(m[1])] = float(m[2])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="logs/repro_fixed")
    ap.add_argument("--chi", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--onecard", default=None, help="log of the one-card two-stream run")
    ap.add_argument("--twocards", default=None, help="log of the two-card run")
    ap.add_argument("--serial", default=None, help="log of the one-card serial run ('none' to leave it out)")
    ap.add_argument("--ylabel", default="seconds per step (gates + per-half BP)")
    a = ap.parse_args()
    c = a.chi
    runs = [("1GPU program (one chain)", step_t(f"{a.dir}/1gpu_chi{c}_s40.log"), GRAY, "s", (0, (1, 1.6)))]
    if a.serial != "none":
        runs.append(("split, one card, serial", step_t(a.serial or f"{a.dir}/onecard/onecard_serial_chi{c}.log"), ORANGE, "D", (0, (5, 2))))
    runs.append(("split, one card, two streams", step_t(a.onecard or f"{a.dir}/onecard/onecard_2streams_chi{c}.log"), BLUE, "o", "-"))
    runs.append(("split, two cards", step_t(a.twocards or f"{a.dir}/2gpu_chi{c}_s40.log"), AQUA, "^", "-"))
    last = max(max(d) for n, d, *_ in runs if "one card" in n)

    fig, ax = plt.subplots(figsize=(9.6, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ends = []
    for name, d, col, mk, ls in runs:
        xs = [t for t in sorted(d) if t <= last]
        ax.plot(xs, [d[t] for t in xs], color=col, linewidth=2, linestyle=ls, marker=mk, markersize=5.5,
                markeredgecolor=SURFACE, markeredgewidth=0.9)
        ends.append([xs[-1], d[xs[-1]], f"{name}: {d[xs[-1]]:.0f} s"])
    ends.sort(key=lambda e: -e[1])
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for i in range(1, len(ends)):
        if ends[i - 1][1] - ends[i][1] < 0.055 * span:
            ends[i][1] = ends[i - 1][1] - 0.055 * span
    for x, y, label in ends:
        ax.text(x + 0.3, y, label, color=INK2, fontsize=9.5, va="center")

    ax.set_xlim(0, last + 6.2)
    ax.set_xticks(range(0, last + 1, 2))
    ax.set_ylim(0, None)
    ax.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_ylabel(a.ylabel, color=INK2, fontsize=10)
    ax.set_title(f"11×11, χ={c}, one MI100 per card: streams give most of the two-card gain\n"
                 + ("Same lattice split in two halves, on two streams of one card and on two cards"
                  if a.serial == "none" else
                  "Same lattice split in two halves, run serially, on two streams of one card, and on two cards"),
                 color=INK, fontsize=12, loc="left", pad=10)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out, "last step", last)


if __name__ == "__main__":
    main()
