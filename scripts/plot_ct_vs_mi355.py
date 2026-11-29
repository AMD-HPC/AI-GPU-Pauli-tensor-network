#!/usr/bin/env python3
"""|C(t)| of our runs (fixed code) next to the MI355 run.

MI355: Ising main, J=-1, h=-1, cutoff 1e-11, chi=100 (C(t) > 0).
Ours:  Pauli-sweep kick model, cutoff 1e-3 (C(t) alternates in sign; |C| is plotted).
Different programs and models: only the decay is compared.

Usage (from the repo root):
  python3 -I scripts/plot_ct_vs_mi355.py --out logs/repro_fixed/ct_vs_mi355.png \
      --ours "2GPU χ=10:logs/repro_fixed/2gpu_chi10_s40.log" \
             "2GPU χ=20:logs/repro_fixed/2gpu_chi20_s40.log"
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE = "#2a78d6"
ORANGES = ["#f3a37f", "#eb6834", "#b8461a", "#7c2c0c"]  # one hue, light -> dark with chi
STYLES = [(0, (1, 1.5)), (0, (5, 2)), (0, (8, 2, 2, 2)), "-"]


def mi355(path):
    d = {}
    for line in open(path):
        m = re.match(r"^(\d+)\s+(\d+)\s+(\d+)\s+([\d.eE+-]+)\s", line)
        if m and int(m[1]) >= 1:
            d[int(m[1])] = float(m[4])
    return d


def ours(path):
    d = {}
    for line in open(path):
        m = re.match(r"STEP (\d+)\s+C_nl (\S+)", line)
        if m:
            d[int(m[1])] = float(m[2])
        elif line.startswith("C_NL "):
            p = line.split()
            d[int(p[1])] = float(p[2])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mi355", default="logs/mi355x_20260519/11x11_chi100_n70_all.log")
    ap.add_argument("--ours", nargs="+", required=True, help='"label:path" in increasing chi (max 4)')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(9.5, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    m = mi355(a.mi355)
    xs = sorted(m)
    ax.plot(xs, [abs(m[k]) for k in xs], color=BLUE, linewidth=2.2, label="MI355, Ising model, χ=100")
    ax.annotate(f"MI355 χ=100\n(Ising, {xs[-1]} layers)", xy=(xs[-1], abs(m[xs[-1]])), xytext=(xs[-1] - 9.5, 0.0125),
                color=INK2, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))

    runs = [s.split(":", 1) for s in a.ours][:4]
    cols = ORANGES[-len(runs):] if len(runs) > 1 else [ORANGES[1]]
    stys = STYLES[-len(runs):]
    ends = []
    for (label, path), col, sty in zip(runs, cols, stys):
        d = ours(path)
        xs = sorted(d)
        ax.plot(xs, [abs(d[k]) for k in xs], color=col, linewidth=2, linestyle=sty,
                label=f"ours, kick model, {label} ({len(xs)} steps)")
        ends.append([xs[-1], abs(d[xs[-1]]), label])
    # direct labels at the line ends; push apart labels that would overlap
    ends.sort(key=lambda e: -e[1])
    for i in range(1, len(ends)):
        if ends[i][0] == ends[i - 1][0] and ends[i][1] > ends[i - 1][1] / 1.12:
            ends[i][1] = ends[i - 1][1] / 1.12
    for x, y, label in ends:
        ax.text(x + 0.4, y, label, color=INK2, fontsize=9, va="center")

    ax.set_yscale("log")
    ax.set_xlim(0, 44.5)
    ax.set_ylim(0.01, 1.1)
    ax.set_xlabel("Trotter step  (δt = 0.1)", color=INK2, fontsize=10)
    ax.set_ylabel("|C(t)|", color=INK2, fontsize=10)
    ax.set_title("|C(t)| on the 11×11 lattice: MI355 (Ising model) and our fixed code (kick model)\n"
                 "Different models, so the curves are not expected to coincide",
                 color=INK, fontsize=12, loc="left", pad=10)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
