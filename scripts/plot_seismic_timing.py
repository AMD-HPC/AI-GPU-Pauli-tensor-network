#!/usr/bin/env python3
"""32x32 seismic scan: time of one run (36 sources, 3 steps) against the bond dimension,
by layout, light-cone allocation and SVD/QR routines.

Run from the repo root:  python3 scripts/plot_seismic_timing.py [out.png]
Logs: logs/repro_fixed/seismic_32x32_split/timing/{k1,k2,k3}_{lc,full}_{lib,mix}_chi{10,20,30,40}.log
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/seismic_32x32_split/timing/"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GRAY, BLUE, AQUA, ORANGE = "#898781", "#2a78d6", "#1baf7a", "#eb6834"
CHIS = [10, 20, 30, 40]
# key, label, colour, marker, dashed (library routines)
SERIES = [("k3_full_lib", "three cards, no light cone, library SVD and QR", ORANGE, "D", True),
          ("k1_lc_lib", "one card, light cone, library SVD and QR", GRAY, "s", True),
          ("k2_lc_lib", "two cards, light cone, library SVD and QR", BLUE, "o", True),
          ("k3_lc_lib", "three cards, light cone, library SVD and QR", AQUA, "^", True),
          ("k3_full_mix", "three cards, no light cone, mixed precision", ORANGE, "D", False),
          ("k1_lc_mix", "one card, light cone, mixed precision", GRAY, "s", False),
          ("k2_lc_mix", "two cards, light cone, mixed precision", BLUE, "o", False),
          ("k3_lc_mix", "three cards, light cone, mixed precision", AQUA, "^", False)]
EARLIER = (30, 125.0)   # earlier hand-written program, from the notes (8.3 min for four runs)


def run_time(path):
    if not os.path.exists(path):
        return None
    t = [float(line.split()[-1]) for line in open(path, errors="replace") if line.startswith("TIME ")]
    return sum(t) if len(t) == 3 else None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "logs/repro_fixed/seismic_32x32_split/seismic_time_by_layout.png"
    fig, ax = plt.subplots(figsize=(10.4, 6.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_yscale("log")
    ends = []
    for key, label, col, mk, dashed in SERIES:
        pts = [(c, run_time(f"{R}{key}_chi{c}.log")) for c in CHIS]
        pts = [(c, t) for c, t in pts if t is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=col, linewidth=2, linestyle=(0, (4, 2)) if dashed else "-", marker=mk, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=0.8)
        ends.append([ys[-1], f"{label}: {ys[-1]:.0f} s", xs[-1]])
    ax.plot([EARLIER[0]], [EARLIER[1]], linestyle="none", marker="*", markersize=13, color=INK,
            markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.annotate(f"earlier program, three cards: about {EARLIER[1]:.0f} s", EARLIER, textcoords="offset points",
                xytext=(9, 4), color=INK2, fontsize=9, va="center")
    # labels at the right end, pushed apart on the log axis
    ends.sort(key=lambda e: -e[0])
    ypos = [e[0] for e in ends]
    for k in range(1, len(ypos)):
        if ypos[k] > ypos[k - 1] / 1.13:
            ypos[k] = ypos[k - 1] / 1.13
    for (y, text, x), yp in zip(ends, ypos):
        ax.annotate(text, (x, yp), textcoords="offset points", xytext=(9, 0), color=INK2, fontsize=9, va="center")
    ax.set_xticks(CHIS)
    ax.set_xlim(8, 68)
    ax.set_yticks([5, 7, 10, 15, 20, 30, 50, 70, 100, 150])
    ax.set_yticklabels(["5", "7", "10", "15", "20", "30", "50", "70", "100", "150"])
    ax.minorticks_off()
    ax.set_xlabel("χ", color=INK2, fontsize=10)
    ax.set_ylabel("seconds for one run (36 sources, 3 steps)", color=INK2, fontsize=10)
    ax.spines["bottom"].set_bounds(8, 42)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
