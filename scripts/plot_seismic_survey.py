#!/usr/bin/env python3
"""32x32 seismic survey: the 64 bonds on the lattice, coloured by the rank of the true bond,
for the two errors (ZZ rotation removed; both angles x 0.8).

Run from the repo root:  python3 scripts/plot_seismic_survey.py [out.png]
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "logs/repro_fixed/seismic_32x32_split/"
N = 32
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"rank 1": "#2a78d6", "rank 2": "#eda100", "rank 3 to 6": "#eb6834", "no signal": "#0b0b0b"}
PANELS = [("ZZ rotation removed, XX+YY angle × 0.8", "survey_k3_chi30_mixed/summary.txt"),
          ("Both angles × 0.8 (coupling weaker by 20%)", "survey_k3_chi30_scaled/summary.txt")]


def read(path):
    out = {}
    for line in open(R + path):
        q = line.split()
        if line.startswith("#") or len(q) < 6 or q[1] != "NL":
            continue
        r = int(q[2])
        out[int(q[0])] = "rank 1" if r == 1 else "rank 2" if r == 2 else "rank 3 to 6" if r > 2 else "no signal"
    return out


def ends(b):
    if b < N * (N - 1):
        r, c = divmod(b, N - 1)
        return (r, c), (r, c + 1)
    r, c = divmod(b - N * (N - 1), N)
    return (r, c), (r + 1, c)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else R + "survey_bonds_by_rank.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.9), facecolor=SURFACE)
    s1 = [(r, c) for r in range(0, N, 6) for c in range(0, N, 6)]
    s2 = [(r, c) for r in range(3, 28, 6) for c in range(3, 28, 6)]
    for ax, (title, path) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        for k in range(N):
            ax.plot([0, N - 1], [k, k], color=GRID, linewidth=0.5, zorder=1)
            ax.plot([k, k], [0, N - 1], color=GRID, linewidth=0.5, zorder=1)
        for y in (11, 21):
            ax.plot([-0.6, N - 0.4], [y, y], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        ax.plot([c for r, c in s1], [r for r, c in s1], linestyle="none", marker="o", markersize=4.5,
                color=MUTED, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3)
        ax.plot([c for r, c in s2], [r for r, c in s2], linestyle="none", marker="s", markersize=4.2,
                markerfacecolor=SURFACE, markeredgecolor=MUTED, markeredgewidth=1.0, zorder=3)
        d = read(path)
        count = {k: 0 for k in COL}
        for b, k in sorted(d.items()):
            (r0, c0), (r1, c1) = ends(b)
            ax.plot([c0, c1], [r0, r1], color=COL[k], linewidth=4.0, solid_capstyle="round", zorder=4)
            count[k] += 1
        ax.set_xlim(-1, N); ax.set_ylim(N, -1); ax.set_aspect("equal")
        ax.set_xticks([0, 6, 12, 18, 24, 30]); ax.set_yticks([0, 6, 12, 18, 24, 30])
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("column", color=INK2, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10.5, loc="left")
        h = [Line2D([0], [0], color=COL[k], linewidth=4, label=f"{k}: {count[k]}") for k in COL]
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False,
                  fontsize=9, labelcolor=INK2, handlelength=1.4, columnspacing=1.4)
    axes[0].set_ylabel("row", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
