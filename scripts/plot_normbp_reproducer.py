#!/usr/bin/env python3
"""One source at (5,5) on the 21x21 lattice, n(v,t) only: the norm BP leaves its first solution.

Run from the repo root:  python3 scripts/plot_normbp_reproducer.py [strips|onegpu|centres] [out.png]
  strips  : logs/repro_fixed/normbp/21x21_k3_chi{20,30}_a_nvt.log (three strips, 60 steps)
  onegpu  : 21x21_1gpu_chi20_{warm,cold}.log (one card, no cuts, 40 steps)
  centres : 21x21_1gpu_chi20_warm_c{10_10,5_10,2_2}.log + the (5,5) run (one card, warm start)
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
COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
# name -> (log file, label, source (row, col), steps of the maps or None = automatic)
SETS = {
    "strips": ("21×21 lattice, ONE source at (5,5), three cards, n(v,t) only, 60 steps",
               [("21x21_k3_chi20_a_nvt.log", "χ = 20", (5, 5), [20, 27, 28, 60]),
                ("21x21_k3_chi30_a_nvt.log", "χ = 30", (5, 5), [30, 44, 45, 60])]),
    "onegpu": ("21×21 lattice, ONE source at (5,5), ONE card, no cuts, χ = 20, 40 steps",
               [("21x21_1gpu_chi20_warm.log", "warm start (the algorithm)", (5, 5), [20, 26, 27, 40]),
                ("21x21_1gpu_chi20_cold.log", "cold start (probe)", (5, 5), [20, 24, 25, 40])]),
    "centres": ("21×21 lattice, one card, no cuts, χ = 20, warm start: position of the source",
                [("21x21_1gpu_chi20_warm.log", "source (5,5)", (5, 5), None),
                 ("21x21_1gpu_chi20_warm_c5_10.log", "source (5,10)", (5, 10), None),
                 ("21x21_1gpu_chi20_warm_c10_10.log", "source (10,10)", (10, 10), None),
                 ("21x21_1gpu_chi20_warm_c2_2.log", "source (2,2)", (2, 2), None)]),
    "c10": ("21×21 lattice, one card, χ = 20, warm start: C4-symmetric center vs off-center source\n"
            "More central source → earlier BP transition. (10,10) jumps at step 25; (5,5) at step 27; corner (2,2) at step 30.",
            [("21x21_1gpu_chi20_warm_c10_10.log", "source (10,10): jumps step 25 (C4-symmetric, 60 steps)", (10, 10), [20, 24, 25, 40]),
             ("21x21_1gpu_chi20_warm.log", "source (5,5): jumps step 27 (off-center, 40 steps)", (5, 5), [20, 26, 27, 40])]),
    "c10f64": ("21×21 lattice, one card, χ = 20, warm start, DOUBLE PRECISION: C4-symmetric center vs off-center source\n"
               "FP64 runs: same jump steps as mixed precision. (10,10) step 25; (5,5) step 27.",
               [("21x21_1gpu_chi20_warm_f64_c10_10.log", "source (10,10) FP64: jumps step 25 (C4-symmetric, 40 steps)", (10, 10), [20, 24, 25, 40]),
                ("21x21_1gpu_chi20_warm_f64.log", "source (5,5) FP64: jumps step 27 (off-center, 40 steps)", (5, 5), [20, 26, 27, 40])]),
}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#b9d3f2", "#6fa5e6", "#2a78d6", "#134a8e", "#0a2a55"])


def read(fname):
    """n(v,t) maps and BP rounds per step. Split programs print [bp_interleaved] once per
    step; the one-card program (NV_DIAG=1) prints [bp_norm] once per step."""
    n, it, k = {}, {}, 0
    text = open(R + fname).read()
    key = "[bp_interleaved]" if "[bp_interleaved]" in text else "[bp_norm]"
    for line in text.splitlines():
        q = line.split()
        if line.startswith("PAULI_NLOC "):
            n[int(q[1])] = [float(x) for x in q[2:]]
        elif line.startswith(key):
            k += 1
            it[k] = int(re.search(r"(?:iter=|rounds )(\d+)", line)[1])
    return n, it


def auto_steps(n):
    """four maps: well before, just before and at the first jump of the mean, and the last step."""
    st = sorted(n)
    jump = next((s for s in st if s > 1 and abs(sum(n[s]) - sum(n[s - 1])) / len(n[s]) > 0.05), None)
    if jump is None:
        return [st[len(st) // 4], st[len(st) // 2], st[3 * len(st) // 4], st[-1]]
    return [max(1, jump - 7), jump - 1, jump, st[-1]]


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
    which = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in SETS else "strips"
    rest = [a for a in sys.argv[1:] if a not in SETS]
    out = rest[0] if rest else R + {"strips": "21x21_one_source_norm_bp.png", "onegpu": "21x21_one_source_norm_bp_1gpu.png",
                                    "centres": "21x21_one_source_norm_bp_centres.png",
                                    "c10": "21x21_one_source_norm_bp_c10.png",
                                    "c10f64": "21x21_one_source_norm_bp_c10f64.png"}[which]
    title, runs = SETS[which]
    data = [(label, src, steps, *read(f)) for f, label, src, steps in runs]
    nrow = len(data)
    fig = plt.figure(figsize=(13.5, 3.6 + 3.4 * nrow), facecolor=SURFACE)
    gs = fig.add_gridspec(1 + nrow, 4, height_ratios=[1.05] + [1] * nrow, hspace=0.32, wspace=0.08)
    a1, a2 = fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2:])
    style(a1); style(a2)
    xmax = max(max(n) for _, _, _, n, _ in data)
    for i, (label, src, steps, n, it) in enumerate(data):
        st = sorted(it)
        a1.plot(st, [it[s] for s in st], color=COLS[i], linewidth=2, label=label)
        sn = sorted(n)
        a2.plot(sn, [sum(n[s]) / len(n[s]) for s in sn], color=COLS[i], linewidth=2)
    a1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    a1.set_yscale("log")
    a1.set_yticks([10, 20, 50, 100, 200]); a1.set_yticklabels(["10", "20", "50", "100", "200"])
    a1.minorticks_off()
    a1.set_xlim(0.5, xmax + 1); a2.set_xlim(0.5, xmax + 1)
    a1.set_xlabel("step", color=INK2, fontsize=10); a2.set_xlabel("step", color=INK2, fontsize=10)
    a1.set_ylabel("rounds of the BP for n(v,t)", color=INK2, fontsize=10)
    a2.set_ylabel("mean of the n(v,t) map", color=INK2, fontsize=10)
    if which in ("c10", "c10f64"):
        a2.set_yscale("log")
        a2.set_ylabel("mean of the n(v,t) map  [log scale]", color=INK2, fontsize=10)
    a2.yaxis.set_label_position("right"); a2.yaxis.tick_right()
    a2.spines["right"].set_visible(True); a2.spines["right"].set_color(AXIS); a2.spines["left"].set_visible(False)
    im = None
    maps_axes = []
    for row, (label, src, steps, n, it) in enumerate(data):
        for k, s in enumerate(steps or auto_steps(n)):
            ax = fig.add_subplot(gs[1 + row, k])
            im = ax.imshow([n[s][r * N:(r + 1) * N] for r in range(N)], cmap=SEQ, vmin=0, vmax=1, origin="upper",
                           interpolation="nearest")
            ax.plot([src[1]], [src[0]], linestyle="none", marker="+", color="#eb6834", markersize=7, markeredgewidth=1.4)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(COLS[row])
            short = label.split(":")[0] if ":" in label else label
            ax.set_title(f"{short}, step {s}", color=INK2, fontsize=9)
            maps_axes.append(ax)
    cb = fig.colorbar(im, ax=maps_axes, fraction=0.018, pad=0.015)
    cb.set_label("n(v,t): non-identity share of the local weight", color=INK2, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_edgecolor(AXIS)
    subtitle = "" if which in ("c10", "c10f64") else "\nThe BP for n(v,t) leaves its first solution: the map jumps in one step while the state changes smoothly"
    fig.suptitle(title + subtitle, color=INK, fontsize=11, x=0.07, ha="left", y=0.975)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
