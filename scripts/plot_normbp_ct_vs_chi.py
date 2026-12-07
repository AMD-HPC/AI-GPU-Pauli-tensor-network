#!/usr/bin/env python3
"""21x21, three strips, one source: |C(t)| and the mean of the n(v,t) map against the step,
for chi = 20, 30, 60 with the source (5,5) and chi = 20 ... 60 with the source (10,10).

Run from the repo root:  python3 scripts/plot_normbp_ct_vs_chi.py [out.png]
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/normbp/"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLS = {20: "#2a78d6", 30: "#eb6834", 40: "#eda100", 50: "#8a5cd6", 60: "#1baf7a"}
RUNS = {"source (5,5)": {20: "21x21_k3_chi20_c5_5_ct.log", 30: "21x21_k3_chi30_c5_5_ct.log", 60: "21x21_k3_chi60_c5_5.log"},
        "source (10,10)": {20: "21x21_k3_chi20_c10_10_ct.log", 30: "21x21_k3_chi30_c10_10_ct.log", 40: "21x21_k3_chi40_c10_10_ct.log",
                           50: "21x21_k3_chi50_c10_10_ct.log", 60: "21x21_k3_chi60_c10_10.log"}}


def read(fname):
    n, c = {}, {}
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("PAULI_NLOC "):
            n[int(q[1])] = sum(float(x) for x in q[2:]) / (len(q) - 2)
        elif line.startswith("C_NL "):
            c[int(q[1])] = abs(float(q[2]))
    return n, c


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
    out = sys.argv[1] if len(sys.argv) > 1 else R + "21x21_ct_and_norm_bp_vs_chi.png"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), facecolor=SURFACE, sharex=True)
    for row, (src, runs) in enumerate(RUNS.items()):
        a1, a2 = axes[row]
        style(a1); style(a2)
        for chi, f in runs.items():
            n, c = read(f)
            sn = [s for s in sorted(n) if s <= 60]
            jump = next((s for s in sn if s > 1 and n[s] - n[s - 1] > 0.05 and n[s] > 0.2), None)
            a2.plot(sn, [n[s] for s in sn], color=COLS[chi], linewidth=2,
                    label=f"χ = {chi}" + (f", jump at step {jump}" if jump else ""))
            if c:
                sc = [s for s in sorted(c) if s <= 60]
                a1.plot(sc, [c[s] for s in sc], color=COLS[chi], linewidth=2, label=f"χ = {chi}")
                if jump:
                    a1.plot([jump], [c[jump]], linestyle="none", marker="o", markersize=8, color=COLS[chi],
                            markeredgecolor=SURFACE, markeredgewidth=2)
            if jump:
                a2.plot([jump], [n[jump]], linestyle="none", marker="o", markersize=8, color=COLS[chi],
                        markeredgecolor=SURFACE, markeredgewidth=2)
        a1.set_yscale("log")
        a1.set_ylabel(f"{src}\n|C(t)|", color=INK2, fontsize=10)
        a2.set_ylabel("mean of the n(v,t) map", color=INK2, fontsize=10)
        a1.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK2)
        a2.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    axes[1][0].set_xlabel("step", color=INK2, fontsize=10)
    axes[1][1].set_xlabel("step", color=INK2, fontsize=10)
    fig.suptitle("21×21 lattice, three cards, one source: C(t) and the jump of the norm BP, by χ\n"
                 "Dots on |C(t)|: the step where the n(v,t) map jumps. No C(t) was recorded for χ = 60, source (5,5).",
                 color=INK, fontsize=11, x=0.07, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
