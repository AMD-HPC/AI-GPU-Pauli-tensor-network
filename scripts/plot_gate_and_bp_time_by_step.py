#!/usr/bin/env python3
"""Time of the gates and of the belief propagation for n(v,t), step by step, on the same
lattice with the same source at two bond dimensions: 21x21 on three cards, source at the
center, chi = 20 and 30. Three lines per panel: the gates, the chi BP (squared network,
default) and the chi x chi BP (double layer, NV_FULL=1). BP time = rounds + read-out of the map
(bp_il + profile of the TIME lines). The gates are those of the chi x chi run; the two runs
apply the same gates.

Run from the repo root:  python3 scripts/plot_gate_and_bp_time_by_step.py [out.png]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/normbp/"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, GREEN, GRAY = "#2a78d6", "#1baf7a", "#898781"
# chi=20: the first chi x chi run shared a card with another job for its first 27 steps; the
# rerun (..._full_clean.log) is used when present.
import os
F20 = "21x21_k3_chi20_c10_10_full_clean.log"
if not (os.path.exists(R + F20) and "exit=0" in open(R + F20, errors="replace").read()[-200:]):
    F20 = "21x21_k3_chi20_c10_10_full.log"
RUNS = {20: ("21x21_k3_chi20_c10_10_ct.log", F20),
        30: ("21x21_k3_chi30_c10_10_ct.log", "21x21_k3_chi30_c10_10_full.log")}


def read(fname):
    gates, bp, mean = [], [], []
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("TIME "):
            g = lambda k: float(q[q.index(k) + 1])
            gates.append(g("gates")); bp.append(g("bp_il") + g("profile"))
        elif line.startswith("PAULI_NLOC "):
            mean.append(sum(float(x) for x in q[2:]) / (len(q) - 2))
    d = np.abs(np.diff(mean))
    jump = next((i + 2 for i in range(len(d)) if d[i] > 0.05), None)
    return np.array(gates), np.array(bp), jump


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "papers/review/figs/gate_and_bp_time_by_step.png"
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), facecolor=SURFACE, sharey=True)
    for ax, (chi, (fa, fb)) in zip(axs, RUNS.items()):
        ga, ba, jump = read(fa)
        gb, bb, _ = read(fb)
        t = np.arange(1, len(gb) + 1)
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_yscale("log")
        ax.plot(t, gb, color=GRAY, linewidth=2, label="gates")
        ax.plot(np.arange(1, len(ba) + 1), ba, color=BLUE, linewidth=2, label=r"$\chi$ BP")
        ax.plot(t, bb, color=GREEN, linewidth=2, label=r"$\chi\times\chi$ BP")
        if jump:
            ax.plot([jump], [ba[jump - 1]], marker="o", markersize=7, markerfacecolor=SURFACE,
                    markeredgecolor=BLUE, markeredgewidth=1.6, linestyle="none",
                    label=r"step where the $\chi$ BP jumps")
        ax.set_xlabel("step", color=INK2, fontsize=10)
        ax.set_title(f"$21\\times21$, three cards, $\\chi={chi}$", color=INK, fontsize=11, loc="left")
        print(f"chi={chi}: gates {gb.sum():.0f} s, chi BP {ba.sum():.0f} s, chi x chi BP {bb.sum():.0f} s; "
              f"chi BP jump at step {jump}; longest chi x chi BP step {bb.max():.0f} s at step {bb.argmax() + 1}")
    axs[0].set_ylabel("seconds per step", color=INK2, fontsize=10)
    axs[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
