#!/usr/bin/env python3
"""11x11, one card, source at the center, 40 steps, chi = 20 ... 60: time of the gates and of
the two belief propagations for n(v,t) at every step, one panel per bond dimension.
  gates       one stream (from the chi BP run)
  chi BP      squared network, one stream
  chi x chi BP  double layer, three streams (NV_STREAMS=3)
BP time = rounds + read-out of the map (bp_il + profile of the TIME lines).
The runs with the round counts (..._rounds.log, NV_DIAG=1) are used when complete.

Run from the repo root:  python3 scripts/plot_11x11_time_by_step.py [out.png]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/normbp/"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, GREEN, GRAY = "#2a78d6", "#1baf7a", "#898781"
CHIS = [20, 30, 40, 50, 60]


def pick(chi, kind):
    base = f"11x11_k1_chi{chi}_c5_5_{kind}"
    for name in (base + "_rounds.log", base + ".log"):
        if os.path.exists(R + name) and "exit=0" in open(R + name, errors="replace").read()[-200:]:
            return name
    raise SystemExit(f"no complete log for chi={chi} {kind}")


def read(fname):
    gates, bp = [], []
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("TIME "):
            g = lambda k: float(q[q.index(k) + 1])
            gates.append(g("gates")); bp.append(g("bp_il") + g("profile"))
    return np.array(gates), np.array(bp)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "papers/review/figs/11x11_time_by_step.png"
    fig, axs = plt.subplots(1, len(CHIS), figsize=(13.0, 3.4), facecolor=SURFACE, sharey=True)
    for ax, chi in zip(axs, CHIS):
        g, a = read(pick(chi, "chi"))
        _, b = read(pick(chi, "full_s3"))
        t = np.arange(1, len(g) + 1)
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_yscale("log")
        ax.plot(t, g, color=GRAY, linewidth=2, label="gates")
        ax.plot(t, a, color=BLUE, linewidth=2, label=r"$\chi$ BP")
        ax.plot(np.arange(1, len(b) + 1), b, color=GREEN, linewidth=2, label=r"$\chi\times\chi$ BP")
        ax.set_title(f"$\\chi={chi}$", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("step", color=INK2, fontsize=9)
        ax.set_xticks([10, 20, 30, 40])
    axs[0].set_ylabel("seconds per step", color=INK2, fontsize=10)
    axs[0].legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
